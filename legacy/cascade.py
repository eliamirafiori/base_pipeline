import cv2
import numpy as np
from legacy.base import KFSMethod


class EgoMotionAndCascadeKFS(KFSMethod):
    """
    4-Stage Hierarchical KFS Cascade + Ego-Motion Classifier:
      Stage 1 (min_pixel_diff):   Pixel SAD gate -> rejects stationary/jitter frames (~0.15 ms).
      Stage 2 (min_flow_disp):    Dense Farneback flow -> classifies ego-motion & integrates shift.
      Stage 3 (min_sharpness):    Lazy Laplacian gate -> rejects motion-blurred frames.
      Stage 4 (min_scene_change): ORB keypoint novelty -> confirms genuine 3D viewpoint change.

    Quick tuning guide (for all 4 main args, HIGHER = STRICTER / FEWER KEYFRAMES):
      - min_pixel_diff:   5-10 (sensitive to slow walks), 15-25 (ignore handheld jitter)
      - min_flow_disp:    20-30 (dense sampling), 40-55 (wider viewpoint spacing)
      - min_sharpness:    10-15 (balanced), 25-40 (very crisp frames only)
      - min_scene_change: 0.50-0.65 (allow smaller pans), 0.80-0.92 (major new views only)
      - max_gap_frames:   60 (~2s @ 30fps heartbeat to prevent temporal blind spots; None to disable)
    """

    def __init__(
        self,
        min_pixel_diff=5.5,  # Stage 1: min grayscale diff (0-255) to bypass static exit
        min_flow_disp=28.0,  # Stage 2: min cumulative flow displacement (px)
        min_sharpness=15.0,  # Stage 3: min Laplacian variance (higher = sharper)
        min_scene_change=0.52,  # Stage 4: min ORB keypoint novelty (0.0-1.0)
        max_gap_frames=60,  # Heartbeat: max frames between KFs (None to disable)
        grid_size=(160, 120),  # Stages 1-2 proxy resolution
        verify_size=(480, 360),  # Stages 3-4 lazy verification resolution
        orb_cooldown_frames=2,  # Frames to wait before retrying ORB after rejection
    ):
        super().__init__("Stacked Cascade + EgoMotion", threshold=min_flow_disp)
        self.min_pixel_diff = min_pixel_diff
        self.min_flow_disp = min_flow_disp
        self.min_sharpness = min_sharpness
        self.min_scene_change = min_scene_change
        self.max_gap_frames = max_gap_frames
        self.grid_w, self.grid_h = grid_size
        self.verify_size = verify_size
        self.orb_cooldown_frames = orb_cooldown_frames

        # Precompute outward unit radial vectors from image center (Focus of Expansion)
        cx, cy = self.grid_w / 2.0, self.grid_h / 2.0
        x, y = np.meshgrid(np.arange(self.grid_w), np.arange(self.grid_h))
        rx, ry = x - cx, y - cy
        norms = np.hypot(rx, ry) + 1e-6
        self.unit_rx = (rx / norms).astype(np.float32)
        self.unit_ry = (ry / norms).astype(np.float32)

        # Stage 4 ORB verifier
        self.orb = cv2.ORB_create(nfeatures=400)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        # Internal state
        self.prev_small = None
        self.accum_flow = None
        self.ref_orb_des = None
        self.ref_orb_kp_count = 1
        self._orb_cooldown = 0
        self._frames_since_kf = 0

    def _get_verify_gray(self, gray):
        if gray.shape[1] > self.verify_size[0]:
            return cv2.resize(gray, self.verify_size, interpolation=cv2.INTER_AREA)
        return gray

    def _classify_ego_motion(self, flow, pixel_diff):
        if pixel_diff < self.min_pixel_diff:
            return "STATIONARY"

        u, v = flow[..., 0], flow[..., 1]
        cam_vx = -float(np.median(u))
        cam_vy = -float(np.median(v))

        u_centered = u - np.median(u)
        v_centered = v - np.median(v)
        radial_div = float(
            np.mean(u_centered * self.unit_rx + v_centered * self.unit_ry)
        )

        lat_thresh = 0.40
        fwd_thresh = 0.20
        actions = []

        if radial_div > fwd_thresh:
            actions.append("MOVING FORWARD")
        elif radial_div < -fwd_thresh:
            actions.append("MOVING BACKWARD")

        if abs(cam_vx) > lat_thresh and abs(cam_vx) > abs(cam_vy) * 1.15:
            actions.append(
                "TURNING/MOVING RIGHT" if cam_vx > 0 else "TURNING/MOVING LEFT"
            )
        elif abs(cam_vy) > lat_thresh:
            actions.append("PITCHING DOWN" if cam_vy > 0 else "PITCHING UP")

        return " + ".join(actions) if actions else "MICRO-MOTION"

    def extract_features(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(
            gray, (self.grid_w, self.grid_h), interpolation=cv2.INTER_AREA
        )
        return {
            "gray": gray,
            "small": small,
            "orb_des": None,
            "orb_kp_count": 0,
        }

    def set_reference(self, frame, feat_curr=None):
        feat = feat_curr if feat_curr is not None else self.extract_features(frame)
        self.prev_small = feat["small"]
        self.accum_flow = np.zeros((self.grid_h, self.grid_w, 2), dtype=np.float32)
        self._orb_cooldown = 0
        self._frames_since_kf = 0

        if feat.get("orb_des") is not None:
            self.ref_orb_des = feat["orb_des"]
            self.ref_orb_kp_count = feat["orb_kp_count"]
        else:
            verify_gray = self._get_verify_gray(feat["gray"])
            kp, des = self.orb.detectAndCompute(verify_gray, None)
            self.ref_orb_des = des
            self.ref_orb_kp_count = len(kp) if kp else 1

        if feat_curr is None:
            self.last_motion_label = "INITIALIZED (KF #0)"
            self.last_stage_reached = 0

        self._ref_cache = feat

    def compare_features(self, feat_ref, feat_curr):
        return 0.0

    def evaluate_frame(self, frame_curr):
        self._frames_since_kf += 1
        if self._orb_cooldown > 0:
            self._orb_cooldown -= 1

        feat_curr = self.extract_features(frame_curr)
        small = feat_curr["small"]

        heartbeat_due = (
            self.max_gap_frames is not None
            and self._frames_since_kf >= self.max_gap_frames
        )

        # --- STAGE 1: Ultra-Fast Pixel Diff Gate (~0.15 ms) ---
        pixel_diff = float(np.mean(cv2.absdiff(self.prev_small, small)))
        if pixel_diff < self.min_pixel_diff and not heartbeat_due:
            self.prev_small = small
            self.last_motion_label = "STATIONARY"
            self.last_stage_reached = 1
            return 0.0, False, feat_curr

        # --- STAGE 2: Dense Optical Flow & Ego-Motion Classification ---
        flow = cv2.calcOpticalFlowFarneback(
            self.prev_small, small, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        self.prev_small = small
        self.accum_flow += flow

        self.last_motion_label = self._classify_ego_motion(flow, pixel_diff)
        mag = cv2.magnitude(self.accum_flow[..., 0], self.accum_flow[..., 1])
        net_disp = float(np.mean(mag))

        if net_disp < self.min_flow_disp and not heartbeat_due:
            self.last_stage_reached = 2
            return net_disp, False, feat_curr

        # --- STAGE 3: Lazy Downscale + Laplacian Sharpness Gate ---
        verify_gray = self._get_verify_gray(feat_curr["gray"])
        sharpness = float(cv2.Laplacian(verify_gray, cv2.CV_64F).var())
        if sharpness < self.min_sharpness:
            self.last_motion_label += " [BLUR REJECTED]"
            self.last_stage_reached = 3
            return net_disp, False, feat_curr

        if heartbeat_due and net_disp < self.min_flow_disp:
            self.last_motion_label += " [HEARTBEAT]"
            self.last_stage_reached = 3
            return net_disp, True, feat_curr

        if self._orb_cooldown > 0:
            self.last_stage_reached = 3
            return self.min_flow_disp * 0.9, False, feat_curr

        # --- STAGE 4: ORB Geometric Verification ---
        self.last_stage_reached = 4
        kp2, des2 = self.orb.detectAndCompute(verify_gray, None)
        feat_curr["orb_des"] = des2
        feat_curr["orb_kp_count"] = len(kp2) if kp2 else 1

        if self.ref_orb_des is None or des2 is None or len(kp2) < 10:
            scene_change = 1.0
        else:
            matches = self.matcher.knnMatch(self.ref_orb_des, des2, k=2)
            good = [
                m
                for pair in matches
                if len(pair) == 2
                for m, n in [pair]
                if m.distance < 0.75 * n.distance
            ]
            scene_change = 1.0 - (len(good) / max(self.ref_orb_kp_count, 1))

        if scene_change >= self.min_scene_change:
            return net_disp, True, feat_curr

        self._orb_cooldown = self.orb_cooldown_frames
        return self.min_flow_disp * 0.9, False, feat_curr
