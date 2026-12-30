"""Classic Key Frame Selection (KFS) methods.

Each method exposes a flat ``select(video_source) -> (frames, metrics)``
interface.  Stage 1 is question-agnostic: it never sees the question.

Researchers add a method by subclassing ``KFSMethod`` and registering it in
``KFS_METHODS``.
"""

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
from PIL import Image
import numpy as np

from source.datasets import iter_video_frames


@dataclass
class Frame:
    """One key frame produced by Stage 1."""

    image: Image.Image
    frame_idx: int
    timestamp: float
    sharpness: float
    trigger_score: float
    motion_label: str
    stage_reached: int

    @property
    def frame(self):
        """Legacy alias for the PIL image."""
        return self.image


class KFSMethod(ABC):
    """Common interface for all KFS methods."""

    def __init__(self, name: str, threshold: float = 0.0):
        self.name = name
        self.threshold = threshold
        self.params: Dict[str, Any] = {}
        self._ref_cache: Any = None
        self.last_motion_label = "N/A"
        self.last_stage_reached = 0

    @abstractmethod
    def extract_features(self, frame: np.ndarray) -> Any:
        """Compute a comparable representation of one BGR frame."""

    @abstractmethod
    def compare_features(self, feat_ref: Any, feat_curr: Any) -> float:
        """Return the novelty score of ``feat_curr`` against the reference."""

    def is_Blur_or_Invalid(self, frame: np.ndarray) -> bool:
        return False

    def set_reference(self, frame: np.ndarray, feat_curr: Any = None) -> None:
        self._ref_cache = (
            feat_curr if feat_curr is not None else self.extract_features(frame)
        )

    def evaluate_frame(self, frame_curr: np.ndarray) -> Tuple[float, bool, Any]:
        """Return ``(score, is_keyframe, features)`` for one frame."""
        feat_curr = self.extract_features(frame_curr)
        if self._ref_cache is None:
            self.set_reference(frame_curr, feat_curr)
            return 0.0, True, feat_curr
        if self.is_Blur_or_Invalid(frame_curr):
            return 0.0, False, feat_curr
        score = self.compare_features(self._ref_cache, feat_curr)
        return score, score >= self.threshold, feat_curr

    def reset(self) -> None:
        """Clear temporal state before processing a new video."""
        self._ref_cache = None
        self.last_motion_label = "N/A"
        self.last_stage_reached = 0


# ---------------------------------------------------------------------------
# Classic methods (algorithm bodies preserved from legacy methods.py / cascade.py)
# ---------------------------------------------------------------------------
class UniformSamplingMethod(KFSMethod):
    """Reference baseline: pick every N-th frame."""

    def __init__(self, step: int = 30):
        super().__init__(f"Uniform Baseline (step={step})", threshold=float(step))
        self.step = step
        self.counter = 0

    def extract_features(self, frame: np.ndarray) -> int:
        self.counter += 1
        return self.counter

    def set_reference(self, frame: np.ndarray, feat_curr: Any = None) -> None:
        self.counter = 0
        self._ref_cache = 0

    def compare_features(self, feat_ref: Any, feat_curr: Any) -> float:
        return float(self.counter)

    def reset(self) -> None:
        super().reset()
        self.counter = 0


class FourierMethod(KFSMethod):
    def __init__(self, threshold: float = 0.40, blur_thresh: float = 15.0):
        super().__init__("Fourier (Freq Domain)", threshold)
        self.blur_thresh = blur_thresh

    def extract_features(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (256, 256))
        fshift = np.fft.fftshift(np.fft.fft2(resized))
        mag = np.log1p(np.abs(fshift))
        return mag / (np.max(mag) + 1e-8)

    def compare_features(self, feat_ref: np.ndarray, feat_curr: np.ndarray) -> float:
        return float(np.mean(np.abs(feat_ref - feat_curr)) * 10.0)

    def is_Blur_or_Invalid(self, frame: np.ndarray) -> bool:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var()) < self.blur_thresh


class PixelIntensityMethod(KFSMethod):
    def __init__(self, threshold: float = 25.0):
        super().__init__("Pixel/Intensity (Smoothed SAD)", threshold)

    def extract_features(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(cv2.resize(gray, (160, 120)), (5, 5), 0)

    def compare_features(self, feat_ref: np.ndarray, feat_curr: np.ndarray) -> float:
        return float(np.mean(cv2.absdiff(feat_ref, feat_curr)))


class ColorHistogramMethod(KFSMethod):
    def __init__(self, threshold: float = 0.35, grid_size: Tuple[int, int] = (2, 2)):
        super().__init__("Spatial HSV Histogram", threshold)
        self.grid_size = grid_size

    def extract_features(self, frame: np.ndarray) -> List[np.ndarray]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, w, _ = hsv.shape
        gh, gw = h // self.grid_size[0], w // self.grid_size[1]
        hists = []
        for row in range(self.grid_size[0]):
            for col in range(self.grid_size[1]):
                patch = hsv[row * gh : (row + 1) * gh, col * gw : (col + 1) * gw]
                hist = cv2.calcHist([patch], [0, 1], None, [30, 32], [0, 180, 0, 256])
                cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
                hists.append(hist)
        return hists

    def compare_features(
        self, feat_ref: List[np.ndarray], feat_curr: List[np.ndarray]
    ) -> float:
        return float(
            np.mean(
                [
                    cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA)
                    for a, b in zip(feat_ref, feat_curr)
                ]
            )
        )


class LocalDescriptorMethod(KFSMethod):
    def __init__(self, threshold: float = 0.70, n_features: int = 500):
        super().__init__("Local Descriptors (ORB)", threshold)
        self.orb = cv2.ORB_create(nfeatures=n_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    def extract_features(self, frame: np.ndarray) -> Tuple[List, np.ndarray]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return self.orb.detectAndCompute(gray, None)

    def compare_features(self, feat_ref: tuple, feat_curr: tuple) -> float:
        kp1, des1 = feat_ref
        kp2, des2 = feat_curr
        if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
            return 1.0
        matches = self.matcher.knnMatch(des1, des2, k=2)
        good = [
            m
            for pair in matches
            if len(pair) == 2
            for m, n in [pair]
            if m.distance < 0.75 * n.distance
        ]
        return float(np.clip(1.0 - len(good) / max(len(kp1), 1), 0.0, 1.0))


class LucasKanadeOpticalFlowMethod(KFSMethod):
    def __init__(
        self,
        threshold: float = 45.0,
        max_corners: int = 250,
        min_survival_ratio: float = 0.45,
    ):
        super().__init__("Optical Flow (Sparse LK)", threshold)
        self.min_survival_ratio = min_survival_ratio
        self.feature_params = dict(
            maxCorners=max_corners, qualityLevel=0.01, minDistance=10, blockSize=7
        )
        self.lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        self.prev_gray: np.ndarray | None = None
        self.anchor_pts: np.ndarray | None = None
        self.curr_pts: np.ndarray | None = None
        self.initial_pt_count: int = 1

    def extract_features(self, frame: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def set_reference(self, frame: np.ndarray, feat_curr: Any = None) -> None:
        gray = feat_curr if feat_curr is not None else self.extract_features(frame)
        pts = cv2.goodFeaturesToTrack(gray, mask=None, **self.feature_params)
        self.prev_gray = gray
        self.anchor_pts = pts
        self.curr_pts = pts.copy() if pts is not None else None
        self.initial_pt_count = len(pts) if pts is not None else 1
        self._ref_cache = gray

    def compare_features(self, feat_ref: Any, gray_curr: np.ndarray) -> float:
        if self.prev_gray is None or self.curr_pts is None or len(self.curr_pts) < 8:
            return float(self.threshold)
        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray_curr, self.curr_pts, None, **self.lk_params
        )
        self.prev_gray = gray_curr
        if next_pts is None or status is None:
            return float(self.threshold)
        valid = status.flatten() == 1
        if np.sum(valid) < 8:
            return float(self.threshold)
        self.curr_pts = next_pts[valid].reshape(-1, 1, 2)
        self.anchor_pts = self.anchor_pts[valid].reshape(-1, 1, 2)
        if len(self.curr_pts) / max(self.initial_pt_count, 1) < self.min_survival_ratio:
            return float(self.threshold)
        displacement = np.linalg.norm(self.curr_pts - self.anchor_pts, axis=2)
        return float(np.mean(displacement))

    def reset(self) -> None:
        super().reset()
        self.prev_gray = None
        self.anchor_pts = None
        self.curr_pts = None
        self.initial_pt_count = 1


class FarnebackOpticalFlowMethod(KFSMethod):
    def __init__(
        self, threshold: float = 25.0, grid_size: Tuple[int, int] = (160, 120)
    ):
        super().__init__("Optical Flow (Dense Farneback)", threshold)
        self.grid_size = grid_size
        self.prev_small_gray: np.ndarray | None = None
        self.accum_flow: np.ndarray | None = None

    def extract_features(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, self.grid_size)

    def set_reference(self, frame: np.ndarray, feat_curr: Any = None) -> None:
        small_gray = feat_curr if feat_curr is not None else self.extract_features(frame)
        self.prev_small_gray = small_gray
        self.accum_flow = np.zeros(
            (self.grid_size[1], self.grid_size[0], 2), dtype=np.float32
        )
        self._ref_cache = small_gray

    def compare_features(self, feat_ref: Any, small_gray_curr: np.ndarray) -> float:
        if self.prev_small_gray is None or self.accum_flow is None:
            self.set_reference(small_gray_curr, feat_curr=small_gray_curr)
            return 0.0
        flow = cv2.calcOpticalFlowFarneback(
            self.prev_small_gray, small_gray_curr, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        self.prev_small_gray = small_gray_curr
        self.accum_flow += flow
        return float(np.mean(np.linalg.norm(self.accum_flow, axis=2)))

    def reset(self) -> None:
        super().reset()
        self.prev_small_gray = None
        self.accum_flow = None


class QuaternionFourierFusionMethod(KFSMethod):
    """Quaternion Fourier transform with fused motion and colour channels."""

    def __init__(
        self,
        threshold: float = 0.36,
        grid_size: Tuple[int, int] = (96, 64),
        gaussian_sigma: float = 1.5,
        blur_thresh: float = 15.0,
        adaptive: bool = True,
        adapt_weight: float = 0.35,
        window_size: int = 30,
    ):
        super().__init__("Quaternion FFT Fusion", threshold)
        self.grid_size = grid_size
        self.gaussian_sigma = gaussian_sigma
        self.blur_thresh = blur_thresh
        self.adaptive = adaptive
        self.adapt_weight = adapt_weight
        k = int(2 * round(3 * self.gaussian_sigma) + 1)
        self._gauss_ksize = (k, k)
        self._prev_lum: Optional[np.ndarray] = None
        self._recent_scores: Deque[float] = deque(maxlen=window_size)

    def is_Blur_or_Invalid(self, frame: np.ndarray) -> bool:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var()) < self.blur_thresh

    def set_reference(self, frame: np.ndarray, feat_curr: Any = None) -> None:
        if feat_curr is None:
            self._prev_lum = None
            self._recent_scores.clear()
        super().set_reference(frame, feat_curr)

    def extract_features(self, frame: np.ndarray) -> Dict[str, Any]:
        small_bgr = cv2.resize(frame, self.grid_size, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
        rg = r - g
        by = b - 0.5 * (r + g)
        lum = (r + g + b) / 3.0
        if self._prev_lum is None:
            motion = np.zeros_like(lum)
        else:
            motion = np.abs(lum - self._prev_lum)
        self._prev_lum = lum.copy()

        c1 = motion + 1j * rg
        c2 = by + 1j * lum
        C1 = np.fft.fft2(c1)
        C2 = np.fft.fft2(c2)
        modulus = np.sqrt(np.abs(C1) ** 2 + np.abs(C2) ** 2) + 1e-8
        inv1 = np.fft.ifft2(C1 / modulus)
        inv2 = np.fft.ifft2(C2 / modulus)
        energy = (np.abs(inv1) ** 2 + np.abs(inv2) ** 2).astype(np.float32)
        smooth = cv2.GaussianBlur(energy, self._gauss_ksize, self.gaussian_sigma)
        low, high = float(smooth.min()), float(smooth.max())
        if high - low > 1e-8:
            feature_map = (smooth - low) / (high - low)
        else:
            feature_map = np.zeros_like(smooth)
        return {"feature_map": feature_map, "local_motion": float(np.mean(motion))}

    def compare_features(self, feat_ref: dict, feat_curr: dict) -> float:
        a, b = feat_ref["feature_map"], feat_curr["feature_map"]
        l1 = float(np.mean(np.abs(a - b)))
        va, vb = a.ravel(), b.ravel()
        cos = float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-8))
        raw = 0.5 * l1 + 0.5 * (1.0 - cos)
        if not self.adaptive:
            return raw
        self._recent_scores.append(raw)
        if len(self._recent_scores) < 5:
            return raw
        baseline = float(np.mean(self._recent_scores)) + self.adapt_weight * float(
            np.std(self._recent_scores)
        )
        return raw * (self.threshold / baseline) if baseline > 1e-6 else raw

    def reset(self) -> None:
        super().reset()
        self._prev_lum = None
        self._recent_scores.clear()


class EgoMotionAndCascadeKFS(KFSMethod):
    """Four-stage cascade: pixel gate, flow, sharpness, ORB verification."""

    def __init__(
        self,
        min_pixel_diff=5.5,
        min_flow_disp=28.0,
        min_sharpness=15.0,
        min_scene_change=0.52,
        max_gap_frames=60,
        grid_size=(160, 120),
        verify_size=(480, 360),
        orb_cooldown_frames=2,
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
        cx, cy = self.grid_w / 2.0, self.grid_h / 2.0
        x, y = np.meshgrid(np.arange(self.grid_w), np.arange(self.grid_h))
        rx, ry = x - cx, y - cy
        norms = np.hypot(rx, ry) + 1e-6
        self.unit_rx = (rx / norms).astype(np.float32)
        self.unit_ry = (ry / norms).astype(np.float32)
        self.orb = cv2.ORB_create(nfeatures=400)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._reset_state()

    def _reset_state(self) -> None:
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
        radial = float(
            np.mean(
                (u - np.median(u)) * self.unit_rx + (v - np.median(v)) * self.unit_ry
            )
        )
        actions = []
        if radial > 0.20:
            actions.append("MOVING FORWARD")
        elif radial < -0.20:
            actions.append("MOVING BACKWARD")
        if abs(cam_vx) > 0.40 and abs(cam_vx) > abs(cam_vy) * 1.15:
            actions.append(
                "TURNING/MOVING RIGHT" if cam_vx > 0 else "TURNING/MOVING LEFT"
            )
        elif abs(cam_vy) > 0.40:
            actions.append("PITCHING DOWN" if cam_vy > 0 else "PITCHING UP")
        return " + ".join(actions) if actions else "MICRO-MOTION"

    def extract_features(self, frame: np.ndarray) -> dict:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(
            gray, (self.grid_w, self.grid_h), interpolation=cv2.INTER_AREA
        )
        return {"gray": gray, "small": small, "orb_des": None, "orb_kp_count": 0}

    def set_reference(self, frame: np.ndarray, feat_curr: Any = None) -> None:
        feat = feat_curr if feat_curr is not None else self.extract_features(frame)
        self.prev_small = feat["small"]
        self.accum_flow = np.zeros((self.grid_h, self.grid_w, 2), dtype=np.float32)
        self._orb_cooldown = 0
        self._frames_since_kf = 0
        if feat.get("orb_des") is not None:
            self.ref_orb_des = feat["orb_des"]
            self.ref_orb_kp_count = feat["orb_kp_count"]
        else:
            kp, des = self.orb.detectAndCompute(
                self._get_verify_gray(feat["gray"]), None
            )
            self.ref_orb_des = des
            self.ref_orb_kp_count = len(kp) if kp else 1
        if feat_curr is None:
            self.last_motion_label = "INITIALIZED (KF #0)"
            self.last_stage_reached = 0
        self._ref_cache = feat

    def compare_features(self, feat_ref: Any, feat_curr: Any) -> float:
        return 0.0

    def evaluate_frame(self, frame_curr: np.ndarray) -> Tuple[float, bool, Any]:
        self._frames_since_kf += 1
        if self._orb_cooldown > 0:
            self._orb_cooldown -= 1
        feat = self.extract_features(frame_curr)
        small = feat["small"]
        heartbeat = (
            self.max_gap_frames is not None
            and self._frames_since_kf >= self.max_gap_frames
        )

        pixel_diff = float(np.mean(cv2.absdiff(self.prev_small, small)))
        if pixel_diff < self.min_pixel_diff and not heartbeat:
            self.prev_small = small
            self.last_motion_label = "STATIONARY"
            self.last_stage_reached = 1
            return 0.0, False, feat

        flow = cv2.calcOpticalFlowFarneback(
            self.prev_small, small, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        self.prev_small = small
        self.accum_flow += flow
        self.last_motion_label = self._classify_ego_motion(flow, pixel_diff)
        net_disp = float(np.mean(cv2.magnitude(*cv2.split(self.accum_flow))))
        if net_disp < self.min_flow_disp and not heartbeat:
            self.last_stage_reached = 2
            return net_disp, False, feat

        verify_gray = self._get_verify_gray(feat["gray"])
        sharpness = float(cv2.Laplacian(verify_gray, cv2.CV_64F).var())
        if sharpness < self.min_sharpness:
            self.last_motion_label += " [BLUR REJECTED]"
            self.last_stage_reached = 3
            return net_disp, False, feat
        if heartbeat and net_disp < self.min_flow_disp:
            self.last_motion_label += " [HEARTBEAT]"
            self.last_stage_reached = 3
            return net_disp, True, feat
        if self._orb_cooldown > 0:
            self.last_stage_reached = 3
            return self.min_flow_disp * 0.9, False, feat

        self.last_stage_reached = 4
        kp2, des2 = self.orb.detectAndCompute(verify_gray, None)
        feat["orb_des"] = des2
        feat["orb_kp_count"] = len(kp2) if kp2 else 1
        if self.ref_orb_des is None or des2 is None or len(kp2) < 10:
            scene_change = 1.0
        else:
            pairs = self.matcher.knnMatch(self.ref_orb_des, des2, k=2)
            good = [
                m
                for pair in pairs
                if len(pair) == 2
                for m, n in [pair]
                if m.distance < 0.75 * n.distance
            ]
            scene_change = 1.0 - len(good) / max(self.ref_orb_kp_count, 1)
        if scene_change >= self.min_scene_change:
            return net_disp, True, feat
        self._orb_cooldown = self.orb_cooldown_frames
        return self.min_flow_disp * 0.9, False, feat

    def reset(self) -> None:
        super().reset()
        self._reset_state()


# One table: id -> class. Add or remove a method here.
KFS_METHODS = {
    "uniform": UniformSamplingMethod,
    "fourier": FourierMethod,
    "pixel_intensity": PixelIntensityMethod,
    "color_histogram": ColorHistogramMethod,
    "local_descriptor": LocalDescriptorMethod,
    "lucas_kanade": LucasKanadeOpticalFlowMethod,
    "farneback": FarnebackOpticalFlowMethod,
    "quaternion_fourier": QuaternionFourierFusionMethod,
    "cascade": EgoMotionAndCascadeKFS,
}

# Default parameters used by the legacy benchmark; params can override any of them.
DEFAULT_PARAMS = {
    "uniform": {"step": 60},
    "fourier": {"threshold": 0.55, "blur_thresh": 15.0},
    "pixel_intensity": {"threshold": 70.0},
    "color_histogram": {"threshold": 0.70, "grid_size": (2, 2)},
    "local_descriptor": {"threshold": 0.96, "n_features": 250},
    "lucas_kanade": {
        "threshold": 120.0,
        "max_corners": 150,
        "min_survival_ratio": 0.50,
    },
    "farneback": {"threshold": 65.0, "grid_size": (160, 120)},
    "quaternion_fourier": {"threshold": 0.52, "blur_thresh": 15.0},
    "cascade": {
        "min_pixel_diff": 20.0,
        "min_flow_disp": 45.0,
        "min_sharpness": 15.0,
        "min_scene_change": 0.90,
        "max_gap_frames": 60,
    },
}


def _jsonable(value):
    """Turn tuples into lists so ``method.params`` is always serializable."""
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    return value


def build_method(method_id: str, params: dict | None = None) -> KFSMethod:
    """Create a KFS method from its id and optional parameter overrides."""
    if method_id not in KFS_METHODS:
        raise ValueError(
            f"Unknown KFS method '{method_id}'. Choose {list(KFS_METHODS)}"
        )
    values = dict(DEFAULT_PARAMS.get(method_id, {}))
    values.update(params or {})
    method = KFS_METHODS[method_id](**values)
    method.params = _jsonable(values)
    return method


def perform_kfs(video_source, method, max_frames=None, frame_size=(384, 288),
                frame_stride=1):
    """Run question-agnostic KFS over a video source.

    Returns ``(frames, metrics)`` where ``frames`` is a list of ``Frame`` and
    ``metrics`` contains frame counts, sharpness and timing information.
    ``frame_stride`` subsamples input frames (temporal pacing ablation).
    """
    method.reset()
    frames: List[Frame] = []
    sharpness_scores = []
    total_frames = 0
    started = time.perf_counter()

    for frame_idx, timestamp, frame_bgr in iter_video_frames(
        video_source, frame_stride=frame_stride
    ):
        total_frames += 1
        if frame_idx == 0:
            method.set_reference(frame_bgr)
            score, is_keyframe = 0.0, True
        else:
            score, is_keyframe, features = method.evaluate_frame(frame_bgr)
            if is_keyframe:
                method.set_reference(frame_bgr, features)

        if is_keyframe:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            sharpness_scores.append(sharpness)
            small = cv2.resize(frame_bgr, frame_size, interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            frames.append(
                Frame(
                    image=Image.fromarray(rgb),
                    frame_idx=frame_idx,
                    timestamp=timestamp,
                    sharpness=round(sharpness, 1),
                    trigger_score=round(float(score), 3),
                    motion_label=method.last_motion_label,
                    stage_reached=method.last_stage_reached,
                )
            )

    elapsed = time.perf_counter() - started
    if max_frames is not None and len(frames) > max_frames:
        keep = np.linspace(0, len(frames) - 1, max_frames, dtype=int)
        frames = [frames[i] for i in keep]
        sharpness_scores = [sharpness_scores[i] for i in keep]

    timestamps = [f.timestamp for f in frames]
    max_gap = float(np.max(np.diff(timestamps))) if len(timestamps) > 1 else 0.0
    denominator = max(1, total_frames)
    metrics = {
        "n_input": float(denominator),
        "n_selected": float(len(frames)),
        "keep_pct": 100.0 * len(frames) / denominator,
        "avg_sharpness": float(np.mean(sharpness_scores)) if sharpness_scores else 0.0,
        "max_gap_sec": max_gap,
        "ms_per_frame": elapsed * 1000.0 / denominator,
    }
    # Legacy metric names, kept so the two pipelines report identical columns.
    metrics.update(
        {
            "total_frames": metrics["n_input"],
            "selected_frames": metrics["n_selected"],
            "compression_ratio": len(frames) / denominator,
            "latency_ms_per_frame": metrics["ms_per_frame"],
        }
    )
    return frames, metrics
