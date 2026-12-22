"""Regression check: Stage-1 KFS matches the legacy scripts on a fixed subset.

Both implementations see the same bounded frame folder, so a mismatch is a
real regression rather than a video-decoding difference.  CPU-only.
"""

from collections import defaultdict
from pathlib import Path
import sys
import tempfile

import cv2
import numpy as np

from src import datasets, kfs

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))
import base as legacy_base  # noqa: E402
import cascade as legacy_cascade  # noqa: E402
import datasets_kfs as legacy_datasets  # noqa: E402
import methods as legacy_methods  # noqa: E402

LEGACY_CLASSES = {
    "uniform": None,
    "fourier": legacy_methods.FourierMethod,
    "pixel_intensity": legacy_methods.PixelIntensityMethod,
    "color_histogram": legacy_methods.ColorHistogramMethod,
    "local_descriptor": legacy_methods.LocalDescriptorMethod,
    "lucas_kanade": legacy_methods.LucasKanadeOpticalFlowMethod,
    "farneback": legacy_methods.FarnebackOpticalFlowMethod,
    "quaternion_fourier": legacy_methods.QuaternionFourierFusionMethod,
    "cascade": legacy_cascade.EgoMotionAndCascadeKFS,
}


def _legacy_perform_kfs(video_source, method):
    """Verbatim copy of the legacy Stage-1 loop."""
    selected = []
    total_frames = 0
    for frame_idx, timestamp, frame_bgr in legacy_datasets.iter_video_frames(video_source):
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
            selected.append(
                {
                    "frame_idx": frame_idx,
                    "timestamp": timestamp,
                    "sharpness": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 1),
                    "trigger_score": round(float(score), 3),
                }
            )
    return selected, {"n_input": float(max(1, total_frames))}


def _sample_video(source, output_dir, limit=60):
    written = 0
    for frame_idx, _, frame_bgr in datasets.iter_video_frames(source):
        cv2.imwrite(str(output_dir / f"frame_{frame_idx:05d}.png"), frame_bgr)
        written += 1
        if written >= limit:
            break
    return written


def _stub_accuracy(frames, records):
    if not records:
        return 0.0
    indices = [
        item["frame_idx"] if isinstance(item, dict) else item.frame_idx
        for item in frames
    ]
    prediction = "ABCD"[sum(indices) % 4].lower()
    return float(
        np.mean(
            [
                datasets.score_multiple_choice(
                    prediction, record.ground_truth, record.options
                )
                for record in records
            ]
        )
    )


def test_stage1_matches_legacy(max_videos=5, input_frames=60):
    records = datasets.load_records("vsi", {"config": "debiased"})
    by_scene = defaultdict(list)
    for record in records:
        by_scene[record.scene_name].append(record)
    scenes = sorted(by_scene)[:max_videos]
    sources = dict(datasets.iter_videos(records, target_scenes=set(scenes)))
    scenes = [scene for scene in scenes if scene in sources]
    if not scenes:
        pytest_skip("no local VSI videos available")
        return

    samples = {}
    for scene in scenes:
        folder = Path(tempfile.mkdtemp(prefix="legacy_kfs_"))
        count = _sample_video(sources[scene], folder, input_frames)
        if count:
            samples[scene] = folder

    for method_id, legacy_cls in LEGACY_CLASSES.items():
        params = kfs.DEFAULT_PARAMS.get(method_id, {})
        for scene, source in samples.items():
            old = (
                legacy_base.UniformSamplingMethod(**params)
                if legacy_cls is None
                else legacy_cls(**params)
            )
            old_frames, _ = _legacy_perform_kfs(source, old)
            new_frames, _ = kfs.perform_kfs(source, kfs.build_method(method_id))
            assert [f.frame_idx for f in new_frames] == [
                item["frame_idx"] for item in old_frames
            ], method_id
            assert abs(
                _stub_accuracy(new_frames, by_scene[scene])
                - _stub_accuracy(old_frames, by_scene[scene])
            ) < 1e-6
            for new_item, old_item in zip(new_frames, old_frames):
                for field in ("timestamp", "sharpness", "trigger_score"):
                    assert abs(getattr(new_item, field) - old_item[field]) < 1e-3


def pytest_skip(reason):
    import pytest

    pytest.skip(reason)
