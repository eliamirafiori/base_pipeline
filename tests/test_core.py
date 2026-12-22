"""CPU-only safety net: no GPU and no model downloads required."""

import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from src import datasets, kfs, db, clip, llm, evaluate
from src.main import parse_args


def _args(**overrides):
    values = dict(
        method="uniform",
        dataset="vsi",
        vlm="stub",
        clip="openai/clip-vit-base-patch32",
        clip_device="cpu",
        top_k=[8, 16, 32],
        max_frames=None,
        seed=42,
        out="/tmp/test_runs",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _synthetic_frames(tmp_path, count=6):
    for index in range(count):
        Image.fromarray(
            np.full((32, 48, 3), index * 30, dtype=np.uint8)
        ).save(tmp_path / f"frame_{index:03d}.png")
    return str(tmp_path)


def test_kfs_table_and_factory():
    assert len(kfs.KFS_METHODS) == 9
    method = kfs.build_method("uniform", {"step": 5})
    assert method.step == 5
    assert method.params["step"] == 5
    assert isinstance(json.dumps(method.params), str)


def test_perform_kfs_on_synthetic_video(tmp_path):
    source = _synthetic_frames(tmp_path)
    method = kfs.build_method("uniform", {"step": 2})
    frames, metrics = kfs.perform_kfs(source, method)
    assert [item.frame_idx for item in frames] == [0, 2, 4]
    assert metrics["n_input"] == 6
    assert metrics["n_selected"] == 3
    assert metrics["compression_ratio"] == 0.5
    assert metrics["total_frames"] == metrics["n_input"]
    assert all(item.frame.mode == "RGB" for item in frames)


def test_frame_schema(tmp_path):
    source = _synthetic_frames(tmp_path, count=2)
    frames, _ = kfs.perform_kfs(source, kfs.build_method("uniform", {"step": 1}))
    frame = frames[0]
    assert frame.frame is frame.image
    for field in (
        "frame_idx",
        "timestamp",
        "sharpness",
        "trigger_score",
        "motion_label",
        "stage_reached",
    ):
        assert hasattr(frame, field)


def test_frame_source(tmp_path):
    source = _synthetic_frames(tmp_path, count=4)
    items = list(datasets.iter_video_frames(source, default_fps=2.0))
    assert [item[0] for item in items] == [0, 1, 2, 3]
    assert items[2][1] == 1.0
    pil_source = [Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8))] * 3
    assert [item[0] for item in datasets.iter_video_frames(pil_source)] == [0, 1, 2]


def test_cli_flags():
    default = parse_args([])
    assert default.method is None
    assert default.pipeline == "topk"
    assert default.top_k == [8, 16, 32]
    custom = parse_args(["--method", "farneback", "--pipeline", "topk", "--top-k", "8", "16"])
    assert custom.method == ["farneback"]
    assert custom.pipeline == "topk"
    assert custom.top_k == [8, 16]


def test_scorers():
    assert datasets.score_multiple_choice("B", "b", ["A", "B"]) == 1.0
    assert datasets.score_multiple_choice("C", "b", ["A", "B"]) == 0.0
    assert datasets.score_numerical_mra("5", "5") == 1.0
    assert datasets.score_numerical_mra("100", "5") == 0.0
    assert datasets.score_token_f1("a red table", ["red table"]) > 0.7
    assert datasets.score_temporal_hit([{"timestamp": 2.0}], (1.0, 3.0)) == 1.0
    assert datasets.score_temporal_hit([{"timestamp": 9.0}], (1.0, 3.0)) == 0.0


def test_db_save_and_load(tmp_path):
    db_path = tmp_path / "test.db"
    conn = db.connect(str(db_path))
    features = np.random.randn(512).astype(np.float32)
    db.save_frame(
        conn,
        video_id="v1",
        frame_idx=0,
        timestamp=0.0,
        image_path="",
        kfs_method="uniform",
        sharpness=10.0,
        trigger_score=0.5,
        features=features,
    )
    rows = db.load_frames(conn, "v1", "uniform")
    assert len(rows) == 1
    assert rows[0]["frame_idx"] == 0
    assert np.allclose(rows[0]["features"], features)


def test_adapter_normalization(tmp_path):
    ann = tmp_path / "items.jsonl"
    rows = [
        {
            "qid": "q1",
            "vid": "scene1",
            "question": "What is visible?",
            "answer": "a table",
            "kind": "object",
        }
    ]
    ann.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    (tmp_path / "scene1.mp4").write_bytes(b"")
    config = {
        "annotation_path": str(ann),
        "video_root": str(tmp_path),
        "field_map": {
            "id": "qid",
            "video_id": "vid",
            "question": "question",
            "answer": "answer",
            "question_type": "kind",
        },
        "task_map": {"object": "open_qa"},
    }
    records = datasets.load_records("hd_epic", config)
    assert len(records) == 1
    assert records[0].dataset == "hd_epic"
    assert records[0].task_type == "open_qa"
    ok, issues = datasets.validate(records=records)
    assert ok, issues
    (tmp_path / "scene1.mp4").unlink()
    ok, issues = datasets.validate(records=records)
    assert not ok and "missing" in " ".join(issues)