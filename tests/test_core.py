"""CPU-only safety net: no GPU and no model downloads required."""

import json
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from src import answering, datasets, kfs, main as main_module
from src import pipeline as pipeline_module
from src.main import bootstrap_ci, parse_args


def _args(**overrides):
    values = dict(
        method="uniform",
        dataset="vsi",
        vlm="stub",
        clip="openai/clip-vit-base-patch32",
        clip_device="cpu",
        top_k=[8, 16, 32],
        max_frames=None,
        batch_size=32,
        retrieval="topk",
        diversity_weight=0.25,
        nms_sim_thresh=0.90,
        nms_min_gap=0.0,
        decision_max_frames=16,
        answer_max_frames=8,
        seed=42,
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
    assert default.pipeline == "both"
    assert default.top_k == [8, 16, 32]
    custom = parse_args(["--method", "farneback", "--pipeline", "topk", "--top-k", "8", "16"])
    assert custom.method == ["farneback"]
    assert custom.pipeline == "topk"
    assert custom.top_k == [8, 16]


def test_bootstrap_ci():
    low, high = bootstrap_ci([0.0, 1.0, 1.0, 0.0], seed=1, samples=500)
    assert 0.0 <= low <= high <= 1.0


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


def test_scorers():
    assert datasets.score_multiple_choice("B", "b", ["A", "B"]) == 1.0
    assert datasets.score_multiple_choice("C", "b", ["A", "B"]) == 0.0
    assert datasets.score_numerical_mra("5", "5") == 1.0
    assert datasets.score_numerical_mra("100", "5") == 0.0
    assert datasets.score_token_f1("a red table", ["red table"]) > 0.7
    assert datasets.score_temporal_hit([{"timestamp": 2.0}], (1.0, 3.0)) == 1.0
    assert datasets.score_temporal_hit([{"timestamp": 9.0}], (1.0, 3.0)) == 0.0


class _FakeBatch(dict):
    def to(self, device, dtype=None):
        return self


class _FakeCLIPProcessor:
    def __call__(self, images=None, text=None, return_tensors=None, **kwargs):
        if images is not None:
            return _FakeBatch(pixel_values=torch.ones(len(images), 3, 8, 8))
        size = len(text or [])
        return _FakeBatch(
            input_ids=torch.ones(size, 4, dtype=torch.long),
            attention_mask=torch.ones(size, 4, dtype=torch.long),
        )


class _FakeCLIP:
    def get_image_features(self, pixel_values):
        return torch.ones(pixel_values.shape[0], 8)

    def get_text_features(self, input_ids, attention_mask):
        return torch.ones(input_ids.shape[0], 8)


class _FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [1] if text.lower() == "yes" else [2]


class _FakeVLMProcessor:
    tokenizer = _FakeTokenizer()

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "prompt"

    def __call__(self, text=None, images=None, return_tensors=None, **kwargs):
        batch = _FakeBatch(input_ids=torch.ones(len(text), 4, dtype=torch.long))
        batch["attention_mask"] = torch.ones(len(text), 4, dtype=torch.long)
        return batch


class _FakeVLM:
    def __call__(self, **inputs):
        logits = torch.zeros(inputs["input_ids"].shape[0], 4, 3)
        logits[:, :, 0] = 5.0
        return type("Output", (), {"logits": logits})()


def test_pipeline_ordering_and_stub_answer(tmp_path, monkeypatch):
    source = _synthetic_frames(tmp_path, count=4)
    args = _args(top_k=[2], method="uniform")
    clip_bundle = {
        "model": _FakeCLIP(),
        "processor": _FakeCLIPProcessor(),
        "device": "cpu",
        "dtype": torch.float32,
    }
    vlm_bundle = {
        "model_id": "stub",
        "model": _FakeVLM(),
        "processor": _FakeVLMProcessor(),
        "device": "cpu",
        "dtype": torch.float32,
    }
    monkeypatch.setattr(
        pipeline_module, "get_clip", lambda model_id, device="auto": clip_bundle
    )
    monkeypatch.setattr(pipeline_module, "get_vlm", lambda model_id=None: vlm_bundle)
    monkeypatch.setattr(answering, "ask_vlm", lambda *args, **kwargs: "A")

    record = datasets.Record(
        id="q1",
        dataset="vsi",
        scene_name="synthetic",
        question_type="mc",
        question="Which one?",
        options=["A", "B", "C", "D"],
        ground_truth="a",
        extra_answers=[],
        gt_window=None,
        task_type="mc",
    )
    for name in ("topk", "decision"):
        pipe = pipeline_module.Pipeline(name, args)
        state = {
            "records": [record],
            "video_source": source,
            "args": args,
            "method": "uniform",
            "method_params": {"step": 2},
        }
        pipe.run(state)
        assert len(state["ranked_indices"][0]) == 2
        assert state["score_matrix"].shape == (1, 2)
        assert state["predictions"] == ["A"]
        assert state["eval_results"][0][2] == 1.0
        if name == "topk":
            assert state["diversity"] >= 0.0


def test_main_end_to_end(tmp_path, monkeypatch):
    """Full CLI loop with stubbed models: verifies every output file is written."""
    (tmp_path / "video").mkdir()
    source = _synthetic_frames(tmp_path / "video", count=4)
    record = datasets.Record(
        id="q1",
        dataset="vsi",
        scene_name="synthetic",
        question_type="mc",
        question="Which one?",
        options=["A", "B", "C", "D"],
        ground_truth="a",
        extra_answers=[],
        gt_window=None,
        task_type="mc",
    )
    records = datasets.RecordList(
        [record], lambda target_scenes=None: iter([("synthetic", source)])
    )
    clip_bundle = {
        "model": _FakeCLIP(),
        "processor": _FakeCLIPProcessor(),
        "device": "cpu",
        "dtype": torch.float32,
    }
    vlm_bundle = {
        "model_id": "stub",
        "model": _FakeVLM(),
        "processor": _FakeVLMProcessor(),
        "device": "cpu",
        "dtype": torch.float32,
    }
    monkeypatch.setattr(main_module.datasets, "validate", lambda *a, **kw: (True, []))
    monkeypatch.setattr(main_module.datasets, "load_records", lambda *a, **kw: records)
    monkeypatch.setattr(
        pipeline_module, "get_clip", lambda model_id, device="auto": clip_bundle
    )
    monkeypatch.setattr(pipeline_module, "get_vlm", lambda model_id=None: vlm_bundle)
    monkeypatch.setattr(answering, "ask_vlm", lambda *a, **kw: "A")

    out_root = tmp_path / "runs"
    code = main_module.main(
        [
            "--method", "uniform", "--pipeline", "both", "--top-k", "2",
            "--max-videos", "1", "--out", str(out_root),
        ]
    )
    assert code == 0
    run_dir = next(out_root.iterdir())
    for name in (
        "report.md", "summary.csv", "summary.json", "per_question.jsonl",
        "per_category.csv",
    ):
        assert (run_dir / name).is_file(), name
    assert len(list((run_dir / "score_matrices").glob("*.npz"))) == 2
    assert (run_dir / "summary.csv").read_text().count("\n") == 3
