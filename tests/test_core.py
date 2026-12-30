"""CPU-only safety net: no GPU and no model downloads required."""

import json
from types import SimpleNamespace

import numpy as np
from PIL import Image

from source import datasets, db, embedder, evaluate, kfs, results, vlm
from source.main import parse_args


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
    assert metrics["ms_per_frame"] >= 0.0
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


def test_frame_source_and_stride(tmp_path):
    source = _synthetic_frames(tmp_path, count=6)
    items = list(datasets.iter_video_frames(source, default_fps=2.0))
    assert [item[0] for item in items] == [0, 1, 2, 3, 4, 5]
    assert items[2][1] == 1.0

    strided = list(datasets.iter_video_frames(source, default_fps=2.0, frame_stride=2))
    assert [item[0] for item in strided] == [0, 2, 4]
    assert [item[1] for item in strided] == [0.0, 1.0, 2.0]

    pil_source = [Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8))] * 3
    assert [item[0] for item in datasets.iter_video_frames(pil_source)] == [0, 1, 2]


def test_stride_ablation_in_kfs(tmp_path):
    source = _synthetic_frames(tmp_path, count=16)
    for stride in (1, 2, 4, 8):
        method = kfs.build_method("uniform", {"step": 1})
        frames, metrics = kfs.perform_kfs(source, method, frame_stride=stride)
        expected = list(range(0, 16, stride))
        assert [item.frame_idx for item in frames] == expected
        assert metrics["n_input"] == len(expected)


def test_cli_flags():
    default = parse_args([])
    assert default.method is None
    assert default.pipeline == "topk"
    assert default.top_k == [8, 16, 32]
    assert default.frame_stride == 1

    custom = parse_args(
        [
            "--method", "farneback",
            "--pipeline", "topk",
            "--top-k", "8", "16",
            "--frame-stride", "4",
            "--include-frame-meta",
            "--kfs-params", '{"cascade": {"min_scene_change": 0.95}}',
        ]
    )
    assert custom.method == ["farneback"]
    assert custom.pipeline == "topk"
    assert custom.top_k == [8, 16]
    assert custom.frame_stride == 4
    assert custom.include_frame_meta is True
    assert json.loads(custom.kfs_params)["cascade"]["min_scene_change"] == 0.95


def test_scorers():
    assert datasets.score_multiple_choice("B", "b", ["A", "B"]) == 1.0
    assert datasets.score_multiple_choice("C", "b", ["A", "B"]) == 0.0
    assert datasets.score_multiple_choice("B. left", "b", ["A. right", "B. left"]) == 1.0
    assert datasets.score_multiple_choice("(B)", "b", ["A", "B"]) == 1.0
    assert datasets.score_numerical_mra("5", "5") == 1.0
    assert datasets.score_numerical_mra("100", "5") == 0.0
    assert datasets.score_token_f1("a red table", ["red table"]) > 0.7
    assert datasets.score_temporal_hit([{"timestamp": 2.0}], (1.0, 3.0)) == 1.0
    assert datasets.score_temporal_hit([{"timestamp": 9.0}], (1.0, 3.0)) == 0.0


def test_db_save_load_and_search_isolation(tmp_path):
    db_path = tmp_path / "test.db"
    conn = db.connect(str(db_path))
    features = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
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
    other = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    db.save_frame(
        conn,
        video_id="v1",
        frame_idx=0,
        timestamp=0.0,
        image_path="",
        kfs_method="fourier",
        sharpness=10.0,
        trigger_score=0.5,
        features=other,
    )
    conn.commit()

    rows = db.load_frames(conn, "v1", "uniform")
    assert len(rows) == 1
    assert rows[0]["frame_idx"] == 0
    assert np.allclose(rows[0]["features"], features)

    # Query only sees rows for the requested KFS method (no contamination).
    selected = db.search_top_k(conn, "v1", "uniform", other, k=1)
    assert selected == [0]
    uniform_rows = db.load_frames(conn, "v1", "uniform")
    assert len(uniform_rows) == 1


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


def test_all_dataset_adapters_validate(tmp_path):
    # OpenEQA local annotations + episode directory
    openeqa_dir = tmp_path / "openeqa"
    openeqa_dir.mkdir()
    (openeqa_dir / "ep1").mkdir()
    ann = openeqa_dir / "questions.json"
    ann.write_text(
        json.dumps(
            [
                {
                    "question_id": "q1",
                    "episode_history": "ep1",
                    "category": "object",
                    "question": "What is on the table?",
                    "answer": "a bowl",
                }
            ]
        ),
        encoding="utf-8",
    )
    records = datasets.load_records(
        "openeqa",
        {"annotations_path": str(ann), "frames_dir": str(openeqa_dir)},
    )
    ok, issues = datasets.validate(records=records)
    assert ok, issues

    # Ego4D NLQ annotations + clip file
    ego_dir = tmp_path / "ego4d"
    ego_dir.mkdir()
    (ego_dir / "clip1.mp4").write_bytes(b"")
    ann = ego_dir / "nlq.json"
    ann.write_text(
        json.dumps(
            {
                "videos": [
                    {
                        "clips": [
                            {
                                "clip_uid": "clip1",
                                "annotations": [
                                    {
                                        "annotation_uid": "a1",
                                        "language_queries": [
                                            {
                                                "query": "open the door",
                                                "clip_start_sec": 1.0,
                                                "clip_end_sec": 2.0,
                                            }
                                        ],
                                    }
                                ],
                            }
                        ]
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    records = datasets.load_records(
        "ego4d_nlq",
        {"annotations_path": str(ann), "clips_dir": str(ego_dir)},
    )
    ok, issues = datasets.validate(records=records)
    assert ok, issues

    # Generic HD-EPIC and Castle adapters
    for dataset_name in ("hd_epic", "castle"):
        root = tmp_path / dataset_name
        root.mkdir()
        (root / "scene1.mp4").write_bytes(b"")
        ann = root / "ann.jsonl"
        ann.write_text(
            json.dumps(
                {
                    "id": "q1",
                    "video_id": "scene1",
                    "question": "What is shown?",
                    "answer": "a room",
                }
            )
            + "\n",
            encoding="utf-8",
        )
        records = datasets.load_records(
            dataset_name,
            {"annotation_path": str(ann), "video_root": str(root)},
        )
        ok, issues = datasets.validate(records=records)
        assert ok, issues


def test_vlm_prompt_includes_option_text_and_blind():
    frames = [SimpleNamespace(timestamp=0.0)]
    text = vlm._build_query_text(
        frames, "Which side?", ["A. left", "B. right"], "mc"
    )
    assert "A. left" in text and "B. right" in text
    assert "Chronological video frames" in text

    blind = vlm._build_query_text([], "How many?", None, "numerical")
    assert "No video frames" in blind


def test_run_video_method_metrics_streaming_and_persistence(tmp_path, monkeypatch):
    source = _synthetic_frames(tmp_path, count=4)
    record = datasets.Record(
        id="q1",
        dataset="vsi",
        scene_name="scene1",
        question_type="object_rel_direction",
        question="Which side?",
        options=["A. left", "B. right"],
        ground_truth="A",
        extra_answers=[],
        gt_window=None,
        task_type="mc",
    )

    frame_vecs = np.array(
        [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.8, 0.6]], dtype=np.float32
    )
    frame_vecs /= np.linalg.norm(frame_vecs, axis=1, keepdims=True)
    query_vec = np.array([1.0, 0.0], dtype=np.float32)

    monkeypatch.setattr(
        evaluate.embedder_module,
        "encode_frames",
        lambda bundle, images, batch_size=32: frame_vecs[: len(images)],
    )
    monkeypatch.setattr(
        evaluate.embedder_module,
        "embed_text",
        lambda bundle, text: (query_vec, int(query_vec.shape[0])),
    )
    calls = []

    def fake_ask_vlm(bundle, frames, question, options=None, task_type="mc", **kwargs):
        calls.append(([frame.frame_idx for frame in frames], kwargs))
        return "A"

    monkeypatch.setattr(evaluate.vlm_module, "ask_vlm", fake_ask_vlm)

    conn = db.connect(str(tmp_path / "features.db"))
    jsonl_path = tmp_path / "results.jsonl"
    rows = evaluate.run_video_method(
        video_source=source,
        scene_questions=[record],
        kfs_method_id="uniform",
        top_k_values=[2, 1],
        clip_bundle={},
        llm_bundle={},
        db_conn=conn,
        video_id="scene1",
        session_id="test",
        kfs_params={"uniform": {"step": 1}},
        include_meta=True,
        jsonl_path=str(jsonl_path),
        frame_stride=1,
    )

    assert len(rows) == 2
    row_top2, row_top1 = rows
    assert json.loads(row_top2["selected_frame_indices"]) == [0, 3]
    assert row_top2["accuracy"] == 1.0
    assert row_top2["diversity"] > 0.0
    assert row_top2["runtime_sec"] >= 0.0
    assert row_top1["diversity"] == 0.0
    # Frames passed to VLM are chronological.
    assert calls[0][0] == [0, 3]
    assert calls[1][0] == [0]
    assert calls[0][1]["include_meta"] is True
    assert "[0]" in calls[0][1]["frame_meta_text"]
    assert "[3]" in calls[0][1]["frame_meta_text"]

    # JSONL streamed one row per result.
    lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["top_k"] == 2

    # DB persists embeddings keyed by (video, method).
    saved = db.load_frames(conn, "scene1", "uniform")
    assert len(saved) == 4
    assert np.allclose(saved[0]["features"], frame_vecs[0])
    conn.close()


def test_results_summary(tmp_path):
    rows = [
        {"session_id": "s", "method": "uniform", "top_k": 8, "video_id": "v",
         "question_id": "q1", "question_type": "mc", "prediction": "A",
         "ground_truth": "A", "accuracy": 1.0, "avg_kfs": 10.0,
         "keep_pct": 50.0, "ms_per_frame": 1.0, "diversity": 0.2,
         "runtime_sec": 0.5, "selected_frame_indices": "[0]"},
        {"session_id": "s", "method": "uniform", "top_k": 8, "video_id": "v",
         "question_id": "q2", "question_type": "mc", "prediction": "B",
         "ground_truth": "A", "accuracy": 0.0, "avg_kfs": 10.0,
         "keep_pct": 50.0, "ms_per_frame": 1.0, "diversity": 0.2,
         "runtime_sec": 0.5, "selected_frame_indices": "[0]"},
    ]
    csv_path = tmp_path / "results.csv"
    results.write_results(rows, str(csv_path))
    summary = results.summarize(results.read_results(str(csv_path)))
    assert len(summary) == 1
    assert summary[0]["n_questions"] == 2
    assert summary[0]["accuracy"] == 0.5
