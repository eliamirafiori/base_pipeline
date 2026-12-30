"""Flat, flag-driven KFS evaluation runner.

    python -m source.main                                  # all 9 methods x top-k [8,16,32]
    python -m source.main --method farneback --top-k 16
    python -m source.main --frame-stride 2 --max-videos 5
"""

import argparse
import json
import random
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from source import datasets
from source import db as db_module
from source import embedder as embedder_module
from source import evaluate
from source import kfs
from source import results
from source import vlm as vlm_module

PIPELINES = ("topk",)  # Pipeline 1 (CLIP Top-K)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="KFS baseline benchmark")
    parser.add_argument(
        "--method", action="append", choices=list(kfs.KFS_METHODS) + ["all"],
        help="KFS method (repeatable; default: all nine methods)",
    )
    parser.add_argument("--pipeline", choices=PIPELINES, default="topk")
    parser.add_argument("--top-k", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument(
        "--dataset", default="vsi",
        choices=["vsi", "openeqa", "ego4d_nlq", "hd_epic", "castle"],
    )
    parser.add_argument("--vsi-config", default="debiased", choices=list(datasets.VSI_CONFIGS))
    parser.add_argument("--annotations", default=None, help="annotation file (non-VSI)")
    parser.add_argument("--frames-dir", default=None, help="frames/videos dir (non-VSI)")
    parser.add_argument("--clips-dir", default=None, help="Ego4D clips dir")
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None, help="Stage-1 keyframe cap")
    parser.add_argument("--vlm", default=vlm_module.DEFAULT_VLM)
    parser.add_argument("--clip", default=embedder_module.DEFAULT_CLIP)
    parser.add_argument("--clip-device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--answer-max-frames", type=int, default=None,
        help="max frames fed to VLM (default: no effective limit, 128)",
    )
    parser.add_argument(
        "--kfs-params", type=str, default=None,
        help="JSON dict of KFS parameter overrides, e.g. '{\"cascade\": {\"min_scene_change\": 0.95}}'",
    )
    parser.add_argument(
        "--include-frame-meta", action="store_true", default=False,
        help="Include per-frame metadata (motion, sharpness, trigger, stage) in VLM prompt",
    )
    parser.add_argument(
        "--frame-stride", type=int, default=1,
        help="Keep every N-th source frame (frame-rate ablation; default: 1)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="runs", help="output root directory")
    return parser.parse_args(argv)


def dataset_options(args):
    """Translate dataset flags into options for datasets.load_records."""
    if args.dataset == "vsi":
        return {"config": args.vsi_config}
    if args.dataset == "openeqa":
        return {"annotations_path": args.annotations, "frames_dir": args.frames_dir}
    if args.dataset == "ego4d_nlq":
        return {"annotations_path": args.annotations, "clips_dir": args.clips_dir}
    return {"annotation_path": args.annotations, "video_root": args.frames_dir}


def main(argv=None):
    args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    session_id = (
        datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        + "_"
        + str(uuid.uuid4())[:8]
    )

    # ---------- Preflight: validate dataset BEFORE any model loads ----------
    options = dataset_options(args)
    records = datasets.load_records(args.dataset, options)
    ok, issues = datasets.validate(
        dataset_name=args.dataset,
        config=options,
        max_videos=args.max_videos,
        records=records,
    )
    if not ok:
        raise RuntimeError("dataset preflight failed: " + "; ".join(issues))

    video_iterator = lambda target_scenes=None: datasets.iter_videos(
        records, target_scenes=target_scenes
    )

    # ---------- Load models once ----------
    clip_bundle = embedder_module.load_clip(args.clip, args.clip_device)
    llm_bundle = vlm_module.load_vlm(args.vlm)

    # ---------- Methods / params ----------
    methods = (
        list(kfs.KFS_METHODS)
        if not args.method or "all" in args.method
        else list(dict.fromkeys(args.method))
    )
    top_k_values = sorted(set(args.top_k))
    kfs_params = json.loads(args.kfs_params) if args.kfs_params else {}

    # ---------- Output ----------
    run_dir = Path(args.out) / session_id
    run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / "results.csv"
    jsonl_path = run_dir / "results.jsonl"
    db_path = run_dir / "features.db"
    jsonl_path.write_text("", encoding="utf-8")

    db_conn = db_module.connect(str(db_path))
    rows = []
    for row in evaluate.run_sweep(
        records=records,
        video_iterator=video_iterator,
        methods=methods,
        top_k_values=top_k_values,
        clip_bundle=clip_bundle,
        llm_bundle=llm_bundle,
        db_conn=db_conn,
        session_id=session_id,
        max_videos=args.max_videos,
        max_frames=args.max_frames,
        max_answer_frames=args.answer_max_frames,
        kfs_params=kfs_params,
        include_meta=args.include_frame_meta,
        jsonl_path=jsonl_path,
        frame_stride=args.frame_stride,
    ):
        rows.append(row)

    evaluate.write_csv(rows, csv_path)
    db_conn.commit()
    db_conn.close()

    print(f"[done] {csv_path}, {jsonl_path} and {db_path}")
    results.summarize_csv(str(csv_path), group_by="method,top_k")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
