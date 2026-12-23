"""Flat, flag-driven baseline runner.

    python -m src.main                                   # all 9 methods x top-k [8,16,32]
    python -m src.main --method farneback --top-k 16
    python -m src.main --method uniform --method cascade --max-videos 10
"""

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
import random
import uuid

import numpy as np
import torch

from src import datasets, evaluate, kfs, db as db_module, llm, clip as clip_module

PIPELINES = ("topk",)  # only Pipeline 1 (CLIP Top-K) for now
CSV_FIELDS = [
    "session_id", "method", "top_k", "video_id", "question_id", "question_type",
    "prediction", "ground_truth", "accuracy", "avg_kfs", "keep_pct",
    "ms_per_frame", "diversity", "runtime_sec", "selected_frame_indices",
]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="KFS baseline benchmark")
    p.add_argument(
        "--method", action="append", choices=list(kfs.KFS_METHODS) + ["all"],
        help="KFS method (repeatable; default: all nine methods)",
    )
    p.add_argument("--pipeline", choices=PIPELINES, default="topk")
    p.add_argument("--top-k", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument(
        "--dataset", default="vsi",
        choices=["vsi", "openeqa", "ego4d_nlq", "hd_epic", "castle"],
    )
    p.add_argument("--vsi-config", default="debiased", choices=list(datasets.VSI_CONFIGS))
    p.add_argument("--annotations", default=None, help="annotation file (non-VSI)")
    p.add_argument("--frames-dir", default=None, help="frames/videos dir (non-VSI)")
    p.add_argument("--clips-dir", default=None, help="Ego4D clips dir")
    p.add_argument("--max-videos", type=int, default=None)
    p.add_argument("--max-frames", type=int, default=None, help="Stage-1 keyframe cap")
    p.add_argument("--vlm", default=llm.DEFAULT_VLM)
    p.add_argument("--clip", default="openai/clip-vit-base-patch32")
    p.add_argument("--clip-device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--answer-max-frames", type=int, default=None, help="max frames fed to VLM (default: no effective limit, 128)")
    p.add_argument(
        "--kfs-params", type=str, default=None,
        help="JSON dict of KFS method parameter overrides, e.g. '{\"cascade\": {\"min_scene_change\": 0.95}}'",
    )
    p.add_argument(
        "--include-frame-meta", action="store_true", default=False,
        help="Include per-frame metadata (motion, sharpness, trigger, stage) in VLM prompt",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="runs", help="output root directory")
    return p.parse_args(argv)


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

    # Each run is a session; all rows in results.csv carry this session_id.
    session_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + "_" + str(uuid.uuid4())[:8]

    # ---------- Preflight ----------
    options = dataset_options(args)
    # Load records once; pass to validate() to avoid double dataset loading.
    records = datasets.load_records(args.dataset, options)
    ok, issues = datasets.validate(dataset_name=args.dataset, options=options,
                                   max_videos=args.max_videos, records=records)
    if not ok:
        raise RuntimeError("dataset preflight failed: " + "; ".join(issues))

    # ---------- Load dataset ----------
    video_iterator = lambda target_scenes=None: datasets.iter_videos(
        records, target_scenes=target_scenes
    )

    # ---------- Load models once ----------
    clip_bundle = clip_module.get_clip(args.clip, args.clip_device)
    llm_bundle = llm.load_vlm(args.vlm)

    # ---------- Methods ----------
    methods = (
        list(kfs.KFS_METHODS)
        if not args.method or "all" in args.method
        else list(dict.fromkeys(args.method))
    )
    top_k = sorted(set(args.top_k))

    # ---------- KFS params ----------
    kfs_params = {}
    if args.kfs_params:
        kfs_params = json.loads(args.kfs_params)

    # ---------- Output ----------
    run_dir = Path(args.out) / session_id
    run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / "results.csv"
    jsonl_path = run_dir / "results.jsonl"
    db_path = run_dir / "features.db"

    db_conn = db_module.connect(db_path)

    rows = []
    for row in evaluate.run_sweep(
        records=records,
        video_iterator=video_iterator,
        methods=methods,
        top_k_values=top_k,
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
    ):
        rows.append(row)

    evaluate.write_csv(rows, csv_path)
    db_conn.commit()
    db_conn.close()

    print(f"[done] {csv_path} and {db_path}")

    # ----- Automatic per-run summary: accuracy per method × top_k -----
    print()
    evaluate_summarize(csv_path, sort_by="accuracy", ascending=False, group_by="method,top_k")

    return 0


# ---------------------------------------------------------------------------
# Utility: read results.csv and print an ordered table with directional arrows
# ---------------------------------------------------------------------------
# Arrow meaning:  ↑ = higher is better   ↓ = lower is better
_METRIC_DIRECTION = {
    "accuracy": True,      # higher = better
    "avg_kfs": False,      # fewer keyframes = more efficient
    "keep_pct": False,     # lower compression = better
    "ms_per_frame": False, # lower = faster
    "diversity": True,     # higher = more diverse viewpoints
    "runtime_sec": False,  # lower = faster
}


def _arrow(col: str) -> str:
    """Return an up/down arrow suffix for a metric column."""
    if col in _METRIC_DIRECTION:
        return " ↑" if _METRIC_DIRECTION[col] else " ↓"
    return ""


def read_results(csv_path: str, sort_by: str = "accuracy", ascending: bool = False, limit: int | None = None):
    """Print results.csv as an ordered table with up/down arrows.

    Args:
        csv_path: Path to a results.csv file produced by a run.
        sort_by: Column name to sort by (default: "accuracy").
        ascending: If True, sort ascending; otherwise descending.
        limit: Max number of rows to print (None = all).
    """
    path = Path(csv_path)
    if not path.exists():
        print(f"[read_results] File not found: {csv_path}")
        return 1

    rows = []
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        for r in reader:
            rows.append(r)

    if not rows:
        print("[read_results] No rows found.")
        return 1

    # Sort
    try:
        rows.sort(key=lambda r: float(r[sort_by]), reverse=not ascending)
    except (ValueError, KeyError):
        print(f"[read_results] Cannot sort by '{sort_by}'. Using file order.")

    if limit is not None:
        rows = rows[:limit]

    # Build header with arrows
    header_cells = {col: f"{col}{_arrow(col)}" for col in fieldnames}

    # Compute column widths
    widths = {col: len(str(col)) for col in fieldnames}
    for r in rows:
        for col in fieldnames:
            widths[col] = max(widths[col], len(str(r.get(col, ""))))

    def fmt_row(cells):
        return " | ".join(str(cells[col]).ljust(widths[col]) for col in fieldnames)

    # Print
    print(f"\nResults: {path}  ({len(rows)} rows)")
    print(fmt_row(header_cells))
    print("-" * len(fmt_row({col: "-" * widths[col] for col in fieldnames})))
    for r in rows:
        print(fmt_row(r))
    print()

    # Summary
    accs = [float(r["accuracy"]) for r in rows if "accuracy" in r]
    if accs:
        print(f"Mean accuracy: {sum(accs) / len(accs):.4f}  "
              f"(best: {max(accs):.4f}, worst: {min(accs):.4f})")
    return 0


# ---------------------------------------------------------------------------
# Utility: summarize results.csv by method (averaging across videos/questions)
# ---------------------------------------------------------------------------
_NUMERIC_COLS = ["accuracy", "avg_kfs", "keep_pct", "ms_per_frame", "diversity", "runtime_sec"]


def evaluate_summarize(csv_path: str, sort_by: str = "accuracy", ascending: bool = False,
                       group_by: str = "method,top_k"):
    """Read results.csv and print an averaged table grouped by method.

    Each row in results.csv is one (video, method, top_k, question) result.
    This function averages all metrics per method (and optionally per top_k)
    so you can compare how each KFS method helps the VLM answer questions.

    Args:
        csv_path: Path to a results.csv file produced by a run.
        sort_by: Column name to sort the summary by (default: "accuracy").
        ascending: If True, sort ascending; otherwise descending.
        group_by: Column to group by (default: "method,top_k").  Use "method" to
            compare KFS methods overall, or "method,top_k" to compare
            method x top_k combinations.
    """
    from collections import defaultdict

    path = Path(csv_path)
    if not path.exists():
        print(f"[summarize_results] File not found: {csv_path}")
        return 1

    rows = []
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        for r in reader:
            rows.append(r)

    if not rows:
        print("[summarize_results] No rows found.")
        return 1

    # Parse group_by (can be a single column or comma-separated list)
    group_cols = [c.strip() for c in group_by.split(",")]

    # Group rows and aggregate numeric columns
    groups = defaultdict(list)
    for r in rows:
        key = tuple(r.get(c, "") for c in group_cols)
        groups[key].append(r)

    # Build summary rows
    summary_rows = []
    for key, group_rows in groups.items():
        n = len(group_rows)
        agg = {}
        for i, col in enumerate(group_cols):
            agg[col] = key[i]
        for col in _NUMERIC_COLS:
            vals = [float(r[col]) for r in group_rows if col in r and r[col] != ""]
            agg[col] = sum(vals) / len(vals) if vals else 0.0
        agg["n_questions"] = n
        summary_rows.append(agg)

    # Sort
    try:
        summary_rows.sort(key=lambda r: float(r[sort_by]), reverse=not ascending)
    except (ValueError, KeyError):
        print(f"[summarize_results] Cannot sort by '{sort_by}'. Using file order.")

    # Determine columns to display
    display_cols = list(group_cols) + ["n_questions"] + _NUMERIC_COLS
    header_cells = {col: f"{col}{_arrow(col)}" for col in display_cols}

    # Compute column widths
    widths = {col: len(str(col)) for col in display_cols}
    for r in summary_rows:
        for col in display_cols:
            widths[col] = max(widths[col], len(str(r.get(col, ""))))

    def fmt_row(cells):
        return " | ".join(str(cells[col]).ljust(widths[col]) for col in display_cols)

    # Print
    group_desc = " + ".join(group_cols)
    print(f"\nSummary by {group_desc}: {path}  ({len(rows)} individual results, "
          f"{len(summary_rows)} groups)")
    print(fmt_row(header_cells))
    print("-" * len(fmt_row({col: "-" * widths[col] for col in display_cols})))
    for r in summary_rows:
        print(fmt_row(r))
    print()

    # Highlight best method
    if sort_by in _NUMERIC_COLS and summary_rows:
        best = summary_rows[0] if not ascending else summary_rows[-1]
        direction = _arrow(sort_by).strip()
        print(f"Best {group_desc} by {sort_by}{direction}: "
              f"{' + '.join(str(best[c]) for c in group_cols)} "
              f"({sort_by}={best[sort_by]:.4f}, n={best['n_questions']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())