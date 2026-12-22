"""Baseline evaluation: all KFS methods x both pipelines x top-k budgets.

    python -m src.main                                   # full baseline
    python -m src.main --method farneback --pipeline topk
    python -m src.main --pipeline both --top-k 8 16 32 --max-videos 5
"""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import random

import numpy as np
import torch
from tqdm import tqdm

from src import answering, datasets, kfs, pipeline

PIPELINES = ("topk", "decision")
CSV_FIELDS = [
    "method", "pipeline", "dataset", "top_k", "accuracy", "ci_low", "ci_high",
    "avg_kfs", "keep_pct", "ms_per_frame",
]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="KFS baseline benchmark")
    p.add_argument(
        "--method", action="append", choices=list(kfs.KFS_METHODS) + ["all"],
        help="KFS method (repeatable; default: all nine methods)",
    )
    p.add_argument("--pipeline", choices=PIPELINES + ("both",), default="both")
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
    p.add_argument("--vlm", default=answering.DEFAULT_VLM)
    p.add_argument("--clip", default="openai/clip-vit-base-patch32")
    p.add_argument("--clip-device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--retrieval", default="topk", choices=["topk", "mmr", "nms"])
    p.add_argument("--diversity-weight", type=float, default=0.25)
    p.add_argument("--nms-sim-thresh", type=float, default=0.90)
    p.add_argument("--nms-min-gap", type=float, default=0.0)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--decision-max-frames", type=int, default=16)
    p.add_argument("--answer-max-frames", type=int, default=answering.MAX_ANSWER_FRAMES)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="runs", help="output root directory")
    return p.parse_args(argv)


def dataset_options(args):
    """Translate dataset flags into the options expected by datasets.load_records."""
    if args.dataset == "vsi":
        return {"config": args.vsi_config}
    if args.dataset == "openeqa":
        return {"annotations_path": args.annotations, "frames_dir": args.frames_dir}
    if args.dataset == "ego4d_nlq":
        return {"annotations_path": args.annotations, "clips_dir": args.clips_dir}
    return {"annotation_path": args.annotations, "video_root": args.frames_dir}


def bootstrap_ci(values, seed=42, samples=2000):
    """Seeded 95% bootstrap confidence interval of the mean."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = np.mean(arr[rng.integers(0, arr.size, size=(samples, arr.size))], axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate(args, records, scenes, by_scene, run_dir):
    methods = (
        list(kfs.KFS_METHODS)
        if not args.method or "all" in args.method
        else list(dict.fromkeys(args.method))
    )
    pipelines = PIPELINES if args.pipeline == "both" else (args.pipeline,)
    top_k = sorted(set(args.top_k))
    score_dir = run_dir / "score_matrices"
    score_dir.mkdir(parents=True, exist_ok=True)

    scores = defaultdict(list)
    categories = defaultdict(list)
    kfs_stats = defaultdict(list)
    per_question = []

    for pipe_name in tqdm(pipelines, desc="pipeline"):
        pipe = pipeline.Pipeline(pipe_name, args)
        for method_id in tqdm(methods, desc=f"{pipe_name} method"):
            videos = datasets.iter_videos(records, target_scenes=set(scenes))
            for scene, source in tqdm(videos, desc=f"{pipe_name}/{method_id} video"):
                state = {
                    "records": by_scene[scene],
                    "video_source": source,
                    "args": args,
                    "method": method_id,
                    "answer_cache": {},
                }
                pipe.select(state)
                kfs_stats[(method_id, pipe_name)].append(state["kfs_metrics"])
                np.savez_compressed(
                    score_dir / f"{pipe_name}_{method_id}_{scene}.npz",
                    score_matrix=np.asarray(state["score_matrix"]),
                    question_ids=[r.id for r in state["records"]],
                )
                for k in top_k:
                    sub = dict(state)
                    sub["ranked_indices"] = [idx[:k] for idx in state["ranked_indices"]]
                    pipe.answer_and_score(sub)
                    for qi, (record, prediction, value, frames) in enumerate(
                        sub["eval_results"]
                    ):
                        arm = (method_id, pipe_name, k)
                        scores[arm].append(float(value))
                        categories[arm + (record.question_type,)].append(float(value))
                        per_question.append(
                            {
                                "method": method_id,
                                "pipeline": pipe_name,
                                "top_k": k,
                                "scene": scene,
                                "question_id": record.id,
                                "question_type": record.question_type,
                                "prediction": prediction,
                                "ground_truth": record.ground_truth,
                                "score": float(value),
                                "selected_frames": [
                                    {
                                        "frame_idx": frame.frame_idx,
                                        "timestamp": frame.timestamp,
                                        "score": round(
                                            float(state["score_matrix"][qi, idx]), 4
                                        ),
                                    }
                                    for idx, frame in zip(sub["ranked_indices"][qi], frames)
                                ],
                            }
                        )
            pipeline.clear_models()
    return scores, categories, kfs_stats, per_question


def summarize(scores, kfs_stats, args):
    rows = []
    for (method, pipe_name, k), values in sorted(scores.items()):
        low, high = bootstrap_ci(values, args.seed)
        stats = kfs_stats[(method, pipe_name)]
        mean = lambda key: float(np.mean([s[key] for s in stats])) if stats else 0.0
        rows.append(
            {
                "method": method,
                "pipeline": pipe_name,
                "dataset": args.dataset,
                "top_k": k,
                "accuracy": float(np.mean(values)) if values else 0.0,
                "ci_low": low,
                "ci_high": high,
                "avg_kfs": mean("n_selected"),
                "keep_pct": mean("keep_pct"),
                "ms_per_frame": mean("ms_per_frame"),
            }
        )
    return rows


def write_outputs(run_dir, rows, categories, per_question, args):
    with open(run_dir / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with open(run_dir / "per_question.jsonl", "w", encoding="utf-8") as handle:
        for entry in per_question:
            handle.write(json.dumps(entry) + "\n")

    max_k = max(args.top_k)
    lines = [
        "# KFS baseline report",
        "",
        f"- Dataset: `{args.dataset}` / `{args.vsi_config if args.dataset == 'vsi' else 'local'}`",
        f"- Videos: {args.max_videos or 'all'}",
        f"- Pipelines: `{' + '.join((args.pipeline,) if args.pipeline != 'both' else PIPELINES)}`",
        f"- KFS methods: {', '.join(args.method or list(kfs.KFS_METHODS))}",
        f"- Top-K: {args.top_k}",
        f"- VLM: `{args.vlm}` | CLIP: `{args.clip}`",
        f"- Prompt hash: `{answering.prompt_signature()}` | Seed: {args.seed}",
        "",
        "| KFS method | Pipeline | Top-K | Accuracy | 95% CI | Avg KFs | Keep % | ms/frame |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            "| {method} | {pipeline} | {top_k} | {accuracy:.2%} | "
            "[{ci_low:.2%}, {ci_high:.2%}] | {avg_kfs:.1f} | {keep_pct:.1f}% | "
            "{ms_per_frame:.2f} |".format(**row)
        )
    by_type = {
        key: float(np.mean(values)) for key, values in sorted(categories.items())
    }
    with open(run_dir / "per_category.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "pipeline", "top_k", "question_type", "accuracy"])
        for key, value in by_type.items():
            writer.writerow(list(key) + [f"{value:.6f}"])
    lines += ["", f"## Per-category accuracy (Top-{max_k})", "",
              "| KFS method | Pipeline | Top-K | Category | Accuracy |",
              "| --- | --- | --- | --- | --- |"]
    for key, value in by_type.items():
        if key[2] == max_k:
            lines.append("| {} | {} | {} | {} | {:.2%} |".format(*key, value))
    (run_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "created": datetime.now(timezone.utc).isoformat(),
                "args": vars(args),
                "prompt_hash": answering.prompt_signature(),
                "torch": torch.__version__,
                "transformers": __import__("transformers").__version__,
                "video_ids": sorted({e["scene"] for e in per_question}),
                "rows": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main(argv=None):
    args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    options = dataset_options(args)
    ok, issues = datasets.validate(args.dataset, options, max_videos=args.max_videos)
    if not ok:
        raise RuntimeError("dataset preflight failed: " + "; ".join(issues))

    records = datasets.load_records(args.dataset, options)
    by_scene = defaultdict(list)
    for record in records:
        by_scene[record.scene_name].append(record)
    scenes = sorted(by_scene)[: args.max_videos]

    run_dir = Path(args.out) / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    scores, categories, kfs_stats, per_question = evaluate(
        args, records, scenes, by_scene, run_dir
    )
    write_outputs(
        run_dir, summarize(scores, kfs_stats, args), categories, per_question, args
    )
    print(f"[done] {run_dir}/report.md and {run_dir}/summary.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
