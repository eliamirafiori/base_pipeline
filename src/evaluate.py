"""Run one experiment: (video, kfs_method, top_k) -> score + metrics.

Linear flow:
  1. KFS selects keyframes (question-agnostic, Stage 1)
  2. CLIP embeds keyframes -> saved to SQLite with `features` column
  3. CLIP embeds question -> cosine similarity -> Top-K frames
  4. Qwen answers using Top-K frames + question + options
  5. Score answer -> return dict for CSV logging
"""

import csv
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src import clip as clip_module
from src import db as db_module
from src import datasets
from src import kfs as kfs_module
from src import llm as llm_module


def run_one(
    video_source,
    record,
    kfs_method_id,
    top_k,
    clip_bundle,
    llm_bundle,
    db_conn,
    video_id,
    max_frames=None,
):
    """Run a single (video, method, top_k) experiment for one question.

    Returns a dict with score and metrics, suitable for a CSV row.
    """
    started = time.perf_counter()

    # ---------- Stage 1: question-agnostic KFS ----------
    method = kfs_module.build_method(kfs_method_id)
    frames, kfs_metrics = kfs_module.perform_kfs(
        video_source, method, max_frames=max_frames
    )

    # ---------- Save keyframes to SQLite with CLIP features ----------
    frame_embeds = clip_module.encode_frames(
        clip_bundle, [f.image for f in frames], batch_size=32
    )
    for i, f in enumerate(frames):
        db_module.save_frame(
            conn=db_conn,
            video_id=video_id,
            frame_idx=f.frame_idx,
            timestamp=f.timestamp,
            image_path="",  # not stored on disk; kept for schema completeness
            kfs_method=kfs_method_id,
            sharpness=f.sharpness,
            trigger_score=f.trigger_score,
            features=frame_embeds[i].cpu().numpy(),
        )

    # ---------- Stage 2: CLIP cosine similarity -> Top-K ----------
    question_text = record.question
    text_embed = clip_module.encode_text(clip_bundle, [question_text])  # (1, 512)
    if frame_embeds.shape[0] == 0:
        ranked = []
        sim_row = np.zeros(0, dtype=np.float32)
    else:
        sim = (text_embed @ frame_embeds.T).squeeze(0)  # (N,)
        sim_row = sim.float().cpu().numpy()
        k = min(top_k, len(frames))
        ranked = np.argsort(-sim_row)[:k].tolist()

    selected_frames = [frames[i] for i in ranked]

    # ---------- Stage 3: Qwen answers ----------
    answer = llm_module.ask_vlm(
        llm_bundle,
        selected_frames,
        record.question,
        record.options,
        record.task_type,
    )

    # ---------- Stage 4: score ----------
    score = datasets.evaluate_record(
        record, prediction=answer, selected_frames=selected_frames
    )

    runtime_sec = time.perf_counter() - started

    # ---------- Diversity of selected frames ----------
    if len(ranked) > 1:
        sel_embeds = frame_embeds[ranked]  # (k, 512)
        sim_mat = sel_embeds @ sel_embeds.T  # (k, k)
        n = sim_mat.shape[0]
        mask = ~torch.eye(n, dtype=bool, device=sim_mat.device)
        off_diag = sim_mat[mask].cpu().numpy()
        diversity = float(1.0 - np.mean(off_diag)) if off_diag.size > 0 else 0.0
    else:
        diversity = 0.0

    return {
        "method": kfs_method_id,
        "top_k": top_k,
        "video_id": video_id,
        "question_id": record.id,
        "accuracy": float(score),
        "avg_kfs": float(kfs_metrics["n_selected"]),
        "keep_pct": float(kfs_metrics["keep_pct"]),
        "ms_per_frame": float(kfs_metrics["ms_per_frame"]),
        "diversity": diversity,
        "runtime_sec": runtime_sec,
    }


def run_sweep(
    records,
    video_iterator,
    methods,
    top_k_values,
    clip_bundle,
    llm_bundle,
    db_conn,
    max_videos=None,
):
    """Run the full sweep: dataset -> video -> method -> top_k -> question.

    Yields one CSV row dict per (video, method, top_k, question).
    """
    scenes = sorted({r.scene_name for r in records})
    if max_videos is not None:
        scenes = scenes[:max_videos]

    by_scene = defaultdict(list)
    for r in records:
        by_scene[r.scene_name].append(r)

    video_id_counter = 0
    for scene_name, video_source in tqdm(
        video_iterator(target_scenes=set(scenes)),
        desc="videos",
        total=len(scenes),
    ):
        video_id = f"{scene_name}_{video_id_counter}"
        video_id_counter += 1
        scene_questions = by_scene[scene_name]

        for method_id in tqdm(methods, desc=f"{scene_name} methods", leave=False):
            for top_k in top_k_values:
                for record in scene_questions:
                    yield run_one(
                        video_source=video_source,
                        record=record,
                        kfs_method_id=method_id,
                        top_k=top_k,
                        clip_bundle=clip_bundle,
                        llm_bundle=llm_bundle,
                        db_conn=db_conn,
                        video_id=video_id,
                    )


def write_csv(rows, out_path):
    """Write list of row dicts to CSV."""
    fieldnames = [
        "method", "top_k", "video_id", "question_id", "accuracy",
        "avg_kfs", "keep_pct", "ms_per_frame", "diversity", "runtime_sec",
    ]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)