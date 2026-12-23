"""Run one experiment: (video, kfs_method, top_k) -> score + metrics.

Linear flow per session:
  1. KFS selects keyframes (question-agnostic, Stage 1) — once per (video, method)
  2. CLIP embeds keyframes → saved to SQLite with `features` column — once per (video, method)
  3. CLIP embeds question → cosine similarity vs all frame vectors → Top-K — per question
  4. Qwen answers using EXACTLY those Top-K frames + question + options + optional frame metadata — per question
  5. Score answer -> return dict for CSV/JSONL logging — per question
  6. DB flushed after each (video, method) — clean slate for next KFS method

This guarantees zero contamination:
  - The VLM only sees frames selected by CLIP Top-K (no linspace downsampling)
  - Each top_k budget gets independent selection from CLIP rankings
  - DB is wiped between KFS methods
"""

import csv
import json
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


def run_video_method(
    video_source,
    scene_questions,
    kfs_method_id,
    top_k_values,
    clip_bundle,
    llm_bundle,
    db_conn,
    video_id,
    session_id,
    max_frames=None,
    max_answer_frames=None,
    kfs_params=None,
    include_meta=False,
    jsonl_path=None,
):
    """Run all questions for one (video, KFS method) combination.

    Stage 1 + CLIP encoding runs once per (video, method).
    Stages 2-4 run per question with independent Top-K selection.
    DB is flushed when this function returns.

    Args:
        jsonl_path: If set, stream each result row as JSONL immediately (crash-safe).
    """
    started = time.perf_counter()

    # ---------- Stage 1: question-agnostic KFS ----------
    params = (kfs_params or {}).get(kfs_method_id, {})
    method = kfs_module.build_method(kfs_method_id, params)
    frames, kfs_metrics = kfs_module.perform_kfs(
        video_source, method, max_frames=max_frames
    )

    if not frames:
        db_module.clear_video(db_conn, video_id, kfs_method_id)
        return []

    # ---------- CLIP encode keyframes once ----------
    frame_embeds = clip_module.encode_frames(
        clip_bundle, [f.image for f in frames], batch_size=32
    )

    # ---------- Save keyframes to SQLite (batched, committed per video+method) ----------
    for i, f in enumerate(frames):
        db_module.save_frame(
            conn=db_conn,
            video_id=video_id,
            frame_idx=f.frame_idx,
            timestamp=f.timestamp,
            image_path="",
            kfs_method=kfs_method_id,
            sharpness=f.sharpness,
            trigger_score=f.trigger_score,
            features=frame_embeds[i].cpu().numpy(),
        )
    db_conn.commit()

    # Pre-compute per-frame metadata lines for the VLM prompt (only if include_meta)
    if include_meta:
        frame_meta_lines = [
            (
                f"  [{f.frame_idx}] t={f.timestamp}s "
                f"(motion={f.motion_label}, sharpness={f.sharpness:.1f}, "
                f"trigger={f.trigger_score:.3f}, stage={f.stage_reached})"
            )
            for f in frames
        ]
    else:
        frame_meta_lines = [""] * len(frames)

    results = []

    # ---------- Stages 2-4 per question ----------
    for question in scene_questions:
        # Stage 2: CLIP cosine similarity -> ranked indices (same for all top_k)
        text_embed = clip_module.encode_text(clip_bundle, [question.question])  # (1, 512)
        sim = (text_embed @ frame_embeds.T).squeeze(0)  # (N,)
        sim_row = sim.float().cpu().numpy()
        full_ranked = np.argsort(-sim_row).tolist()  # all frames ranked by similarity

        # Diversity computed once on full ranking (top-32 subset for diversity)
        if len(full_ranked) > 1:
            k_div = min(32, len(full_ranked))
            sel_embeds = frame_embeds[full_ranked[:k_div]]
            sim_mat = sel_embeds @ sel_embeds.T  # (k, k)
            n = sim_mat.shape[0]
            mask = ~torch.eye(n, dtype=bool, device=sim_mat.device)
            off_diag = sim_mat[mask].cpu().numpy()
            diversity_full = float(1.0 - np.mean(off_diag)) if off_diag.size > 0 else 0.0
        else:
            diversity_full = 0.0

        for top_k in top_k_values:
            top_k_started = time.perf_counter()

            k = min(top_k, len(frames))
            # Sort selected indices chronologically for VLM (temporal order)
            ranked = sorted(full_ranked[:k])
            selected_frames = [frames[i] for i in ranked]

            # Build per-frame metadata for the selected frames (chronological order)
            if include_meta:
                selected_meta_lines = [frame_meta_lines[i] for i in ranked]
                selected_meta_text = "\n".join(selected_meta_lines)
            else:
                selected_meta_text = ""

            # Stage 3: Qwen answers using EXACTLY these Top-K frames,
            # with optional frame metadata embedded in the prompt
            answer = llm_module.ask_vlm(
                llm_bundle,
                selected_frames,
                question.question,
                question.options,
                question.task_type,
                frame_meta_text=selected_meta_text,
                include_meta=include_meta,
                max_frames=max_answer_frames,
            )

            # Stage 4: score
            score = datasets.evaluate_record(
                question, prediction=answer, selected_frames=selected_frames
            )

            top_k_runtime = time.perf_counter() - top_k_started

            # Selected frame indices (chronological order)
            selected_indices = sorted(ranked)

            result = {
                "session_id": session_id,
                "method": kfs_method_id,
                "top_k": top_k,
                "video_id": video_id,
                "question_id": question.id,
                "question_type": question.question_type,
                "prediction": answer,
                "ground_truth": question.ground_truth,
                "accuracy": float(score),
                "avg_kfs": float(kfs_metrics["n_selected"]),
                "keep_pct": float(kfs_metrics["keep_pct"]),
                "ms_per_frame": float(kfs_metrics["ms_per_frame"]),
                "diversity": diversity_full,
                "runtime_sec": top_k_runtime,
                "selected_frame_indices": json.dumps(selected_indices),
            }
            results.append(result)

            # Stream to JSONL immediately (crash-safe)
            if jsonl_path is not None:
                with open(jsonl_path, "a", encoding="utf-8") as jf:
                    jf.write(json.dumps(result) + "\n")

    # ---------- Flush DB after each (video, method) ----------
    db_module.clear_video(db_conn, video_id, kfs_method_id)

    return results


def run_sweep(
    records,
    video_iterator,
    methods,
    top_k_values,
    clip_bundle,
    llm_bundle,
    db_conn,
    session_id,
    max_videos=None,
    max_frames=None,
    max_answer_frames=None,
    kfs_params=None,
    include_meta=False,
    jsonl_path=None,
):
    """Run the full sweep: dataset -> video -> method -> top_k -> question.

    For each video and each KFS method:
      1. Stage 1 runs once (KFS + CLIP encode + save to DB)
      2. For each question: CLIP cosine similarity -> Top-K -> VLM answers -> score
      3. DB flushed before next method

    Yields one result dict per (video, method, top_k, question).
    """
    scenes = sorted({r.scene_name for r in records})
    if max_videos is not None:
        scenes = scenes[:max_videos]

    by_scene = defaultdict(list)
    for r in records:
        by_scene[r.scene_name].append(r)

    for scene_name in tqdm(scenes, desc="videos", total=len(scenes)):
        # Use scene_name directly as video_id (deterministic, independent of max-videos)
        video_id = scene_name
        video_source = None  # Will be resolved by iter_videos below

        # Find the video source for this scene
        scene_source = None
        for s_name, s_source in video_iterator(target_scenes={scene_name}):
            scene_source = s_source
            break

        if scene_source is None:
            continue

        scene_questions = by_scene[scene_name]

        for method_id in tqdm(methods, desc=f"{scene_name} methods", leave=False):
            for row in run_video_method(
                video_source=scene_source,
                scene_questions=scene_questions,
                kfs_method_id=method_id,
                top_k_values=top_k_values,
                clip_bundle=clip_bundle,
                llm_bundle=llm_bundle,
                db_conn=db_conn,
                video_id=video_id,
                session_id=session_id,
                max_frames=max_frames,
                max_answer_frames=max_answer_frames,
                kfs_params=kfs_params,
                include_meta=include_meta,
                jsonl_path=jsonl_path,
            ):
                yield result_to_row(row)


def result_to_row(row):
    """Flatten a result dict to CSV-compatible row (drops JSON columns)."""
    return {
        "session_id": row["session_id"],
        "method": row["method"],
        "top_k": row["top_k"],
        "video_id": row["video_id"],
        "question_id": row["question_id"],
        "question_type": row["question_type"],
        "prediction": row["prediction"],
        "ground_truth": row["ground_truth"],
        "accuracy": row["accuracy"],
        "avg_kfs": row["avg_kfs"],
        "keep_pct": row["keep_pct"],
        "ms_per_frame": row["ms_per_frame"],
        "diversity": row["diversity"],
        "runtime_sec": row["runtime_sec"],
        "selected_frame_indices": row["selected_frame_indices"],
    }


def write_csv(rows, out_path):
    """Write list of row dicts to CSV."""
    fieldnames = [
        "session_id", "method", "top_k", "video_id", "question_id", "question_type",
        "prediction", "ground_truth", "accuracy", "avg_kfs", "keep_pct",
        "ms_per_frame", "diversity", "runtime_sec", "selected_frame_indices",
    ]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)