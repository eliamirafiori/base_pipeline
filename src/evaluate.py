"""Run one experiment: (video, kfs_method, top_k) -> score + metrics.

Linear flow per session:
  1. KFS selects keyframes (question-agnostic, Stage 1) — once per (video, method)
  2. CLIP embeds keyframes → saved to SQLite with `features` column — once per (video, method)
  3. CLIP embeds question → cosine similarity vs all frame vectors → Top-K — per question
  4. Qwen answers using EXACTLY those Top-K frames + question + options + frame metadata — per question
  5. Score answer -> return dict for CSV logging — per question
  6. DB flushed after each (video, method) — clean slate for next KFS method

This guarantees zero contamination:
  - The VLM only sees frames selected by CLIP Top-K (no linspace downsampling)
  - Each top_k budget gets independent selection from CLIP rankings
  - DB is wiped between KFS methods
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


def _frame_meta_line(f) -> str:
    """Build a one-line metadata description for a Frame.

    Helps the VLM understand which frames are high-motion/novelty vs
    stationary/blurry, so it can weight them appropriately.
    """
    return (
        f"  [{f.frame_idx}] t={f.timestamp}s "
        f"(motion={f.motion_label}, sharpness={f.sharpness:.1f}, "
        f"trigger={f.trigger_score:.3f}, stage={f.stage_reached})"
    )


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
):
    """Run all questions for one (video, KFS method) combination.

    Stage 1 + CLIP encoding runs once per (video, method).
    Stages 2-4 run per question with independent Top-K selection.
    DB is flushed when this function returns.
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

    # Pre-compute per-frame metadata lines for the VLM prompt
    frame_meta_lines = [_frame_meta_line(f) for f in frames]
    frame_meta_text = "\n".join(frame_meta_lines)

    results = []

    # ---------- Stages 2-4 per question ----------
    for question in scene_questions:
        q_started = time.perf_counter()

        # Stage 2: CLIP cosine similarity -> Top-K indices
        text_embed = clip_module.encode_text(clip_bundle, [question.question])  # (1, 512)
        sim = (text_embed @ frame_embeds.T).squeeze(0)  # (N,)
        sim_row = sim.float().cpu().numpy()

        for top_k in top_k_values:
            k = min(top_k, len(frames))
            ranked = np.argsort(-sim_row)[:k].tolist()
            selected_frames = [frames[i] for i in ranked]

            # Build per-frame metadata for the selected frames (chronological order)
            selected_meta_lines = [
                frame_meta_lines[i] for i in sorted(ranked)
            ]
            selected_meta_text = "\n".join(selected_meta_lines)

            # Stage 3: Qwen answers using EXACTLY these Top-K frames,
            # with frame metadata embedded in the prompt
            answer = llm_module.ask_vlm_with_meta(
                llm_bundle,
                selected_frames,
                question.question,
                question.options,
                question.task_type,
                selected_meta_text,
                max_frames=max_answer_frames,
            )

            # Stage 4: score
            score = datasets.evaluate_record(
                question, prediction=answer, selected_frames=selected_frames
            )

            q_runtime = time.perf_counter() - q_started

            # Diversity among selected frames
            if len(ranked) > 1:
                sel_embeds = frame_embeds[ranked]  # (k, 512)
                sim_mat = sel_embeds @ sel_embeds.T  # (k, k)
                n = sim_mat.shape[0]
                mask = ~torch.eye(n, dtype=bool, device=sim_mat.device)
                off_diag = sim_mat[mask].cpu().numpy()
                diversity = float(1.0 - np.mean(off_diag)) if off_diag.size > 0 else 0.0
            else:
                diversity = 0.0

            results.append(
                {
                    "session_id": session_id,
                    "method": kfs_method_id,
                    "top_k": top_k,
                    "video_id": video_id,
                    "question_id": question.id,
                    "accuracy": float(score),
                    "avg_kfs": float(kfs_metrics["n_selected"]),
                    "keep_pct": float(kfs_metrics["keep_pct"]),
                    "ms_per_frame": float(kfs_metrics["ms_per_frame"]),
                    "diversity": diversity,
                    "runtime_sec": q_runtime,
                }
            )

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
):
    """Run the full sweep: dataset -> video -> method -> top_k -> question.

    For each video and each KFS method:
      1. Stage 1 runs once (KFS + CLIP encode + save to DB)
      2. For each question: CLIP cosine similarity -> Top-K -> VLM answers -> score
      3. DB flushed before next method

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
            for row in run_video_method(
                video_source=video_source,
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
            ):
                yield row


def write_csv(rows, out_path):
    """Write list of row dicts to CSV."""
    fieldnames = [
        "session_id", "method", "top_k", "video_id", "question_id", "accuracy",
        "avg_kfs", "keep_pct", "ms_per_frame", "diversity", "runtime_sec",
    ]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)