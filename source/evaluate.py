"""Single experiment runner: (video, KFS method) -> question results.

Linear flow per session (see REQUIREMENTS.md / DESIGN.md):

    1. KFS selects keyframes (question-agnostic, Stage 1) once per (video, method)
    2. CLIP embeds keyframes -> saved to SQLite ``features`` column
    3. Per question: CLIP embeds question -> cosine similarity -> Top-K
    4. Qwen answers using exactly those Top-K frames (chronological order)
    5. Score answer, compute diversity/runtime, stream row to JSONL + CSV

SQLite rows stay persisted for later learnable-KFS training, but every lookup
is filtered by ``(video_id, kfs_method)`` so KFS methods never contaminate
each other.
"""

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

from source import datasets
from source import db as db_module
from source import embedder as embedder_module
from source import kfs as kfs_module
from source import results as results_module
from source import vlm as vlm_module


def _append_jsonl(path, row):
    """Append one result row as JSONL immediately (crash-safe streaming)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def _frame_meta_text(frames, positions):
    """Format per-frame metadata lines for the selected positions."""
    lines = []
    for pos in positions:
        frame = frames[pos]
        lines.append(
            f"  [{frame.frame_idx}] t={frame.timestamp}s "
            f"(motion={frame.motion_label}, sharpness={frame.sharpness:.1f}, "
            f"trigger={frame.trigger_score:.3f}, stage={frame.stage_reached})"
        )
    return "\n".join(lines)


def _diversity(frame_embeds, positions):
    """1 - mean off-diagonal cosine similarity of the selected embeddings."""
    if len(positions) <= 1:
        return 0.0
    selected = frame_embeds[positions]
    sim_matrix = selected @ selected.T
    mask = ~np.eye(len(positions), dtype=bool)
    off_diag = sim_matrix[mask]
    if off_diag.size == 0:
        return 0.0
    return float(1.0 - np.mean(off_diag))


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
    frame_stride=1,
):
    """Run all questions for one (video, KFS method) combination.

    Stage 1 + CLIP frame encoding runs once per (video, method); stages 2-5
    run per question and per ``top_k``. Returns a list of result row dicts.
    """
    # ---------- Stage 1: question-agnostic KFS ----------
    params = (kfs_params or {}).get(kfs_method_id, {})
    method = kfs_module.build_method(kfs_method_id, params)
    frames, kfs_metrics = kfs_module.perform_kfs(
        video_source,
        method,
        max_frames=max_frames,
        frame_stride=frame_stride,
    )

    # ---------- CLIP encode keyframes once, save to SQLite ----------
    if frames:
        frame_embeds = embedder_module.encode_frames(
            clip_bundle, [frame.image for frame in frames]
        )
        for idx, frame in enumerate(frames):
            db_module.save_frame(
                conn=db_conn,
                video_id=video_id,
                frame_idx=frame.frame_idx,
                timestamp=frame.timestamp,
                image_path="",
                kfs_method=kfs_method_id,
                sharpness=frame.sharpness,
                trigger_score=frame.trigger_score,
                features=frame_embeds[idx],
            )
        db_conn.commit()
    else:
        frame_embeds = np.empty((0, 0), dtype=np.float32)

    rows = []

    # ---------- Stages 2-5 per question ----------
    for question in scene_questions:
        if frames:
            query_vec, _ = embedder_module.embed_text(clip_bundle, question.question)
            sims = frame_embeds @ np.asarray(query_vec, dtype=np.float32)
            ranked = np.argsort(-sims).tolist()
        else:
            ranked = []
        n_frames = len(frames)

        for top_k in top_k_values:
            started = time.perf_counter()

            k = min(top_k, n_frames)
            selected_positions = ranked[:k]

            # Optionally cap frames fed to the VLM: keep the MOST RELEVANT
            # frames (by similarity), then sort chronologically for the prompt.
            vlm_positions = selected_positions
            if max_answer_frames is not None and len(vlm_positions) > max_answer_frames:
                vlm_positions = vlm_positions[:max_answer_frames]
            ordered_positions = sorted(vlm_positions)

            selected_frames = [frames[pos] for pos in ordered_positions]
            selected_indices = [frames[pos].frame_idx for pos in ordered_positions]

            if include_meta:
                selected_meta_text = _frame_meta_text(frames, ordered_positions)
            else:
                selected_meta_text = ""

            # Stage 3: VLM answers using EXACTLY these Top-K frames
            answer = vlm_module.ask_vlm(
                llm_bundle,
                selected_frames,
                question.question,
                question.options,
                question.task_type,
                frame_meta_text=selected_meta_text,
                include_meta=include_meta,
                max_frames=max_answer_frames,
            )

            # Stage 4: score + metrics
            score = datasets.evaluate_record(
                question, prediction=answer, selected_frames=selected_frames
            )
            diversity = _diversity(frame_embeds, selected_positions)
            runtime_sec = time.perf_counter() - started

            row = {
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
                "diversity": diversity,
                "runtime_sec": runtime_sec,
                "selected_frame_indices": json.dumps(selected_indices),
            }
            rows.append(row)

            # Stage 5: crash-safe streaming output
            if jsonl_path is not None:
                _append_jsonl(jsonl_path, row)

    # Rows stay in SQLite keyed by (video_id, kfs_method): isolation comes from
    # filtered queries, not deletion, so data remains for learnable KFS later.
    return rows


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
    frame_stride=1,
):
    """Run dataset -> video -> method -> question -> top_k sweep.

    Yields one flattened result row per (video, method, top_k, question).
    """
    scenes = sorted({record.scene_name for record in records})
    if max_videos is not None:
        scenes = scenes[:max_videos]

    by_scene = defaultdict(list)
    for record in records:
        by_scene[record.scene_name].append(record)

    for scene_name in tqdm(scenes, desc="videos", total=len(scenes)):
        video_id = scene_name
        scene_source = None
        for _, source in video_iterator(target_scenes={scene_name}):
            scene_source = source
            break
        if scene_source is None:
            continue

        scene_questions = by_scene[scene_name]
        for method_id in tqdm(methods, desc=f"{scene_name} methods", leave=False):
            rows = run_video_method(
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
                frame_stride=frame_stride,
            )
            for row in rows:
                yield row


def write_csv(rows, out_path):
    """Write result rows to ``results.csv`` with the shared column order."""
    results_module.write_results(rows, str(out_path))
