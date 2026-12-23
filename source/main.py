"""KFS evaluation baseline — Experiment Flow (linear, no argparse).

Edit the ``CONFIG`` dict at the top to change the run.  Everything else is
the straight-line pipeline from REQUIREMENTS.md / DESIGN.md:

    for video in load_dataset():
        for kfs_method in KFS_METHODS:
            keyframes = kfs_method.select(video)           # Stage 1
            save_to_db(video_id, keyframes)                # store + CLIP features
            for question in video.questions:
                top_k_ids = clip_top_k(db, question, k)    # Stage 2: cosine similarity
                frames = db.load(top_k_ids)
                answer = vlm.ask(frames, question, options)  # Stage 3
                score = scorer(answer, question)           # Stage 4
                log_result(...)
            flush_db(video_id, kfs_method)                 # Stage 5: clean slate
"""

import random
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from source import datasets
from source import kfs
from source import db as db_module
from source import embedder as embedder_module
from source import vlm as vlm_module
from source import results


# ---------------------------------------------------------------------------
# CONFIG — change here; no command-line parser
# ---------------------------------------------------------------------------
CONFIG = {
    "dataset": "vsi",
    "vsi_config": "debiased",
    "methods": ["uniform"],      # smoke test: single method
    "top_k": [8],                # smoke test: single top-k
    "max_videos": 1,             # smoke test: single video
    "seed": 42,
    "out_dir": "runs",
    "vlm_model": "Qwen/Qwen3-VL-4B-Instruct",
    "clip_model": "openai/clip-vit-base-patch32",
    "kfs_params": {},            # e.g. {"cascade": {"min_scene_change": 0.95}}
    "include_meta": False,       # per-frame metadata in VLM prompt
    "max_answer_frames": None,   # cap frames fed to VLM (None = no effective limit)
}


def main():
    # ---------- Reproducibility ----------
    random.seed(CONFIG["seed"])
    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    session_id = (
        datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        + "_"
        + str(uuid.uuid4())[:8]
    )

    # ---------- Preflight: validate dataset BEFORE any model loads ----------
    options = {"config": CONFIG["vsi_config"]} if CONFIG["dataset"] == "vsi" else {}
    records = datasets.load_records(CONFIG["dataset"], options)
    ok, issues = datasets.validate(
        dataset_name=CONFIG["dataset"],
        config=options,
        max_videos=CONFIG["max_videos"],
        records=records,
    )
    if not ok:
        raise RuntimeError("dataset preflight failed: " + "; ".join(issues))

    scenes = sorted({r.scene_name for r in records})
    if CONFIG["max_videos"] is not None:
        scenes = scenes[:CONFIG["max_videos"]]

    # ---------- Load models once ----------
    clip_bundle = embedder_module.load_clip(CONFIG["clip_model"])
    vlm_bundle = vlm_module.load_vlm(CONFIG["vlm_model"])

    # ---------- Output ----------
    run_dir = Path(CONFIG["out_dir"]) / session_id
    run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / "results.csv"
    db_path = run_dir / "features.db"
    db_conn = db_module.connect(db_path)

    # ---------- Methods ----------
    if "all" in CONFIG["methods"]:
        methods = list(kfs.KFS_METHODS)
    else:
        methods = list(dict.fromkeys(CONFIG["methods"]))

    top_k_values = sorted(set(CONFIG["top_k"]))

    rows = []
    for scene_name in scenes:
        # Resolve video source for this scene
        video_source = None
        for s_name, s_source in datasets.iter_videos(
            records, target_scenes={scene_name}
        ):
            video_source = s_source
            break
        if video_source is None:
            continue

        video_id = scene_name
        scene_questions = [r for r in records if r.scene_name == scene_name]

        for method_id in methods:
            # ---------- Stage 1: question-agnostic KFS ----------
            params = CONFIG["kfs_params"].get(method_id, {})
            method = kfs.build_method(method_id, params)
            frames, kfs_metrics = kfs.perform_kfs(video_source, method)

            if not frames:
                db_module.clear_video(db_conn, video_id, method_id)
                continue

            # ---------- CLIP encode keyframes once, save to SQLite ----------
            frame_by_idx = {}
            for f in frames:
                vec, _ = embedder_module.embed_image(clip_bundle, f.image)
                db_module.save_frame(
                    conn=db_conn,
                    video_id=video_id,
                    frame_idx=f.frame_idx,
                    timestamp=f.timestamp,
                    image_path="",
                    kfs_method=method_id,
                    sharpness=f.sharpness,
                    trigger_score=f.trigger_score,
                    features=vec,
                )
                frame_by_idx[f.frame_idx] = f
            db_conn.commit()

            # Pre-compute per-frame metadata lines for the VLM prompt
            if CONFIG["include_meta"]:
                frame_meta_lines = {
                    f.frame_idx: (
                        f"  [{f.frame_idx}] t={f.timestamp}s "
                        f"(motion={f.motion_label}, sharpness={f.sharpness:.1f}, "
                        f"trigger={f.trigger_score:.3f}, stage={f.stage_reached})"
                    )
                    for f in frames
                }
            else:
                frame_meta_lines = {}

            # ---------- Stages 2-4 per question ----------
            for question in scene_questions:
                # Stage 2: CLIP embed question -> cosine similarity -> Top-K
                q_vec, _ = embedder_module.embed_text(clip_bundle, question.question)

                for top_k in top_k_values:
                    top_k_ids = db_module.search_top_k(
                        db_conn, video_id, method_id, q_vec, top_k
                    )
                    selected_frames = [frame_by_idx[idx] for idx in top_k_ids]

                    # Build per-frame metadata for the selected frames
                    if CONFIG["include_meta"]:
                        selected_meta_text = "\n".join(
                            frame_meta_lines[idx] for idx in top_k_ids
                        )
                    else:
                        selected_meta_text = ""

                    # Stage 3: VLM answers using EXACTLY these Top-K frames
                    answer = vlm_module.ask_vlm(
                        vlm_bundle,
                        selected_frames,
                        question.question,
                        question.options,
                        question.task_type,
                        frame_meta_text=selected_meta_text,
                        include_meta=CONFIG["include_meta"],
                        max_frames=CONFIG["max_answer_frames"],
                    )

                    # Stage 4: score
                    score = datasets.evaluate_record(
                        question, prediction=answer, selected_frames=selected_frames
                    )

                    result = {
                        "session_id": session_id,
                        "method": method_id,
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
                        "diversity": 0.0,
                        "runtime_sec": 0.0,
                        "selected_frame_indices": str(top_k_ids),
                    }
                    rows.append(result)

            # ---------- Stage 5: flush DB after each (video, method) ----------
            db_module.clear_video(db_conn, video_id, method_id)

    # ---------- Write results.csv ----------
    results.write_results(rows, csv_path)
    db_conn.commit()
    db_conn.close()

    print(f"[done] {csv_path} and {db_path}")

    # ---------- Print summary ----------
    results.summarize_csv(csv_path, group_by="method,top_k")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
