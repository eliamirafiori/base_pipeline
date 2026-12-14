import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import time

import cv2
import numpy as np
from PIL import Image
import torch
from transformers import (
    AutoModelForImageTextToText,
    AutoModelForMultimodalLM,
    AutoProcessor,
)

from base import UniformSamplingMethod
from cascade import EgoMotionAndCascadeKFS
from datasets_kfs import evaluate_record, iter_video_frames, load_benchmark
from methods import (
    ColorHistogramMethod,
    FarnebackOpticalFlowMethod,
    FourierMethod,
    LocalDescriptorMethod,
    LucasKanadeOpticalFlowMethod,
    PixelIntensityMethod,
    QuaternionFourierFusionMethod,
)


# =====================================================================
# 1. STAGE 1: QUESTION-AGNOSTIC KEYFRAME SELECTION
# =====================================================================
def perform_kfs(video_source, kfs_method, max_frames=None, frame_size=(384, 288)):
    """
    Runs any swappable `kfs_method` on `video_source` without seeing the question.
    Works with .mp4 files, OpenEQA image folders, and lists of PIL images.
    """
    sampled_video = []
    sharpness_scores = []
    total_frames = 0

    t_start = time.perf_counter()

    for frame_idx, timestamp, frame_bgr in iter_video_frames(video_source):
        total_frames += 1

        if frame_idx == 0:
            kfs_method.set_reference(frame_bgr)
            score, is_keyframe = 0.0, True
        else:
            score, is_keyframe, current_features = kfs_method.evaluate_frame(frame_bgr)
            if is_keyframe:
                kfs_method.set_reference(frame_bgr, current_features)

        if is_keyframe:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            sharpness_scores.append(sharpness)

            resized_bgr = cv2.resize(
                frame_bgr, frame_size, interpolation=cv2.INTER_AREA
            )
            frame_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
            sampled_video.append(
                {
                    "frame": Image.fromarray(frame_rgb),
                    "frame_idx": frame_idx,
                    "timestamp": timestamp,
                    "sharpness": round(sharpness, 1),
                    "trigger_score": round(float(score), 3),
                    "motion_label": getattr(kfs_method, "last_motion_label", "N/A"),
                    "stage_reached": getattr(kfs_method, "last_stage_reached", 0),
                }
            )

    elapsed_sec = time.perf_counter() - t_start

    if max_frames is not None and len(sampled_video) > max_frames:
        even_indices = np.linspace(0, len(sampled_video) - 1, max_frames, dtype=int)
        sampled_video = [sampled_video[i] for i in even_indices]
        sharpness_scores = [sharpness_scores[i] for i in even_indices]

    timestamps = [item["timestamp"] for item in sampled_video]
    max_gap_sec = float(np.max(np.diff(timestamps))) if len(timestamps) > 1 else 0.0

    denom_frames = max(1, total_frames)
    selected_count = len(sampled_video)
    metrics = {
        "total_frames": float(denom_frames),
        "selected_frames": float(selected_count),
        "compression_ratio": selected_count / denom_frames,
        "avg_sharpness": float(np.mean(sharpness_scores)) if sharpness_scores else 0.0,
        "max_gap_sec": max_gap_sec,
        "latency_ms_per_frame": (elapsed_sec * 1000.0) / denom_frames,
    }

    return sampled_video, metrics


# =====================================================================
# 2. VLM LOADER (SUPPORTS SEPARATE DECISION MODEL AND ANSWER VLM)
# =====================================================================
def load_vlm(model_id="Qwen/Qwen3-VL-4B-Instruct"):
    """Loads a VLM used either as the Stage 2 Decision scorer or VQA model."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    is_ampere_plus = (
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    )
    qwen_attn = "sdpa" if is_ampere_plus else "eager"

    match model_id:
        case "HuggingFaceTB/SmolVLM2-2.2B-Instruct":
            processor = AutoProcessor.from_pretrained(
                model_id, do_image_splitting=False
            )
            model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                dtype=dtype,
                attn_implementation="eager",
            ).to(device)

        case (
            "Qwen/Qwen3-VL-4B-Instruct"
            | "Qwen/Qwen3-VL-2B-Instruct"
            | "Qwen/Qwen3.5-2B"
            | "Qwen/Qwen3.5-4B"
            | "rayruiyang/VST-3B-SFT"
            | "Qwen/Qwen2.5-VL-7B-Instruct"
            | _
        ):
            processor = AutoProcessor.from_pretrained(
                model_id,
                min_pixels=256 * 28 * 28,
                max_pixels=384 * 28 * 28,
            )
            model = AutoModelForMultimodalLM.from_pretrained(
                model_id,
                dtype=dtype,
                device_map="auto",
                attn_implementation=qwen_attn,
            )

    model.eval()
    return {
        "model_id": model_id,
        "model": model,
        "processor": processor,
        "device": device,
        "dtype": dtype,
    }


def _get_yes_no_token_ids(tokenizer):
    """Finds single-token IDs for Yes and No variants in the VLM tokenizer."""
    yes_ids = set()
    no_ids = set()

    for word in ("Yes", "yes", "YES"):
        ids = tokenizer.encode(word, add_special_tokens=False)
        if len(ids) == 1:
            yes_ids.add(ids[0])

    for word in ("No", "no", "NO"):
        ids = tokenizer.encode(word, add_special_tokens=False)
        if len(ids) == 1:
            no_ids.add(ids[0])

    return sorted(yes_ids), sorted(no_ids)


# =====================================================================
# 3. STAGE 2A: FAST BATCHED PER-FRAME YES/NO LOGIT DECISION SCORER
# =====================================================================
@torch.no_grad()
def rank_frames_with_yes_no(
    decision_bundle,
    sampled_video,
    questions,
    max_top_k,
    batch_size=32,
    score_size=(256, 192),
    score_min_pixels=64 * 28 * 28,
    score_max_pixels=96 * 28 * 28,
):
    """
    Scores each individual keyframe by P("Yes" | frame, question) via a single
    forward pass over flattened (question, frame) pairs:
      - Always ranks frames (fixes prefix-slice bug when num_frames <= max_top_k).
      - Temporarily reduces visual token bounds during scoring, then restores.
    """
    num_frames = len(sampled_video)
    if num_frames == 0 or not questions:
        return [[] for _ in questions], np.zeros(
            (len(questions), num_frames), dtype=np.float32
        )

    processor = decision_bundle["processor"]
    model = decision_bundle["model"]
    device = decision_bundle["device"]
    dtype = decision_bundle["dtype"]

    yes_ids, no_ids = _get_yes_no_token_ids(processor.tokenizer)
    small_frames = [
        item["frame"].resize(score_size, Image.BILINEAR) for item in sampled_video
    ]

    # Temporarily lower visual token budget for fast relevance scoring, then restore
    img_proc = getattr(processor, "image_processor", None)
    orig_min = getattr(img_proc, "min_pixels", None)
    orig_max = getattr(img_proc, "max_pixels", None)
    orig_size = (
        dict(img_proc.size)
        if isinstance(getattr(img_proc, "size", None), dict)
        else None
    )
    if orig_min is not None:
        img_proc.min_pixels = score_min_pixels
    if orig_max is not None:
        img_proc.max_pixels = score_max_pixels
    if orig_size is not None and "shortest_edge" in orig_size:
        img_proc.size["shortest_edge"] = score_min_pixels
        img_proc.size["longest_edge"] = score_max_pixels

    orig_padding_side = getattr(processor.tokenizer, "padding_side", "right")
    processor.tokenizer.padding_side = "left"

    try:
        prompts_by_q = []
        for question in questions:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {
                            "type": "text",
                            "text": (
                                f"Question: {question}\n"
                                "Does this image show visual evidence needed to answer "
                                "the question? Reply with only Yes or No."
                            ),
                        },
                    ],
                }
            ]
            prompts_by_q.append(
                processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            )

        pairs = [
            (q_idx, f_idx)
            for q_idx in range(len(questions))
            for f_idx in range(num_frames)
        ]
        score_matrix = np.zeros((len(questions), num_frames), dtype=np.float32)

        for start in range(0, len(pairs), batch_size):
            batch_pairs = pairs[start : start + batch_size]
            batch_prompts = [prompts_by_q[q_i] for q_i, _ in batch_pairs]
            nested_imgs = [[small_frames[f_i]] for _, f_i in batch_pairs]

            inputs = processor(
                text=batch_prompts,
                images=nested_imgs,
                padding=True,
                return_tensors="pt",
            )
            inputs = {
                k: (
                    v.to(device, dtype=dtype) if v.is_floating_point() else v.to(device)
                )
                for k, v in inputs.items()
            }

            next_logits = model(**inputs).logits[:, -1, :].float()
            yes_logit = torch.logsumexp(next_logits[:, yes_ids], dim=-1)
            no_logit = torch.logsumexp(next_logits[:, no_ids], dim=-1)

            probs = (
                torch.softmax(torch.stack([yes_logit, no_logit], dim=-1), dim=-1)[:, 0]
                .cpu()
                .numpy()
            )

            for (q_i, f_i), prob in zip(batch_pairs, probs):
                score_matrix[q_i, f_i] = float(prob)

        k = min(max_top_k, num_frames)
        ranked_indices = np.argsort(-score_matrix, axis=-1)[:, :k].tolist()
        return ranked_indices, score_matrix
    finally:
        processor.tokenizer.padding_side = orig_padding_side
        if orig_min is not None:
            img_proc.min_pixels = orig_min
        if orig_max is not None:
            img_proc.max_pixels = orig_max
        if orig_size is not None:
            img_proc.size = orig_size


# =====================================================================
# 4. STAGE 2B: MULTI-FRAME VQA INFERENCE
# =====================================================================
@torch.no_grad()
def ask_vlm(vlm_bundle, keyframes, question, options=None, task_type="mc"):
    """Queries the answer VLM on chronologically ordered keyframes."""
    if not keyframes:
        return ""

    frames = [item["frame"] for item in keyframes]
    timestamps = ", ".join(f"{item['timestamp']}s" for item in keyframes)

    if task_type == "mc" and options:
        choices_str = " ".join(options)
        query_text = (
            f"Chronological video frames at timestamps [{timestamps}].\n"
            f"Question: {question}\n"
            f"Options: {choices_str}\n"
            "Reply with only the option letter (A, B, C, or D)."
        )
        max_tokens = 12
    elif task_type == "numerical":
        query_text = (
            f"Chronological video frames at timestamps [{timestamps}].\n"
            f"Question: {question}\n"
            "Reply with only a single number."
        )
        max_tokens = 12
    else:
        query_text = (
            f"Chronological video frames at timestamps [{timestamps}].\n"
            f"Question: {question}\n"
            "Reply concisely in one short phrase or sentence."
        )
        max_tokens = 32

    content = [{"type": "image"} for _ in frames]
    content.append({"type": "text", "text": query_text})
    messages = [{"role": "user", "content": content}]

    processor = vlm_bundle["processor"]
    model = vlm_bundle["model"]
    device = vlm_bundle["device"]
    dtype = vlm_bundle["dtype"]

    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=prompt, images=frames, return_tensors="pt")
    inputs = {
        key: (
            val.to(device, dtype=dtype) if val.is_floating_point() else val.to(device)
        )
        for key, val in inputs.items()
    }

    prompt_len = inputs["input_ids"].shape[1]
    output_ids = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
    return processor.decode(
        output_ids[0, prompt_len:], skip_special_tokens=True
    ).strip()


# =====================================================================
# 5. MAIN TWO-STAGE EVALUATION PIPELINE (STAGE 1 KFS + JEV YES/NO)
# =====================================================================
def _slugify(text):
    return re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()


def build_kfs_methods():
    """Returns the list of swappable Stage 1 KFS methods to benchmark."""
    return [
        UniformSamplingMethod(step=30),
        FourierMethod(threshold=0.55, blur_thresh=15.0),
        PixelIntensityMethod(threshold=70.0),
        ColorHistogramMethod(threshold=0.70, grid_size=(2, 2)),
        LocalDescriptorMethod(threshold=0.96, n_features=250),
        LucasKanadeOpticalFlowMethod(
            threshold=120.0, max_corners=150, min_survival_ratio=0.50
        ),
        FarnebackOpticalFlowMethod(threshold=65.0, grid_size=(160, 120)),
        EgoMotionAndCascadeKFS(
            min_pixel_diff=20.0,
            min_flow_disp=45.0,
            min_sharpness=15.0,
            min_scene_change=0.90,
            max_gap_frames=60,
        ),
        # QuaternionFourierFusionMethod(threshold=0.52, blur_thresh=15.0, adaptive=True),
    ]


def main(
    dataset_name="vsi",
    dataset_kwargs=None,
    decision_model="Qwen/Qwen3-VL-4B-Instruct",
    vlm_model="Qwen/Qwen3-VL-4B-Instruct",
    max_videos=None,
    max_kfs_frames=None,
    top_k_values=(8, 16, 32),
    yes_no_batch_size=32,
    save_scores_dir="results/jev_scores",
    save_json_path=None,
):
    top_k_list = sorted(set(top_k_values))
    max_top_k = max(top_k_list)

    # 1. Load dataset records & scene video streamer
    records, iter_videos = load_benchmark(dataset_name, **(dataset_kwargs or {}))
    questions_by_scene = defaultdict(list)
    for q in records:
        questions_by_scene[q["scene_name"]].append(q)

    all_scenes = sorted(questions_by_scene.keys())
    selected_scenes = set(all_scenes[:max_videos] if max_videos else all_scenes)
    total_q = sum(len(questions_by_scene[s]) for s in selected_scenes)
    needs_vlm = any(
        q["task_type"] != "temporal_grounding"
        for s in selected_scenes
        for q in questions_by_scene[s]
    )

    print(
        f"Loaded {dataset_name.upper()}: {total_q} questions across "
        f"{len(selected_scenes)} videos (decision={decision_model})."
    )

    # 2. Load Decision VLM and Answer VLM (reuses weights when both use the same model)
    decision_bundle = load_vlm(decision_model)
    if not needs_vlm:
        vlm_bundle = None
    elif decision_model == vlm_model:
        vlm_bundle = decision_bundle
    else:
        vlm_bundle = load_vlm(vlm_model)

    kfs_methods = build_kfs_methods()

    stats = defaultdict(
        lambda: {
            "acc_by_k": defaultdict(list),
            "acc_by_type_k": defaultdict(lambda: defaultdict(list)),
            "selected_frames": [],
            "compression_ratio": [],
            "avg_sharpness": [],
            "max_gap_sec": [],
            "latency_ms": [],
        }
    )
    json_logs = []

    # 3. Stream through scenes and benchmark every KFS method
    for vid_idx, (scene_name, video_source) in enumerate(
        iter_videos(target_scenes=selected_scenes),
        start=1,
    ):
        scene_questions = questions_by_scene[scene_name]
        question_texts = [q["question"] for q in scene_questions]
        print(
            f"\n[Video {vid_idx}/{len(selected_scenes)}] "
            f"Scene '{scene_name}' ({len(scene_questions)} questions)"
        )

        for method in kfs_methods:
            t_m = time.perf_counter()

            # Stage 1: Question-agnostic KFS
            sampled_video, kfs_metrics = perform_kfs(
                video_source=video_source,
                kfs_method=method,
                max_frames=max_kfs_frames,
            )

            stats[method.name]["selected_frames"].append(kfs_metrics["selected_frames"])
            stats[method.name]["compression_ratio"].append(
                kfs_metrics["compression_ratio"]
            )
            stats[method.name]["avg_sharpness"].append(kfs_metrics["avg_sharpness"])
            stats[method.name]["max_gap_sec"].append(kfs_metrics["max_gap_sec"])
            stats[method.name]["latency_ms"].append(kfs_metrics["latency_ms_per_frame"])

            # Stage 2A: Score each keyframe with P("Yes" | frame, question)
            ranked_indices_per_q, score_matrix = rank_frames_with_yes_no(
                decision_bundle=decision_bundle,
                sampled_video=sampled_video,
                questions=question_texts,
                max_top_k=max_top_k,
                batch_size=yes_no_batch_size,
            )

            # Save Yes/No scores + Stage 1 frame metadata for learnable KFS training
            if save_scores_dir and len(sampled_video) > 0:
                out_dir = Path(save_scores_dir) / dataset_name / _slugify(method.name)
                out_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    out_dir / f"{_slugify(scene_name)}.npz",
                    scores=score_matrix,
                    question_ids=np.array([str(q["id"]) for q in scene_questions]),
                    frame_indices=np.array(
                        [f["frame_idx"] for f in sampled_video], dtype=np.int32
                    ),
                    timestamps=np.array(
                        [f["timestamp"] for f in sampled_video], dtype=np.float32
                    ),
                    sharpness=np.array(
                        [f["sharpness"] for f in sampled_video], dtype=np.float32
                    ),
                    trigger_scores=np.array(
                        [f["trigger_score"] for f in sampled_video], dtype=np.float32
                    ),
                    motion_labels=np.array([f["motion_label"] for f in sampled_video]),
                )

            # Stage 2B: Evaluate Top-K budgets with subset caching
            vlm_cache = {}
            for k in top_k_list:
                for q_i, (q, ranked_indices) in enumerate(
                    zip(scene_questions, ranked_indices_per_q)
                ):
                    chosen_indices = tuple(sorted(ranked_indices[:k]))
                    cache_key = (q["id"], chosen_indices)
                    top_frames = [sampled_video[i] for i in chosen_indices]

                    if q["task_type"] == "temporal_grounding":
                        vlm_answer = ""
                    elif cache_key in vlm_cache:
                        vlm_answer = vlm_cache[cache_key]
                    else:
                        vlm_answer = ask_vlm(
                            vlm_bundle=vlm_bundle,
                            keyframes=top_frames,
                            question=q["question"],
                            options=q["options"],
                            task_type=q["task_type"],
                        )
                        vlm_cache[cache_key] = vlm_answer

                    acc = evaluate_record(
                        record=q,
                        prediction=vlm_answer,
                        selected_frames=top_frames,
                        judge_bundle=(
                            vlm_bundle if q["task_type"] == "open_qa" else None
                        ),
                    )
                    stats[method.name]["acc_by_k"][k].append(acc)
                    stats[method.name]["acc_by_type_k"][q["question_type"]][k].append(
                        acc
                    )

                    if save_json_path and k == max_top_k:
                        json_logs.append(
                            {
                                "method": method.name,
                                "scene_name": scene_name,
                                "question_id": q["id"],
                                "question_type": q["question_type"],
                                "question": q["question"],
                                "ground_truth": q["ground_truth"],
                                "prediction": vlm_answer,
                                "acc": round(acc, 4),
                                "selected_frames": [
                                    {
                                        "frame_idx": sampled_video[i]["frame_idx"],
                                        "timestamp": sampled_video[i]["timestamp"],
                                        "sharpness": sampled_video[i]["sharpness"],
                                        "trigger_score": sampled_video[i][
                                            "trigger_score"
                                        ],
                                        "motion_label": sampled_video[i][
                                            "motion_label"
                                        ],
                                        "p_yes": round(float(score_matrix[q_i, i]), 4),
                                    }
                                    for i in chosen_indices
                                ],
                            }
                        )

            # Explainability trace for the first question on this scene
            if ranked_indices_per_q and ranked_indices_per_q[0]:
                best_idx = ranked_indices_per_q[0][0]
                best_f = sampled_video[best_idx]
                best_p = float(score_matrix[0, best_idx])
                print(
                    f"  - {method.name:<32}: {len(sampled_video):>3} KFs "
                    f"({time.perf_counter() - t_m:.1f}s) | "
                    f"Q0 top frame t={best_f['timestamp']}s "
                    f"(P_yes={best_p:.3f}, sharp={best_f['sharpness']}, {best_f['motion_label']})"
                )

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # 4. Print main summary table
    k_headers = " | ".join(f"{f'Top-{k} Acc':>10}" for k in top_k_list)
    header = (
        f"{'KFS Method':<32} | {'Avg KFs':>7} | {'Keep %':>6} | "
        f"{'Sharpness':>9} | {'ms/frame':>8} | {k_headers}"
    )
    table_width = len(header)

    print("\n" + "=" * table_width)
    print(
        f"{dataset_name.upper()} TWO-STAGE SUMMARY — {len(selected_scenes)} VIDEOS "
        f"(DECISION={decision_model} Top-{top_k_list} -> {vlm_model if needs_vlm else 'Hit@K'})"
    )
    print("=" * table_width)
    print(header)
    print("-" * table_width)

    for method in kfs_methods:
        s = stats[method.name]
        avg_kfs = float(np.mean(s["selected_frames"])) if s["selected_frames"] else 0.0
        keep_pct = (
            float(np.mean(s["compression_ratio"])) * 100.0
            if s["compression_ratio"]
            else 0.0
        )
        sharp = float(np.mean(s["avg_sharpness"])) if s["avg_sharpness"] else 0.0
        lat_ms = float(np.mean(s["latency_ms"])) if s["latency_ms"] else 0.0

        k_cells = []
        for k in top_k_list:
            k_scores = s["acc_by_k"][k]
            k_acc = float(np.mean(k_scores)) * 100.0 if k_scores else 0.0
            k_cells.append(f"{k_acc:>9.2f}%")
        k_row = " | ".join(k_cells)

        print(
            f"{method.name:<32} | {avg_kfs:>7.1f} | {keep_pct:>5.1f}% | "
            f"{sharp:>9.1f} | {lat_ms:>8.2f} | {k_row}"
        )

    # 5. Print per-question_type breakdown
    all_q_types = sorted(
        {qt for m in kfs_methods for qt in stats[m.name]["acc_by_type_k"].keys()}
    )
    if all_q_types:
        print("\n" + "-" * table_width)
        print(f"PER-CATEGORY ACCURACY AT TOP-{max_top_k}")
        print("-" * table_width)
        qt_header = f"{'KFS Method':<32} | " + " | ".join(
            f"{qt[:14]:>14}" for qt in all_q_types
        )
        print(qt_header)
        print("-" * len(qt_header))
        for method in kfs_methods:
            cells = []
            for qt in all_q_types:
                vals = stats[method.name]["acc_by_type_k"][qt][max_top_k]
                acc_val = float(np.mean(vals)) * 100.0 if vals else 0.0
                cells.append(f"{acc_val:>13.2f}%")
            print(f"{method.name:<32} | " + " | ".join(cells))

    # 6. Print Stage 1 metric vs. VQA accuracy Pearson correlation
    metric_series = {
        "Avg KFs": [
            float(np.mean(stats[m.name]["selected_frames"])) for m in kfs_methods
        ],
        "Keep %": [
            float(np.mean(stats[m.name]["compression_ratio"])) * 100.0
            for m in kfs_methods
        ],
        "Sharpness": [
            float(np.mean(stats[m.name]["avg_sharpness"])) for m in kfs_methods
        ],
        "Max Gap (s)": [
            float(np.mean(stats[m.name]["max_gap_sec"])) for m in kfs_methods
        ],
    }
    acc_series = {
        k: [float(np.mean(stats[m.name]["acc_by_k"][k])) * 100.0 for m in kfs_methods]
        for k in top_k_list
    }

    print("\n" + "-" * table_width)
    print("STAGE 1 METRIC vs. VQA ACCURACY CORRELATION (PEARSON r)")
    print("-" * table_width)
    for m_name, m_vals in metric_series.items():
        corr_cells = []
        for k in top_k_list:
            a_vals = acc_series[k]
            if len(m_vals) < 2 or np.std(m_vals) < 1e-9 or np.std(a_vals) < 1e-9:
                r = 0.0
            else:
                r = float(np.corrcoef(m_vals, a_vals)[0, 1])
            corr_cells.append(f"Top-{k}: {r:+.3f}")
        print(f"{m_name:<16} | " + " | ".join(corr_cells))

    if save_json_path:
        out_path = Path(save_json_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(json_logs, f, indent=2)
        print(f"\n[Log] Saved detailed explainability trace to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Two-Stage KFS + Jev Yes/No Benchmark")
    parser.add_argument(
        "--dataset",
        type=str,
        default="vsi",
        choices=["vsi", "openeqa", "ego4d_nlq"],
        help="Benchmark dataset to run.",
    )
    parser.add_argument(
        "--config", type=str, default="debiased", help="VSI-Bench split config."
    )
    parser.add_argument(
        "--max-videos", type=int, default=None, help="Limit number of scenes."
    )
    parser.add_argument(
        "--top-k", type=int, nargs="+", default=[8, 16, 32], help="Top-K budgets."
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Yes/No decision batch size."
    )
    parser.add_argument(
        "--decision-model", type=str, default="Qwen/Qwen3-VL-4B-Instruct"
    )
    parser.add_argument("--vlm-model", type=str, default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument(
        "--openeqa-json", type=str, default=None, help="Path to open-eqa-v0.json."
    )
    parser.add_argument(
        "--openeqa-frames", type=str, default=None, help="Path to OpenEQA frames dir."
    )
    parser.add_argument(
        "--ego4d-json", type=str, default=None, help="Path to nlq_val_v2.json."
    )
    parser.add_argument(
        "--ego4d-clips", type=str, default=None, help="Path to Ego4D clips dir."
    )
    parser.add_argument("--save-scores-dir", type=str, default="results/jev_scores")
    parser.add_argument(
        "--save-json", type=str, default=None, help="Optional JSON log output path."
    )
    args = parser.parse_args()

    if args.dataset == "vsi":
        ds_kwargs = {
            "config": args.config,
            "cache_dir": os.environ.get("VSI_CACHE_DIR", "./vsi_videos"),
            "cleanup": False,
        }
    elif args.dataset == "openeqa":
        ds_kwargs = {
            "annotations_path": args.openeqa_json,
            "frames_dir": args.openeqa_frames,
        }
    else:  # ego4d_nlq
        ds_kwargs = {
            "annotations_path": args.ego4d_json,
            "clips_dir": args.ego4d_clips,
        }

    main(
        dataset_name=args.dataset,
        dataset_kwargs=ds_kwargs,
        decision_model=args.decision_model,
        vlm_model=args.vlm_model,
        max_videos=args.max_videos,
        top_k_values=tuple(args.top_k),
        yes_no_batch_size=args.batch_size,
        save_scores_dir=args.save_scores_dir,
        save_json_path=args.save_json,
    )
