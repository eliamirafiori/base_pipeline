import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import torch
from transformers import (
    AutoModelForImageTextToText,
    AutoModelForMultimodalLM,
    AutoProcessor,
    CLIPModel,
    CLIPProcessor,
)

from legacy.base import UniformSamplingMethod
from legacy.cascade import EgoMotionAndCascadeKFS
from legacy.datasets_kfs import evaluate_record, iter_video_frames, load_benchmark
from legacy.methods import (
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
# 2. STAGE 2: CLIP RETRIEVERS (TOP-K, MMR DIVERSITY, CLIP-NMS)
# =====================================================================
def _unwrap_clip_features(output):
    return output.pooler_output if hasattr(output, "pooler_output") else output


def load_clip_filter(model_id="openai/clip-vit-base-patch32"):
    """Loads CLIP ViT-B/32 (~350 MB VRAM in FP16) for fast Stage 2 retrieval."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    processor = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id, dtype=dtype).to(device)
    model.eval()

    return {
        "model": model,
        "processor": processor,
        "device": device,
        "dtype": dtype,
    }


@torch.no_grad()
def encode_keyframes_clip(clip_bundle, sampled_video, batch_size=32):
    """Encodes all Stage 1 keyframes into L2-normalized CLIP vectors once per video."""
    if not sampled_video:
        return torch.empty(
            (0, 512), device=clip_bundle["device"], dtype=clip_bundle["dtype"]
        )

    processor = clip_bundle["processor"]
    model = clip_bundle["model"]
    device = clip_bundle["device"]
    dtype = clip_bundle["dtype"]

    all_embeds = []
    for start in range(0, len(sampled_video), batch_size):
        batch_images = [
            item["frame"] for item in sampled_video[start : start + batch_size]
        ]
        inputs = processor(images=batch_images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device, dtype=dtype)

        img_embeds = _unwrap_clip_features(
            model.get_image_features(pixel_values=pixel_values)
        )
        img_embeds = img_embeds / img_embeds.norm(dim=-1, keepdim=True)
        all_embeds.append(img_embeds)

    return torch.cat(all_embeds, dim=0)


@torch.no_grad()
def compute_clip_diversity(image_embeds):
    """1.0 - mean off-diagonal cosine similarity (higher = more diverse viewpoints)."""
    n = image_embeds.shape[0]
    if n <= 1:
        return 0.0
    sim = (image_embeds @ image_embeds.T).float().cpu().numpy()
    off_diag = sim[~np.eye(n, dtype=bool)]
    return float(1.0 - np.mean(off_diag))


@torch.no_grad()
def rank_frames_clip(
    clip_bundle,
    image_embeds,
    sampled_video,
    questions,
    max_top_k,
    mode="topk",
    diversity_weight=0.25,
    nms_sim_thresh=0.90,
    nms_min_gap=0.0,
):
    """
    Ranks keyframes per question using:
      - mode="topk": pure CLIP cosine similarity
      - mode="mmr":  Maximal Marginal Relevance (rel - diversity_weight * max_sim)
      - mode="nms":  CLIP Non-Maximum Suppression on visual similarity / time gap

    Always ranks frames (even when num_frames <= max_top_k) and returns
    `(ranked_indices_per_q, score_matrix)`.
    """
    num_frames = image_embeds.shape[0]
    if num_frames == 0 or not questions:
        return [[] for _ in questions], np.zeros(
            (len(questions), num_frames), dtype=np.float32
        )

    processor = clip_bundle["processor"]
    model = clip_bundle["model"]
    device = clip_bundle["device"]

    text_inputs = processor(
        text=questions, return_tensors="pt", padding=True, truncation=True
    ).to(device)
    text_embeds = _unwrap_clip_features(model.get_text_features(**text_inputs))
    text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)

    scores = text_embeds @ image_embeds.T
    rel_np = scores.float().cpu().numpy()
    k = min(max_top_k, num_frames)

    if mode == "topk" or (mode == "mmr" and diversity_weight <= 0.0):
        ranked = torch.topk(scores, k=k, dim=-1).indices.cpu().tolist()
        return ranked, rel_np

    sim_np = (image_embeds @ image_embeds.T).float().cpu().numpy()

    if mode == "mmr":
        ranked = []
        for q_i in range(len(questions)):
            rel = rel_np[q_i]
            selected = []
            max_sim = np.zeros(num_frames, dtype=np.float32)
            for _ in range(k):
                mmr = rel - diversity_weight * max_sim
                if selected:
                    mmr[selected] = -1e9
                best = int(np.argmax(mmr))
                selected.append(best)
                max_sim = np.maximum(max_sim, sim_np[best])
            ranked.append(selected)
        return ranked, rel_np

    if mode == "nms":
        ts_np = np.asarray(
            [item["timestamp"] for item in sampled_video], dtype=np.float32
        )
        ranked = []
        for q_i in range(len(questions)):
            order = np.argsort(-rel_np[q_i]).tolist()
            kept = []
            suppressed = set()
            for cand in order:
                if cand in suppressed:
                    continue
                kept.append(int(cand))
                if len(kept) == k:
                    break
                for other in order:
                    if other == cand or other in kept or other in suppressed:
                        continue
                    too_similar = float(sim_np[cand, other]) >= nms_sim_thresh
                    too_close = nms_min_gap > 0.0 and (
                        abs(float(ts_np[cand] - ts_np[other])) < nms_min_gap
                    )
                    if too_similar or too_close:
                        suppressed.add(other)
            if len(kept) < k:
                for cand in order:
                    if int(cand) not in kept:
                        kept.append(int(cand))
                    if len(kept) == k:
                        break
            ranked.append(kept)
        return ranked, rel_np

    raise ValueError(f"Unknown retrieval mode '{mode}'. Choose: topk, mmr, nms")


# =====================================================================
# 3. ANSWER VLM LOADER & MULTI-FRAME VQA INFERENCE
# =====================================================================
def load_vlm(model_id="Qwen/Qwen3-VL-4B-Instruct"):
    """Loads the multi-image VLM used to answer questions from Top-K keyframes."""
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


@torch.no_grad()
def ask_vlm(vlm_bundle, keyframes, question, options=None, task_type="mc"):
    """Queries the VLM on chronologically ordered keyframes."""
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
# 4. MAIN TWO-STAGE EVALUATION PIPELINE (CLIP RETRIEVAL + VLM)
# =====================================================================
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
    vlm_model="Qwen/Qwen3-VL-4B-Instruct",
    clip_model="openai/clip-vit-base-patch32",
    retrieval_mode="topk",
    diversity_weight=0.25,
    nms_sim_thresh=0.90,
    nms_min_gap=0.0,
    max_videos=None,
    max_kfs_frames=None,
    top_k_values=(8, 16, 32),
    clip_batch_size=32,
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
        f"{len(selected_scenes)} videos (retrieval={retrieval_mode})."
    )

    # 2. Load CLIP retriever (and VLM only if dataset requires text VQA / LLM-Match)
    clip_bundle = load_clip_filter(clip_model)
    vlm_bundle = load_vlm(vlm_model) if needs_vlm else None

    kfs_methods = build_kfs_methods()

    stats = defaultdict(
        lambda: {
            "acc_by_k": defaultdict(list),
            "acc_by_type_k": defaultdict(lambda: defaultdict(list)),
            "selected_frames": [],
            "compression_ratio": [],
            "avg_sharpness": [],
            "max_gap_sec": [],
            "diversity": [],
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

            # Stage 2A: Encode Stage 1 frames once & rank per question
            image_embeds = encode_keyframes_clip(
                clip_bundle=clip_bundle,
                sampled_video=sampled_video,
                batch_size=clip_batch_size,
            )
            stats[method.name]["diversity"].append(compute_clip_diversity(image_embeds))

            ranked_indices_per_q, score_matrix = rank_frames_clip(
                clip_bundle=clip_bundle,
                image_embeds=image_embeds,
                sampled_video=sampled_video,
                questions=question_texts,
                max_top_k=max_top_k,
                mode=retrieval_mode,
                diversity_weight=diversity_weight,
                nms_sim_thresh=nms_sim_thresh,
                nms_min_gap=nms_min_gap,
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
                                        "clip_score": round(
                                            float(score_matrix[q_i, i]), 4
                                        ),
                                    }
                                    for i in chosen_indices
                                ],
                            }
                        )

            print(
                f"  - {method.name:<32}: {len(sampled_video):>3} KFs "
                f"({time.perf_counter() - t_m:.1f}s)"
            )

            del image_embeds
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
        f"(CLIP[{retrieval_mode}] Top-{top_k_list} -> {vlm_model if needs_vlm else 'Hit@K'})"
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

    # 5. Print per-question_type breakdown for Uniform vs Cascade (and all methods)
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
        "Diversity": [float(np.mean(stats[m.name]["diversity"])) for m in kfs_methods],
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
    parser = argparse.ArgumentParser(description="Two-Stage KFS + CLIP Top-K Benchmark")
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
        "--retrieval",
        type=str,
        default="topk",
        choices=["topk", "mmr", "nms"],
        help="Stage 2 CLIP selection strategy.",
    )
    parser.add_argument(
        "--diversity-weight", type=float, default=0.25, help="MMR lambda weight."
    )
    parser.add_argument(
        "--nms-sim-thresh", type=float, default=0.90, help="CLIP-NMS cosine threshold."
    )
    parser.add_argument(
        "--nms-min-gap", type=float, default=0.0, help="CLIP-NMS min gap in seconds."
    )
    parser.add_argument("--vlm-model", type=str, default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument(
        "--clip-model", type=str, default="openai/clip-vit-base-patch32"
    )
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
        vlm_model=args.vlm_model,
        clip_model=args.clip_model,
        retrieval_mode=args.retrieval,
        diversity_weight=args.diversity_weight,
        nms_sim_thresh=args.nms_sim_thresh,
        nms_min_gap=args.nms_min_gap,
        max_videos=args.max_videos,
        top_k_values=tuple(args.top_k),
        save_json_path=args.save_json,
    )
