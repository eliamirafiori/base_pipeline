"""
Two-Stage Video-QA Keyframe Selection (KFS) Benchmark for VSI-Bench.

Stage 1 (Question-Agnostic):
    Swappable KFS algorithms (`UniformSamplingMethod`, `EgoMotionAndCascadeKFS`,
    `QuaternionFourierFusionMethod`, etc.) compress the raw video into a
    chronological pool of candidate keyframes and report intrinsic metrics
    (frame count, keep ratio, Laplacian sharpness, ms/frame).

Stage 2 (Query-Aware Retrieval -> Swappable VQA/VLM):
    1. Encodes Stage 1 keyframes once per video with CLIP (`transformers >= 5.0` safe).
    2. Selects `Top-K` frames per question using a swappable Stage 2 selector:
       - `clip_topk`: Pure CLIP cosine similarity Top-K.
       - `clip_nms`:  CLIP Top-K + Temporal NMS (CVPR 2025 M-LLM Frame Selection).
       - `aks`:       Adaptive Keyframe Sampling (CVPR 2025 recursive judge-and-split).
    3. Queries a swappable VQA/VLM backend (`VLM_REGISTRY` preset or any Hugging Face
       model ID) and reports per-Top-K VSI-Bench accuracy (MC + Numerical MRA).
"""

import argparse
from collections import defaultdict
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any, Dict, Generator, List, Optional, Sequence, Set, Tuple
import zipfile

import cv2
from datasets import load_dataset
from huggingface_hub import hf_hub_download
import numpy as np
from PIL import Image
import torch
from transformers import (
    AutoModelForCausalLM,  # Kept for commented Qwen2.5-VL reference
    AutoModelForImageTextToText,
    AutoProcessor,
    Blip2ForConditionalGeneration,
    Blip2Processor,
    CLIPModel,
    CLIPProcessor,
)

# Import your swappable KFS classes (no __init__.py required)
from base import UniformSamplingMethod
from cascade import EgoMotionAndCascadeKFS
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
# 0. SWAPPABLE VQA / VLM MODEL REGISTRY (CHANGE MODEL IN ONE PLACE)
# =====================================================================
# Pass any key below (e.g., "qwen2.5-vl-7b", "smolvlm2-2.2b") OR any full
# Hugging Face repo ID / local path directly to `load_vlm(...)` or `--vlm-model`.
DEFAULT_VLM_MODEL = "qwen2.5-vl-7b"

VLM_REGISTRY: Dict[str, Dict[str, Any]] = {
    "qwen2.5-vl-7b": {
        "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "backend": "chat_vlm",
        "dtype": "bfloat16",
        "attn_implementation": "sdpa",
        "min_pixels": 256 * 28 * 28,
        "max_pixels": 512 * 28 * 28,
    },
    "qwen2.5-vl-3b": {
        "model_id": "Qwen/Qwen2.5-VL-3B-Instruct",
        "backend": "chat_vlm",
        "dtype": "bfloat16",
        "attn_implementation": "sdpa",
        "min_pixels": 256 * 28 * 28,
        "max_pixels": 512 * 28 * 28,
    },
    "qwen2-vl-7b": {
        "model_id": "Qwen/Qwen2-VL-7B-Instruct",
        "backend": "chat_vlm",
        "dtype": "bfloat16",
        "attn_implementation": "sdpa",
        "min_pixels": 256 * 28 * 28,
        "max_pixels": 512 * 28 * 28,
    },
    "smolvlm2-2.2b": {
        "model_id": "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
        "backend": "chat_vlm",
        "dtype": "bfloat16",
        "attn_implementation": "sdpa",
        "processor_kwargs": {"do_image_splitting": False},
    },
    "smolvlm2-500m": {
        "model_id": "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        "backend": "chat_vlm",
        "dtype": "bfloat16",
        "attn_implementation": "sdpa",
        "processor_kwargs": {"do_image_splitting": False},
    },
    "llava-onevision-7b": {
        "model_id": "llava-hf/llava-onevision-qwen2-7b-ov-hf",
        "backend": "chat_vlm",
        "dtype": "bfloat16",
        "attn_implementation": "sdpa",
    },
    "blip2-opt-2.7b": {
        "model_id": "Salesforce/blip2-opt-2.7b",
        "backend": "blip2_qformer",
        "dtype": "float16",
    },
}


# =====================================================================
# 1. LOAD VSI-BENCH DATASET
# =====================================================================
def load_vsi_bench(
    config: str = "debiased", split: str = "test"
) -> List[Dict[str, Any]]:
    """
    Loads VSI-Bench annotations using Hugging Face `load_dataset`.

    Args:
        config: 'full', 'debiased' (or 'unbiased'), or 'pruned'.
        split:  Dataset split (VSI-Bench uses 'test').
    """
    repo_id = "nyu-visionx/VSI-Bench"
    config_files = {
        "debiased": "test_debiased.parquet",
        "unbiased": "test_debiased.parquet",
        "pruned": "test_pruned.parquet",
        "full": "test.jsonl",
    }

    if config not in config_files:
        raise ValueError(
            f"Unknown config '{config}'. Choose from: {list(config_files.keys())}"
        )

    filename = config_files[config]
    local_file = hf_hub_download(
        repo_id=repo_id, repo_type="dataset", filename=filename
    )

    builder = "parquet" if filename.endswith(".parquet") else "json"
    dataset = load_dataset(builder, data_files={split: local_file}, split=split)

    records: List[Dict[str, Any]] = []
    for row in dataset:
        options = row.get("options")
        records.append(
            {
                "id": int(row["id"]),
                "dataset": str(row["dataset"]),
                "scene_name": str(row["scene_name"]),
                "question_type": str(row.get("question_type", "unknown")),
                "question": str(row["question"]),
                "options": list(options) if options else None,
                "ground_truth": str(row["ground_truth"]).strip(),
            }
        )

    return records


# =====================================================================
# 2. STAGE 1: QUESTION-AGNOSTIC KEYFRAME SELECTION + INTRINSIC METRICS
# =====================================================================
def perform_kfs(
    video_path: str,
    kfs_method: Any,
    max_frames: Optional[int] = None,
    frame_size: Tuple[int, int] = (384, 288),
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """
    Runs any swappable `kfs_method` on `video_path` without seeing the question.

    Returns:
        sampled_video: Chronologically ordered list of dicts:
                       [{"frame": PIL.Image, "timestamp": float}, ...]
        metrics:       Intrinsic KFS quality stats (total_frames, selected_frames,
                       compression_ratio, avg_sharpness, latency_ms_per_frame).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    sampled_video: List[Dict[str, Any]] = []
    sharpness_scores: List[float] = []
    frame_idx = 0

    t_start = time.perf_counter()

    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        if frame_idx == 0:
            kfs_method.set_reference(frame_bgr)
            is_keyframe = True
        else:
            _, is_keyframe, current_features = kfs_method.evaluate_frame(frame_bgr)
            if is_keyframe:
                kfs_method.set_reference(frame_bgr, current_features)

        if is_keyframe:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            sharpness_scores.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))

            resized_bgr = cv2.resize(
                frame_bgr, frame_size, interpolation=cv2.INTER_AREA
            )
            frame_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
            sampled_video.append(
                {
                    "frame": Image.fromarray(frame_rgb),
                    "timestamp": round(frame_idx / fps, 2),
                }
            )

        frame_idx += 1

    elapsed_sec = time.perf_counter() - t_start
    cap.release()

    if max_frames is not None and len(sampled_video) > max_frames:
        even_indices = np.linspace(0, len(sampled_video) - 1, max_frames, dtype=int)
        sampled_video = [sampled_video[i] for i in even_indices]
        sharpness_scores = [sharpness_scores[i] for i in even_indices]

    total_frames = max(1, frame_idx)
    selected_count = len(sampled_video)
    metrics = {
        "total_frames": float(total_frames),
        "selected_frames": float(selected_count),
        "compression_ratio": selected_count / total_frames,
        "avg_sharpness": float(np.mean(sharpness_scores)) if sharpness_scores else 0.0,
        "latency_ms_per_frame": (elapsed_sec * 1000.0) / total_frames,
    }

    return sampled_video, metrics


# =====================================================================
# 3. STAGE 2A: CLIP EMBEDDING + QUERY-AWARE SELECTORS (Top-K / NMS / AKS)
# =====================================================================
def _unwrap_clip_features(output: Any) -> torch.Tensor:
    """
    Handles `transformers >= 5.0` where `get_image_features` / `get_text_features`
    return `BaseModelOutputWithPooling` instead of a raw `torch.Tensor`.
    """
    return output.pooler_output if hasattr(output, "pooler_output") else output


def load_clip_filter(model_id: str = "openai/clip-vit-base-patch32") -> Dict[str, Any]:
    """
    Loads OpenAI CLIP ViT-B/32 (~350 MB VRAM in FP16) to score query-frame
    relevance for Stage 2 retrieval.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    processor = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id, torch_dtype=dtype).to(device)
    model.eval()

    return {
        "model": model,
        "processor": processor,
        "device": device,
        "dtype": dtype,
    }


@torch.no_grad()
def encode_keyframes_clip(
    clip_bundle: Dict[str, Any],
    sampled_video: List[Dict[str, Any]],
    batch_size: int = 32,
) -> torch.Tensor:
    """
    Encodes all Stage 1 keyframes into L2-normalized CLIP embeddings in small
    mini-batches (`batch_size=32`). Computed ONCE per video/method.
    """
    if not sampled_video:
        return torch.empty(
            (0, 512), device=clip_bundle["device"], dtype=clip_bundle["dtype"]
        )

    processor = clip_bundle["processor"]
    model = clip_bundle["model"]
    device = clip_bundle["device"]
    dtype = clip_bundle["dtype"]

    all_embeds: List[torch.Tensor] = []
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
def compute_query_frame_scores(
    clip_bundle: Dict[str, Any],
    image_embeds: torch.Tensor,
    questions: List[str],
) -> np.ndarray:
    """
    Computes an `(num_questions, num_frames)` cosine similarity matrix in one
    batched forward pass.
    """
    num_frames = image_embeds.shape[0]
    if num_frames == 0 or not questions:
        return np.zeros((len(questions), num_frames), dtype=np.float32)

    processor = clip_bundle["processor"]
    model = clip_bundle["model"]
    device = clip_bundle["device"]

    text_inputs = processor(
        text=questions, return_tensors="pt", padding=True, truncation=True
    ).to(device)
    text_embeds = _unwrap_clip_features(model.get_text_features(**text_inputs))
    text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)

    scores = (text_embeds @ image_embeds.T).float().cpu().numpy()
    return scores


def _select_clip_topk(scores: np.ndarray, top_k: int) -> List[int]:
    """Standard query-relevant Top-K selection sorted chronologically."""
    n = len(scores)
    if n <= top_k:
        return list(range(n))
    top_idx = np.argpartition(scores, -top_k)[-top_k:]
    return sorted(int(i) for i in top_idx)


def _select_clip_temporal_nms(scores: np.ndarray, top_k: int) -> List[int]:
    """
    Temporal NMS selection (from CVPR 2025 'M-LLM Based Video Frame Selection'):
    greedily picks the highest-scoring frame and suppresses temporal neighbors
    within radius `r = max(1, n // (4 * top_k))` to avoid near-duplicate frames,
    backfilling remaining slots by raw score if suppression leaves < `top_k`.
    """
    n = len(scores)
    if n <= top_k:
        return list(range(n))

    radius = max(1, n // (4 * top_k))
    order = np.argsort(-scores)
    suppressed = np.zeros(n, dtype=bool)
    selected: List[int] = []

    for idx in order:
        idx_int = int(idx)
        if suppressed[idx_int]:
            continue
        selected.append(idx_int)
        if len(selected) == top_k:
            break
        lo = max(0, idx_int - radius)
        hi = min(n, idx_int + radius + 1)
        suppressed[lo:hi] = True

    if len(selected) < top_k:
        chosen_set = set(selected)
        for idx in order:
            idx_int = int(idx)
            if idx_int not in chosen_set:
                selected.append(idx_int)
                chosen_set.add(idx_int)
                if len(selected) == top_k:
                    break

    return sorted(selected)


def _select_aks(
    scores: np.ndarray,
    top_k: int,
    max_level: int = 4,
    s_thr_std_factor: float = 0.5,
) -> List[int]:
    """
    Adaptive Keyframe Sampling (AKS, CVPR 2025):
    Recursively partitions the frame timeline `[start, end)` to balance query
    relevance and temporal coverage. Intervals with high score variance
    (`max - mean > s_thr`) split further to concentrate frames on informative
    segments; flat intervals sample uniformly via bin-max.
    """
    n = len(scores)
    if n <= top_k:
        return list(range(n))

    # Adaptive relevance-spread threshold scaled to this video's score dispersion
    s_thr = float(np.std(scores)) * s_thr_std_factor
    selected: List[int] = []

    def _bin_max_sample(lo: int, hi: int, budget: int) -> List[int]:
        length = hi - lo
        if budget <= 0 or length <= 0:
            return []
        if length <= budget:
            return list(range(lo, hi))
        edges = np.linspace(lo, hi, budget + 1, dtype=int)
        picks: List[int] = []
        for b in range(budget):
            b_lo, b_hi = int(edges[b]), int(edges[b + 1])
            if b_hi <= b_lo:
                b_hi = min(hi, b_lo + 1)
            local_best = b_lo + int(np.argmax(scores[b_lo:b_hi]))
            picks.append(local_best)
        return picks

    def _recurse(lo: int, hi: int, budget: int, level: int) -> None:
        length = hi - lo
        if budget <= 0 or length <= 0:
            return
        if length <= budget:
            selected.extend(range(lo, hi))
            return
        if budget == 1:
            selected.append(lo + int(np.argmax(scores[lo:hi])))
            return

        seg = scores[lo:hi]
        spread = float(np.max(seg) - np.mean(seg))

        if level >= max_level or spread <= s_thr or length < 4:
            selected.extend(_bin_max_sample(lo, hi, budget))
            return

        mid = (lo + hi) // 2
        left_scores = scores[lo:mid]
        right_scores = scores[mid:hi]

        # Allocate budget proportionally to positive peak salience in each half
        baseline = float(np.min(seg))
        w_left = max(1e-6, float(np.max(left_scores) - baseline))
        w_right = max(1e-6, float(np.max(right_scores) - baseline))

        left_budget = int(round(budget * (w_left / (w_left + w_right))))
        left_budget = max(1, min(budget - 1, left_budget))
        right_budget = budget - left_budget

        _recurse(lo, mid, left_budget, level + 1)
        _recurse(mid, hi, right_budget, level + 1)

    _recurse(0, n, top_k, level=0)
    unique_sorted = sorted(set(selected))

    # Safety backfill in case overlapping boundaries yielded fewer than `top_k`
    if len(unique_sorted) < top_k:
        chosen = set(unique_sorted)
        for idx in np.argsort(-scores):
            idx_int = int(idx)
            if idx_int not in chosen:
                unique_sorted.append(idx_int)
                chosen.add(idx_int)
                if len(unique_sorted) == top_k:
                    break
        unique_sorted.sort()

    return unique_sorted[:top_k]


def select_stage2_frames(
    sampled_video: List[Dict[str, Any]],
    frame_scores: np.ndarray,
    top_k: int,
    selector: str = "aks",
) -> List[Dict[str, Any]]:
    """
    Dispatches Stage 2 keyframe selection (`clip_topk`, `clip_nms`, or `aks`)
    and returns the selected keyframes in strict chronological order.
    """
    if len(sampled_video) <= top_k:
        return sampled_video

    if selector == "clip_topk":
        indices = _select_clip_topk(frame_scores, top_k)
    elif selector == "clip_nms":
        indices = _select_clip_temporal_nms(frame_scores, top_k)
    elif selector == "aks":
        indices = _select_aks(frame_scores, top_k)
    else:
        raise ValueError(
            f"Unknown stage2_selector '{selector}'. "
            "Choose from: ['clip_topk', 'clip_nms', 'aks']"
        )

    return [sampled_video[i] for i in indices]


# =====================================================================
# 4. STAGE 2B: SWAPPABLE VQA / VLM BACKEND (`load_vlm` & `ask_vlm`)
# =====================================================================
def _resolve_dtype(dtype_name: str, device: str) -> torch.dtype:
    if device != "cuda":
        return torch.float32
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return mapping.get(dtype_name.lower(), torch.bfloat16)


def load_vlm(
    model_name_or_id: str = DEFAULT_VLM_MODEL,
    dtype_override: Optional[str] = None,
    attn_implementation: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Loads any VQA/VLM model by registry key (see `VLM_REGISTRY`) OR any raw
    Hugging Face model ID / local path.

    Examples:
        vlm = load_vlm("qwen2.5-vl-7b")
        vlm = load_vlm("smolvlm2-2.2b")
        vlm = load_vlm("llava-onevision-7b")
        vlm = load_vlm("blip2-opt-2.7b")
        vlm = load_vlm("Qwen/Qwen2.5-VL-7B-Instruct")
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if model_name_or_id in VLM_REGISTRY:
        cfg = dict(VLM_REGISTRY[model_name_or_id])
    else:
        # Automatic fallback for any custom Hugging Face repo ID or local path
        lower_id = model_name_or_id.lower()
        backend = "blip2_qformer" if "blip2" in lower_id else "chat_vlm"
        cfg = {
            "model_id": model_name_or_id,
            "backend": backend,
            "dtype": "bfloat16",
            "attn_implementation": "sdpa",
        }

    model_id = cfg["model_id"]
    backend = cfg["backend"]
    dtype = _resolve_dtype(dtype_override or cfg.get("dtype", "bfloat16"), device)
    attn_impl = attn_implementation or cfg.get("attn_implementation", "sdpa")

    print(
        f"[VLM] Loading '{model_name_or_id}' -> {model_id} "
        f"(backend={backend}, device={device}, dtype={dtype}, attn={attn_impl})"
    )

    if backend == "blip2_qformer":
        processor = Blip2Processor.from_pretrained(model_id)
        model = Blip2ForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=dtype
        ).to(device)
    else:
        proc_kwargs: Dict[str, Any] = dict(cfg.get("processor_kwargs", {}))
        if "min_pixels" in cfg:
            proc_kwargs["min_pixels"] = cfg["min_pixels"]
        if "max_pixels" in cfg:
            proc_kwargs["max_pixels"] = cfg["max_pixels"]

        processor = AutoProcessor.from_pretrained(model_id, **proc_kwargs)

        # Kept for reference: Qwen2.5-VL can also be loaded via AutoModelForCausalLM
        # or AutoModelForImageTextToText in transformers >= 5.0:
        # model = AutoModelForCausalLM.from_pretrained(
        #     "Qwen/Qwen2.5-VL-7B-Instruct", device_map="auto", attn_implementation="sdpa"
        # )
        try:
            model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                torch_dtype=dtype,
                attn_implementation=attn_impl,
            ).to(device)
        except (ValueError, ImportError):
            # Fallback if a specific VLM architecture does not support SDPA
            model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                torch_dtype=dtype,
                attn_implementation="eager",
            ).to(device)

    model.eval()

    return {
        "name": model_name_or_id,
        "model_id": model_id,
        "backend": backend,
        "model": model,
        "processor": processor,
        "device": device,
        "dtype": dtype,
    }


def _build_vsi_prompt_text(
    keyframes: List[Dict[str, Any]],
    question: str,
    options: Optional[List[str]] = None,
) -> str:
    timestamps = ", ".join(f"{item['timestamp']}s" for item in keyframes)
    if options:
        choices_str = " ".join(options)
        return (
            f"These are chronological frames from an indoor walkthrough video "
            f"at timestamps [{timestamps}].\n"
            f"Question: {question}\n"
            f"Options: {choices_str}\n"
            "Answer with only the option letter (A, B, C, or D)."
        )
    return (
        f"These are chronological frames from an indoor walkthrough video "
        f"at timestamps [{timestamps}].\n"
        f"Question: {question}\n"
        "Answer with only a single number."
    )


@torch.no_grad()
def _ask_chat_vlm(
    vlm_bundle: Dict[str, Any],
    keyframes: List[Dict[str, Any]],
    question: str,
    options: Optional[List[str]] = None,
    max_new_tokens: int = 16,
) -> str:
    """
    Unified multi-image inference for chat-template VLMs (Qwen2.5-VL, Qwen2-VL,
    SmolVLM2, LLaVA-OneVision, InternVL, etc.).
    """
    processor = vlm_bundle["processor"]
    model = vlm_bundle["model"]
    device = vlm_bundle["device"]
    dtype = vlm_bundle["dtype"]

    frames = [item["frame"] for item in keyframes]
    query_text = _build_vsi_prompt_text(keyframes, question, options)

    content = [{"type": "image"} for _ in frames]
    content.append({"type": "text", "text": query_text})
    messages = [{"role": "user", "content": content}]

    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[prompt],
        images=frames,
        padding=True,
        return_tensors="pt",
    )
    inputs = {
        key: (
            val.to(device, dtype=dtype) if val.is_floating_point() else val.to(device)
        )
        for key, val in inputs.items()
    }

    prompt_len = inputs["input_ids"].shape[1]
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    return processor.decode(
        output_ids[0, prompt_len:], skip_special_tokens=True
    ).strip()


@torch.no_grad()
def _ask_blip2_qformer(
    vlm_bundle: Dict[str, Any],
    keyframes: List[Dict[str, Any]],
    question: str,
    options: Optional[List[str]] = None,
    max_new_tokens: int = 16,
) -> str:
    """
    Multi-frame Q-Former concatenation inference for `Salesforce/blip2-opt-2.7b`.
    """
    processor = vlm_bundle["processor"]
    model = vlm_bundle["model"]
    device = vlm_bundle["device"]
    dtype = vlm_bundle["dtype"]

    visual_token_chunks: List[torch.Tensor] = []
    for start in range(0, len(keyframes), 8):
        chunk_imgs = [item["frame"] for item in keyframes[start : start + 8]]
        pv = processor(images=chunk_imgs, return_tensors="pt").pixel_values.to(
            device, dtype=dtype
        )
        image_embeds = model.vision_model(pixel_values=pv)[0]
        image_atts = torch.ones(
            image_embeds.size()[:-1], dtype=torch.long, device=device
        )
        query_tokens = model.query_tokens.expand(image_embeds.shape[0], -1, -1)
        query_outputs = model.qformer(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
        )
        proj_tokens = model.language_projection(query_outputs[0])
        visual_token_chunks.append(proj_tokens)

    all_visual_embeds = torch.cat(visual_token_chunks, dim=0)
    all_visual_embeds = all_visual_embeds.reshape(1, -1, all_visual_embeds.shape[-1])
    visual_mask = torch.ones(
        all_visual_embeds.size()[:-1], dtype=torch.long, device=device
    )

    if options:
        choices_str = " ".join(options)
        prompt = f"Question: {question} Options: {choices_str}. Answer:"
    else:
        prompt = f"Question: {question} Answer with a number:"

    text_inputs = processor.tokenizer(prompt, return_tensors="pt").to(device)
    text_embeds = model.get_input_embeddings()(text_inputs.input_ids)

    inputs_embeds = torch.cat([all_visual_embeds, text_embeds], dim=1)
    attention_mask = torch.cat([visual_mask, text_inputs.attention_mask], dim=1)

    output_ids = model.language_model.generate(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
    )
    return processor.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()


@torch.no_grad()
def ask_vlm(
    vlm_bundle: Dict[str, Any],
    keyframes: List[Dict[str, Any]],
    question: str,
    options: Optional[List[str]] = None,
    max_new_tokens: int = 16,
) -> str:
    """
    Unified VQA entry point: routes to the active VLM backend seamlessly.
    """
    if not keyframes:
        return ""

    if vlm_bundle["backend"] == "blip2_qformer":
        return _ask_blip2_qformer(
            vlm_bundle, keyframes, question, options, max_new_tokens
        )
    return _ask_chat_vlm(vlm_bundle, keyframes, question, options, max_new_tokens)


# =====================================================================
# 5. ACCURACY EVALUATION AGAINST GROUND TRUTH
# =====================================================================
def _score_multiple_choice(
    prediction: str, ground_truth: str, options: List[str]
) -> float:
    """
    Scores multiple-choice questions (returns 1.0 if correct, 0.0 otherwise).
    Accepts either the option letter (e.g., 'B') or the option's text content.
    """
    letter_match = re.search(r"\b([a-d])\b", prediction)
    if letter_match and letter_match.group(1) == ground_truth:
        return 1.0

    for option in options:
        opt_lower = option.lower().strip()
        is_gt_option = opt_lower.startswith(f"{ground_truth}.") or opt_lower.startswith(
            f"({ground_truth})"
        )
        if is_gt_option:
            option_body = re.sub(r"^\(?[a-d]\)?\.?\s*", "", opt_lower)
            if option_body and option_body in prediction:
                return 1.0

    return 1.0 if prediction == ground_truth else 0.0


def _score_numerical_mra(prediction: str, ground_truth: str) -> float:
    """
    Scores numerical questions using VSI-Bench's Mean Relative Accuracy (MRA).
    Measures how close the predicted number is to the ground truth across 10
    tolerance levels (from 50% relative error down to 5% relative error).
    """
    pred_match = re.search(r"[-+]?\d*\.?\d+", prediction)
    gt_match = re.search(r"[-+]?\d*\.?\d+", ground_truth)

    if not pred_match or not gt_match:
        return 1.0 if prediction == ground_truth else 0.0

    pred_val = float(pred_match.group(0))
    gt_val = float(gt_match.group(0))

    if gt_val == 0.0:
        return 1.0 if pred_val == 0.0 else 0.0

    relative_error = abs(pred_val - gt_val) / abs(gt_val)
    thresholds = np.linspace(0.50, 0.95, 10)
    passed = [1.0 if relative_error < (1.0 - t) else 0.0 for t in thresholds]
    return float(np.mean(passed))


def evaluate_accuracy(
    prediction: str,
    ground_truth: str,
    options: Optional[List[str]] = None,
) -> float:
    """
    Compares the VLM's answer against the VSI-Bench ground truth.
    Returns a score between 0.0 and 1.0.
    """
    pred_clean = prediction.strip().lower()
    gt_clean = ground_truth.strip().lower()

    if options:
        return _score_multiple_choice(pred_clean, gt_clean, options)
    return _score_numerical_mra(pred_clean, gt_clean)


# =====================================================================
# 6. VIDEO STREAMING FROM HUGGING FACE ARCHIVES
# =====================================================================
def iter_vsi_videos(
    target_scenes: Optional[Set[str]] = None,
    cache_dir: str = "./vsi_videos",
    cleanup: bool = True,
) -> Generator[Tuple[str, str], None, None]:
    """
    Streams VSI-Bench videos one dataset archive at a time (`arkitscenes.zip`,
    `scannet.zip`, `scannetpp.zip`), yielding `(scene_name, local_mp4_path)`.
    """
    repo_id = "nyu-visionx/VSI-Bench"
    archives = ("arkitscenes.zip", "scannet.zip", "scannetpp.zip")
    remaining = set(target_scenes) if target_scenes is not None else None

    base_dir = Path(cache_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    for zip_name in archives:
        if remaining is not None and len(remaining) == 0:
            break

        print(f"\n[Storage] Downloading {zip_name}...")
        local_zip = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=zip_name,
            local_dir=str(base_dir / "zips"),
        )

        extract_dir = base_dir / Path(zip_name).stem
        extract_dir.mkdir(parents=True, exist_ok=True)

        try:
            with zipfile.ZipFile(local_zip, "r") as zf:
                for member in sorted(zf.namelist()):
                    if not member.endswith(".mp4"):
                        continue

                    scene_name = Path(member).stem
                    if remaining is not None and scene_name not in remaining:
                        continue

                    extracted_path = zf.extract(member, path=extract_dir)
                    if remaining is not None:
                        remaining.remove(scene_name)

                    yield scene_name, extracted_path
        finally:
            if cleanup:
                print(f"[Storage] Removing temporary files for {zip_name}...")
                shutil.rmtree(extract_dir, ignore_errors=True)
                Path(local_zip).unlink(missing_ok=True)


# =====================================================================
# 7. MAIN TWO-STAGE EVALUATION PIPELINE
# =====================================================================
def get_kfs_methods() -> List[Any]:
    """
    Returns the list of swappable Stage 1 KFS methods to benchmark.
    Uncomment any additional methods you want included in the comparison table.
    """
    return [
        UniformSamplingMethod(step=30),
        # FourierMethod(threshold=0.65, blur_thresh=15.0),
        # PixelIntensityMethod(threshold=45.0),
        # ColorHistogramMethod(threshold=0.35, grid_size=(2, 2)),
        # LocalDescriptorMethod(threshold=0.70, n_features=500),
        # LucasKanadeOpticalFlowMethod(
        #     threshold=85.0, max_corners=250, min_survival_ratio=0.45
        # ),
        # FarnebackOpticalFlowMethod(threshold=25.0, grid_size=(160, 120)),
        EgoMotionAndCascadeKFS(
            flow_trigger_thresh=45,
            static_sad_thresh=20,
            blur_thresh=15.0,
            orb_thresh=0.90,
        ),
        # QuaternionFourierFusionMethod(threshold=0.52, blur_thresh=15.0, adaptive=True),
    ]


def main(
    config: str = "debiased",
    vlm_model: str = DEFAULT_VLM_MODEL,
    stage2_selector: str = "aks",
    max_videos: Optional[int] = 5,
    max_kfs_frames: Optional[int] = None,
    top_k_values: Sequence[int] = (8, 16, 32),
    clip_batch_size: int = 32,
    video_cache_dir: Optional[str] = None,
) -> None:
    """
    Runs the full Two-Stage KFS + VQA evaluation on VSI-Bench.

    Args:
        config:          VSI-Bench split config ('debiased', 'pruned', 'full').
        vlm_model:       Key in `VLM_REGISTRY` (e.g., 'qwen2.5-vl-7b',
                         'smolvlm2-2.2b', 'llava-onevision-7b', 'blip2-opt-2.7b')
                         OR any Hugging Face repo ID / local checkpoint path.
        stage2_selector: Query-aware Stage 2 selector ('clip_topk', 'clip_nms', 'aks').
        max_videos:      Number of VSI-Bench scenes to evaluate (None = all scenes).
        max_kfs_frames:  Optional hard cap on Stage 1 keyframes per video.
        top_k_values:    Frame budgets K to evaluate in Stage 2.
        clip_batch_size: Mini-batch size for CLIP keyframe encoding.
        video_cache_dir: Temp storage directory for downloaded VSI-Bench archives.
    """
    top_k_list = sorted(set(top_k_values))
    cache_root = video_cache_dir or os.path.join(
        os.environ.get("TMPDIR", "."), "vsi_videos"
    )

    # 1. Load VSI-Bench annotations grouped by scene
    vsi_questions = load_vsi_bench(config=config, split="test")
    questions_by_scene: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for q in vsi_questions:
        questions_by_scene[q["scene_name"]].append(q)

    all_scenes = sorted(questions_by_scene.keys())
    selected_scenes = set(all_scenes[:max_videos] if max_videos else all_scenes)
    total_q = sum(len(questions_by_scene[s]) for s in selected_scenes)

    print(
        f"Loaded VSI-Bench ({config}): {total_q} questions across "
        f"{len(selected_scenes)} videos."
    )

    # 2. Load Stage 2 CLIP scorer + Swappable VQA/VLM backend once on GPU
    clip_bundle = load_clip_filter("openai/clip-vit-base-patch32")
    vlm_bundle = load_vlm(vlm_model)

    # 3. Initialize swappable Stage 1 KFS methods
    kfs_methods = get_kfs_methods()

    stats = defaultdict(
        lambda: {
            "acc_by_k": defaultdict(list),
            "acc_by_type": defaultdict(list),
            "selected_frames": [],
            "compression_ratio": [],
            "avg_sharpness": [],
            "latency_ms": [],
        }
    )

    # 4. Stream through VSI-Bench videos and evaluate each KFS method
    for vid_idx, (scene_name, video_path) in enumerate(
        iter_vsi_videos(
            target_scenes=selected_scenes, cache_dir=cache_root, cleanup=True
        ),
        start=1,
    ):
        scene_questions = questions_by_scene[scene_name]
        question_texts = [q["question"] for q in scene_questions]
        print(
            f"\n[Video {vid_idx}/{len(selected_scenes)}] "
            f"Scene '{scene_name}' ({len(scene_questions)} questions)"
        )

        for method in kfs_methods:
            # Stage 1: Question-agnostic KFS extraction
            sampled_video, kfs_metrics = perform_kfs(
                video_path=video_path,
                kfs_method=method,
                max_frames=max_kfs_frames,
            )

            stats[method.name]["selected_frames"].append(kfs_metrics["selected_frames"])
            stats[method.name]["compression_ratio"].append(
                kfs_metrics["compression_ratio"]
            )
            stats[method.name]["avg_sharpness"].append(kfs_metrics["avg_sharpness"])
            stats[method.name]["latency_ms"].append(kfs_metrics["latency_ms_per_frame"])

            # Stage 2A: Encode Stage 1 keyframes once & score against all scene questions
            image_embeds = encode_keyframes_clip(
                clip_bundle=clip_bundle,
                sampled_video=sampled_video,
                batch_size=clip_batch_size,
            )
            score_matrix = compute_query_frame_scores(
                clip_bundle=clip_bundle,
                image_embeds=image_embeds,
                questions=question_texts,
            )

            # Stage 2B: Select Top-K frames per question & run swappable VLM
            for k in top_k_list:
                for q_idx, q in enumerate(scene_questions):
                    top_frames = select_stage2_frames(
                        sampled_video=sampled_video,
                        frame_scores=score_matrix[q_idx],
                        top_k=k,
                        selector=stage2_selector,
                    )
                    vlm_answer = ask_vlm(
                        vlm_bundle=vlm_bundle,
                        keyframes=top_frames,
                        question=q["question"],
                        options=q["options"],
                    )
                    acc = evaluate_accuracy(
                        prediction=vlm_answer,
                        ground_truth=q["ground_truth"],
                        options=q["options"],
                    )
                    stats[method.name]["acc_by_k"][k].append(acc)
                    if k == max(top_k_list):
                        stats[method.name]["acc_by_type"][q["question_type"]].append(
                            acc
                        )

            del image_embeds
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # 5. Print comprehensive comparison table
    k_headers = " | ".join(f"{f'Top-{k} Acc':>10}" for k in top_k_list)
    header = (
        f"{'KFS Method':<32} | {'Avg KFs':>7} | {'Keep %':>6} | "
        f"{'Sharpness':>9} | {'ms/frame':>8} | {k_headers}"
    )
    table_width = len(header)

    print("\n" + "=" * table_width)
    print(
        f"VSI-BENCH ({config.upper()}) TWO-STAGE SUMMARY — "
        f"{len(selected_scenes)} VIDEOS | Stage2={stage2_selector} -> VLM={vlm_model}"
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

    # 6. Print per-question-type breakdown at the largest Top-K budget
    max_k = max(top_k_list)
    print(f"\nPer-Question-Type Accuracy at Top-{max_k} ({vlm_model}):")
    for method in kfs_methods:
        type_dict = stats[method.name]["acc_by_type"]
        if not type_dict:
            continue
        breakdown = ", ".join(
            f"{qtype}: {np.mean(scores) * 100.0:.1f}% (n={len(scores)})"
            for qtype, scores in sorted(type_dict.items())
        )
        print(f"  - {method.name}: {breakdown}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Two-Stage KFS + Swappable VLM Evaluation on VSI-Bench"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="debiased",
        choices=["debiased", "unbiased", "pruned", "full"],
        help="VSI-Bench dataset split configuration.",
    )
    parser.add_argument(
        "--vlm-model",
        type=str,
        default=DEFAULT_VLM_MODEL,
        help=(
            f"VLM preset ({', '.join(VLM_REGISTRY.keys())}) "
            "or any Hugging Face model ID."
        ),
    )
    parser.add_argument(
        "--stage2-selector",
        type=str,
        default="aks",
        choices=["clip_topk", "clip_nms", "aks"],
        help="Stage 2 query-aware frame selection algorithm.",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=5,
        help="Number of scenes to evaluate (pass -1 for all scenes).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        nargs="+",
        default=[8, 16, 32],
        help="List of Top-K frame budgets to evaluate (e.g., --top-k 8 16 32).",
    )
    parser.add_argument(
        "--video-cache-dir",
        type=str,
        default=None,
        help="Directory for temporary VSI-Bench zip/mp4 extraction.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(
        config=args.config,
        vlm_model=args.vlm_model,
        stage2_selector=args.stage2_selector,
        max_videos=None if args.max_videos < 0 else args.max_videos,
        top_k_values=args.top_k,
        video_cache_dir=args.video_cache_dir,
    )
