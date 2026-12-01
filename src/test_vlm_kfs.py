"""
Training-Free Two-Stage Video-QA Keyframe Selection (KFS) Benchmark for VSI-Bench.

Pipeline Overview:
    Stage 1 (Question-Agnostic Visual Filtering):
        Swappable KFS methods (e.g., `EgoMotionAndCascadeKFS`, `UniformSamplingMethod`)
        filter raw video frames in a single pass and record why each keyframe was
        triggered (e.g., motion/cascade score + Laplacian sharpness).

    Stage 2 (Query-Aware Retrieval + VQA):
        1. Encodes Stage 1 candidate keyframes once per video with CLIP.
        2. Retrieves the Top-K most query-relevant keyframes (`clip_topk` by default,
           with optional `clip_nms` or `aks`) and attaches rank + similarity scores.
        3. Queries a swappable VLM (`VLM_REGISTRY` preset or Hugging Face ID) and
           logs full Stage 1 -> Stage 2 -> VLM decision traces for explainability.
"""

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass, field
import json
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
    AutoModelForImageTextToText,
    AutoProcessor,
    Blip2ForConditionalGeneration,
    Blip2Processor,
    CLIPModel,
    CLIPProcessor,
)

# Swappable Stage 1 KFS methods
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
# 0. VLM REGISTRY & STRUCTURED DATA MODELS
# =====================================================================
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


@dataclass
class Keyframe:
    """Single keyframe surviving Stage 1 with full provenance metadata."""

    pool_idx: int
    raw_frame_idx: int
    timestamp: float
    image: Image.Image
    sharpness: float
    stage1_score: float
    stage1_reason: str


@dataclass
class Stage1Summary:
    """Intrinsic efficiency and quality metrics for Stage 1 KFS."""

    total_frames: int
    selected_frames: int
    compression_ratio: float
    avg_sharpness: float
    latency_ms_per_frame: float


@dataclass
class RetrievedFrame:
    """Keyframe selected in Stage 2 along with its query-relevance explanation."""

    keyframe: Keyframe
    clip_score: float
    clip_rank: int  # 1-based rank among all Stage 1 keyframes for this query


@dataclass
class MethodBenchmarkStats:
    """Aggregated evaluation metrics across all videos for one Stage 1 method."""

    acc_by_k: Dict[int, List[float]] = field(default_factory=lambda: defaultdict(list))
    acc_by_type: Dict[str, List[float]] = field(
        default_factory=lambda: defaultdict(list)
    )
    selected_frames: List[int] = field(default_factory=list)
    compression_ratios: List[float] = field(default_factory=list)
    avg_sharpness: List[float] = field(default_factory=list)
    latency_ms: List[float] = field(default_factory=list)
    vlm_cache_hits: int = 0


def format_decision_trace(
    method_name: str,
    scene_name: str,
    question: str,
    options: Optional[List[str]],
    ground_truth: str,
    prediction: str,
    accuracy: float,
    stage1_summary: Stage1Summary,
    retrieved: List[RetrievedFrame],
) -> str:
    """Formats a human-readable Stage 1 -> Stage 2 -> VLM audit report."""
    lines = [
        "-" * 76,
        f"[{method_name} -> CLIP Top-{len(retrieved)}] Scene: {scene_name}",
        f"Question : {question}",
    ]
    if options:
        lines.append(f"Options  : {' | '.join(options)}")
    lines.extend(
        [
            f"Result   : Pred='{prediction}' | GT='{ground_truth}' | Score={accuracy:.2f}",
            (
                f"Stage 1  : {stage1_summary.total_frames} raw frames -> "
                f"{stage1_summary.selected_frames} keyframes "
                f"({stage1_summary.compression_ratio * 100:.1f}% kept, "
                f"{stage1_summary.latency_ms_per_frame:.2f} ms/frame)"
            ),
            "Stage 2  : Retrieved chronological keyframes:",
        ]
    )
    for item in retrieved:
        kf = item.keyframe
        lines.append(
            f"  - t={kf.timestamp:>6.2f}s (raw #{kf.raw_frame_idx:<4d}) | "
            f"CLIP={item.clip_score:.3f} (rank #{item.clip_rank}/{stage1_summary.selected_frames}) | "
            f"Stage1: {kf.stage1_reason} | sharp={kf.sharpness:.0f}"
        )
    return "\n".join(lines)


# =====================================================================
# 1. DATASET LOADER (VSI-BENCH)
# =====================================================================
def load_vsi_bench(
    config: str = "debiased", split: str = "test"
) -> List[Dict[str, Any]]:
    """Loads VSI-Bench annotations from Hugging Face."""
    config_files = {
        "debiased": "test_debiased.parquet",
        "unbiased": "test_debiased.parquet",
        "pruned": "test_pruned.parquet",
        "full": "test.jsonl",
    }
    if config not in config_files:
        raise ValueError(f"Unknown config '{config}'. Choose from {list(config_files)}")

    filename = config_files[config]
    local_file = hf_hub_download(
        repo_id="nyu-visionx/VSI-Bench",
        repo_type="dataset",
        filename=filename,
    )
    builder = "parquet" if filename.endswith(".parquet") else "json"
    dataset = load_dataset(builder, data_files={split: local_file}, split=split)

    return [
        {
            "id": int(row["id"]),
            "dataset": str(row["dataset"]),
            "scene_name": str(row["scene_name"]),
            "question_type": str(row.get("question_type", "unknown")),
            "question": str(row["question"]),
            "options": list(row["options"]) if row.get("options") else None,
            "ground_truth": str(row["ground_truth"]).strip(),
        }
        for row in dataset
    ]


# =====================================================================
# 2. STAGE 1: EXPLAINABLE QUESTION-AGNOSTIC KEYFRAME SELECTION
# =====================================================================
def _describe_stage1_trigger(score: Any, features: Any) -> Tuple[float, str]:
    """Extracts a numeric score and concise trigger description from `evaluate_frame`."""
    num_score = float(score) if isinstance(score, (int, float, np.floating)) else 0.0
    if isinstance(features, dict):
        stage_tag = (
            features.get("stage") or features.get("reason") or features.get("trigger")
        )
        if stage_tag:
            return num_score, f"{stage_tag} (score={num_score:.2f})"
    if isinstance(score, (int, float, np.floating)):
        return num_score, f"trigger_score={num_score:.2f}"
    return 0.0, "periodic_step"


def extract_stage1_keyframes(
    video_path: str,
    kfs_method: Any,
    max_frames: Optional[int] = None,
    frame_size: Tuple[int, int] = (384, 288),
) -> Tuple[List[Keyframe], Stage1Summary]:
    """
    Runs a swappable Stage 1 KFS algorithm over `video_path` and preserves
    per-frame trigger provenance for explainability.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    keyframes: List[Keyframe] = []
    frame_idx = 0
    t_start = time.perf_counter()

    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        if frame_idx == 0:
            kfs_method.set_reference(frame_bgr)
            is_keyframe = True
            stage1_score, stage1_reason = 1.0, "initial_anchor_frame"
        else:
            raw_score, is_keyframe, current_features = kfs_method.evaluate_frame(
                frame_bgr
            )
            if is_keyframe:
                kfs_method.set_reference(frame_bgr, current_features)
                stage1_score, stage1_reason = _describe_stage1_trigger(
                    raw_score, current_features
                )

        if is_keyframe:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            resized_bgr = cv2.resize(
                frame_bgr, frame_size, interpolation=cv2.INTER_AREA
            )
            frame_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)

            keyframes.append(
                Keyframe(
                    pool_idx=len(keyframes),
                    raw_frame_idx=frame_idx,
                    timestamp=round(frame_idx / fps, 2),
                    image=Image.fromarray(frame_rgb),
                    sharpness=sharpness,
                    stage1_score=stage1_score,
                    stage1_reason=stage1_reason,
                )
            )

        frame_idx += 1

    elapsed_sec = time.perf_counter() - t_start
    cap.release()

    if max_frames is not None and len(keyframes) > max_frames:
        keep_idx = np.linspace(0, len(keyframes) - 1, max_frames, dtype=int)
        keyframes = [keyframes[i] for i in keep_idx]
        for new_idx, kf in enumerate(keyframes):
            kf.pool_idx = new_idx

    total_frames = max(1, frame_idx)
    selected_count = len(keyframes)
    avg_sharpness = (
        float(np.mean([kf.sharpness for kf in keyframes])) if keyframes else 0.0
    )

    summary = Stage1Summary(
        total_frames=total_frames,
        selected_frames=selected_count,
        compression_ratio=selected_count / total_frames,
        avg_sharpness=avg_sharpness,
        latency_ms_per_frame=(elapsed_sec * 1000.0) / total_frames,
    )
    return keyframes, summary


# =====================================================================
# 3. STAGE 2A: ZERO-SHOT CLIP ENCODING & EXPLAINABLE TOP-K RETRIEVAL
# =====================================================================
def _unwrap_clip_features(output: Any) -> torch.Tensor:
    """Compatibility helper for `transformers >= 5.0` pooling outputs."""
    return output.pooler_output if hasattr(output, "pooler_output") else output


def load_clip_retriever(
    model_id: str = "openai/clip-vit-base-patch32",
) -> Dict[str, Any]:
    """Loads CLIP ViT-B/32 for zero-shot text-to-keyframe similarity."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id, torch_dtype=dtype).to(device)
    model.eval()
    return {"model": model, "processor": processor, "device": device, "dtype": dtype}


@torch.inference_mode()
def compute_clip_similarity_matrix(
    clip_bundle: Dict[str, Any],
    keyframes: List[Keyframe],
    questions: List[str],
    batch_size: int = 32,
) -> np.ndarray:
    """
    Computes `[num_questions, num_keyframes]` cosine similarity matrix in one
    batched pass over keyframes and questions.
    """
    if not keyframes or not questions:
        return np.zeros((len(questions), len(keyframes)), dtype=np.float32)

    processor = clip_bundle["processor"]
    model = clip_bundle["model"]
    device = clip_bundle["device"]
    dtype = clip_bundle["dtype"]

    img_chunks: List[torch.Tensor] = []
    for start in range(0, len(keyframes), batch_size):
        imgs = [kf.image for kf in keyframes[start : start + batch_size]]
        px = processor(images=imgs, return_tensors="pt")["pixel_values"].to(
            device, dtype=dtype
        )
        emb = _unwrap_clip_features(model.get_image_features(pixel_values=px))
        img_chunks.append(emb / emb.norm(dim=-1, keepdim=True))
    image_embeds = torch.cat(img_chunks, dim=0)

    txt_inputs = processor(
        text=questions, return_tensors="pt", padding=True, truncation=True
    ).to(device)
    text_embeds = _unwrap_clip_features(model.get_text_features(**txt_inputs))
    text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)

    return (text_embeds @ image_embeds.T).float().cpu().numpy()


def _select_indices_topk(scores: np.ndarray, top_k: int) -> List[int]:
    """Pure CLIP Top-K selection sorted chronologically."""
    if len(scores) <= top_k:
        return list(range(len(scores)))
    top_idx = np.argpartition(scores, -top_k)[-top_k:]
    return sorted(int(i) for i in top_idx)


def _select_indices_temporal_nms(scores: np.ndarray, top_k: int) -> List[int]:
    """CLIP Top-K with local temporal suppression to avoid near-duplicate frames."""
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
        suppressed[max(0, idx_int - radius) : min(n, idx_int + radius + 1)] = True

    if len(selected) < top_k:
        chosen = set(selected)
        for idx in order:
            idx_int = int(idx)
            if idx_int not in chosen:
                selected.append(idx_int)
                chosen.add(idx_int)
                if len(selected) == top_k:
                    break

    return sorted(selected)


def _select_indices_aks(
    scores: np.ndarray, top_k: int, max_level: int = 4, std_factor: float = 0.5
) -> List[int]:
    """Adaptive Keyframe Sampling (CVPR 2025): recursive relevance-weighted splits."""
    n = len(scores)
    if n <= top_k:
        return list(range(n))

    s_thr = float(np.std(scores)) * std_factor
    selected: List[int] = []

    def _bin_max(lo: int, hi: int, budget: int) -> List[int]:
        if budget <= 0 or hi <= lo:
            return []
        if hi - lo <= budget:
            return list(range(lo, hi))
        edges = np.linspace(lo, hi, budget + 1, dtype=int)
        picks = []
        for b in range(budget):
            b_lo, b_hi = int(edges[b]), max(int(edges[b]) + 1, int(edges[b + 1]))
            picks.append(b_lo + int(np.argmax(scores[b_lo : min(hi, b_hi)])))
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
        if (
            level >= max_level
            or float(np.max(seg) - np.mean(seg)) <= s_thr
            or length < 4
        ):
            selected.extend(_bin_max(lo, hi, budget))
            return

        mid = (lo + hi) // 2
        base = float(np.min(seg))
        w_left = max(1e-6, float(np.max(scores[lo:mid]) - base))
        w_right = max(1e-6, float(np.max(scores[mid:hi]) - base))
        left_budget = max(
            1, min(budget - 1, int(round(budget * (w_left / (w_left + w_right)))))
        )

        _recurse(lo, mid, left_budget, level + 1)
        _recurse(mid, hi, budget - left_budget, level + 1)

    _recurse(0, n, top_k, level=0)
    unique_sorted = sorted(set(selected))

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


def retrieve_stage2_keyframes(
    keyframes: List[Keyframe],
    scores: np.ndarray,
    top_k: int,
    selector: str = "clip_topk",
) -> List[RetrievedFrame]:
    """
    Selects Top-K keyframes in chronological order and attaches each frame's
    CLIP cosine similarity and global query rank.
    """
    if not keyframes:
        return []

    if selector == "clip_topk":
        chosen_indices = _select_indices_topk(scores, top_k)
    elif selector == "clip_nms":
        chosen_indices = _select_indices_temporal_nms(scores, top_k)
    elif selector == "aks":
        chosen_indices = _select_indices_aks(scores, top_k)
    else:
        raise ValueError(
            f"Unknown selector '{selector}'. Choose from ['clip_topk', 'clip_nms', 'aks']."
        )

    # Compute 1-based rank across all Stage 1 candidates for explainability
    rank_order = np.argsort(-scores)
    ranks = np.empty_like(rank_order)
    ranks[rank_order] = np.arange(1, len(scores) + 1)

    return [
        RetrievedFrame(
            keyframe=keyframes[idx],
            clip_score=float(scores[idx]),
            clip_rank=int(ranks[idx]),
        )
        for idx in chosen_indices
    ]


# =====================================================================
# 4. STAGE 2B: SWAPPABLE VQA / VLM BACKEND
# =====================================================================
def _resolve_dtype(dtype_name: str, device: str) -> torch.dtype:
    if device != "cuda":
        return torch.float32
    return {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }.get(dtype_name.lower(), torch.bfloat16)


def load_vlm(
    model_name_or_id: str = DEFAULT_VLM_MODEL,
    dtype_override: Optional[str] = None,
    attn_implementation: Optional[str] = None,
) -> Dict[str, Any]:
    """Loads a VLM by registry preset or Hugging Face model ID."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if model_name_or_id in VLM_REGISTRY:
        cfg = dict(VLM_REGISTRY[model_name_or_id])
    else:
        backend = "blip2_qformer" if "blip2" in model_name_or_id.lower() else "chat_vlm"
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
        proc_kwargs = dict(cfg.get("processor_kwargs", {}))
        for k in ("min_pixels", "max_pixels"):
            if k in cfg:
                proc_kwargs[k] = cfg[k]
        processor = AutoProcessor.from_pretrained(model_id, **proc_kwargs)
        try:
            model = AutoModelForImageTextToText.from_pretrained(
                model_id, torch_dtype=dtype, attn_implementation=attn_impl
            ).to(device)
        except (ValueError, ImportError):
            model = AutoModelForImageTextToText.from_pretrained(
                model_id, torch_dtype=dtype, attn_implementation="eager"
            ).to(device)

    model.eval()
    return {
        "backend": backend,
        "model": model,
        "processor": processor,
        "device": device,
        "dtype": dtype,
    }


def _build_prompt(
    retrieved: List[RetrievedFrame], question: str, options: Optional[List[str]]
) -> str:
    timestamps = ", ".join(f"{r.keyframe.timestamp}s" for r in retrieved)
    if options:
        return (
            f"These are chronological frames from an indoor walkthrough video "
            f"at timestamps [{timestamps}].\n"
            f"Question: {question}\n"
            f"Options: {' '.join(options)}\n"
            "Answer with only the option letter (A, B, C, or D)."
        )
    return (
        f"These are chronological frames from an indoor walkthrough video "
        f"at timestamps [{timestamps}].\n"
        f"Question: {question}\n"
        "Answer with only a single number."
    )


@torch.inference_mode()
def ask_vlm(
    vlm_bundle: Dict[str, Any],
    retrieved: List[RetrievedFrame],
    question: str,
    options: Optional[List[str]] = None,
    max_new_tokens: int = 16,
) -> str:
    """Queries the loaded VLM using the retrieved chronological keyframes."""
    if not retrieved:
        return ""

    processor = vlm_bundle["processor"]
    model = vlm_bundle["model"]
    device = vlm_bundle["device"]
    dtype = vlm_bundle["dtype"]
    frames = [r.keyframe.image for r in retrieved]

    if vlm_bundle["backend"] == "blip2_qformer":
        chunks = []
        for start in range(0, len(frames), 8):
            pv = processor(
                images=frames[start : start + 8], return_tensors="pt"
            ).pixel_values.to(device, dtype=dtype)
            img_emb = model.vision_model(pixel_values=pv)[0]
            img_att = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
            q_tok = model.query_tokens.expand(img_emb.shape[0], -1, -1)
            q_out = model.qformer(
                query_embeds=q_tok,
                encoder_hidden_states=img_emb,
                encoder_attention_mask=img_att,
            )
            chunks.append(model.language_projection(q_out[0]))

        vis_emb = torch.cat(chunks, dim=0).reshape(1, -1, chunks[0].shape[-1])
        vis_mask = torch.ones(vis_emb.size()[:-1], dtype=torch.long, device=device)
        prompt = (
            f"Question: {question} Options: {' '.join(options)}. Answer:"
            if options
            else f"Question: {question} Answer with a number:"
        )
        txt_in = processor.tokenizer(prompt, return_tensors="pt").to(device)
        txt_emb = model.get_input_embeddings()(txt_in.input_ids)
        out_ids = model.language_model.generate(
            inputs_embeds=torch.cat([vis_emb, txt_emb], dim=1),
            attention_mask=torch.cat([vis_mask, txt_in.attention_mask], dim=1),
            max_new_tokens=max_new_tokens,
        )
        return processor.tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()

    content = [{"type": "image"} for _ in frames]
    content.append(
        {"type": "text", "text": _build_prompt(retrieved, question, options)}
    )
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = processor(text=[prompt], images=frames, padding=True, return_tensors="pt")
    inputs = {
        k: (v.to(device, dtype=dtype) if v.is_floating_point() else v.to(device))
        for k, v in inputs.items()
    }
    prompt_len = inputs["input_ids"].shape[1]
    out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return processor.decode(out_ids[0, prompt_len:], skip_special_tokens=True).strip()


# =====================================================================
# 5. ACCURACY SCORING (MULTIPLE CHOICE + NUMERICAL MRA)
# =====================================================================
def evaluate_accuracy(
    prediction: str, ground_truth: str, options: Optional[List[str]] = None
) -> float:
    pred = prediction.strip().lower()
    gt = ground_truth.strip().lower()

    if options:
        match = re.search(r"\b([a-d])\b", pred)
        if match and match.group(1) == gt:
            return 1.0
        for opt in options:
            opt_l = opt.lower().strip()
            if opt_l.startswith(f"{gt}.") or opt_l.startswith(f"({gt})"):
                body = re.sub(r"^\(?[a-d]\)?\.?\s*", "", opt_l)
                if body and body in pred:
                    return 1.0
        return 1.0 if pred == gt else 0.0

    pred_m = re.search(r"[-+]?\d*\.?\d+", pred)
    gt_m = re.search(r"[-+]?\d*\.?\d+", gt)
    if not pred_m or not gt_m:
        return 1.0 if pred == gt else 0.0

    pred_val, gt_val = float(pred_m.group(0)), float(gt_m.group(0))
    if gt_val == 0.0:
        return 1.0 if pred_val == 0.0 else 0.0

    rel_err = abs(pred_val - gt_val) / abs(gt_val)
    thresholds = np.linspace(0.50, 0.95, 10)
    return float(np.mean([1.0 if rel_err < (1.0 - t) else 0.0 for t in thresholds]))


# =====================================================================
# 6. PERSISTENT VIDEO STREAMING & LOCAL CACHE
# =====================================================================
def iter_vsi_videos(
    target_scenes: Optional[Set[str]] = None,
    cache_dir: str = "./vsi_videos",
    cleanup: bool = False,
) -> Generator[Tuple[str, str], None, None]:
    """Yields `(scene_name, mp4_path)` using cached MP4s/ZIPs whenever available."""
    repo_id = "nyu-visionx/VSI-Bench"
    archives = ("arkitscenes.zip", "scannet.zip", "scannetpp.zip")
    remaining = set(target_scenes) if target_scenes is not None else None
    yielded: Set[str] = set()

    base_dir = Path(cache_dir)
    base_dir.mkdir(parents=True, exist_ok=True)

    # 1. Serve already-extracted MP4s directly
    cached_mp4s = {p.stem: p for p in base_dir.rglob("*.mp4")}
    candidates = sorted(remaining) if remaining is not None else sorted(cached_mp4s)
    for scene in candidates:
        if scene in cached_mp4s:
            yielded.add(scene)
            if remaining is not None:
                remaining.discard(scene)
            yield scene, str(cached_mp4s[scene])

    if remaining is not None and not remaining:
        return

    # 2. Extract missing scenes from local or downloaded archives
    zips_dir = base_dir / "zips"
    zips_dir.mkdir(parents=True, exist_ok=True)

    for zip_name in archives:
        if remaining is not None and not remaining:
            break

        local_zip_path = zips_dir / zip_name
        if local_zip_path.exists():
            print(f"[Storage] Using cached archive {local_zip_path}")
            local_zip = str(local_zip_path)
        else:
            print(f"[Storage] Downloading {zip_name} to {zips_dir}...")
            local_zip = hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                filename=zip_name,
                local_dir=str(zips_dir),
            )

        extract_dir = base_dir / Path(zip_name).stem
        extract_dir.mkdir(parents=True, exist_ok=True)

        try:
            with zipfile.ZipFile(local_zip, "r") as zf:
                for member in sorted(zf.namelist()):
                    if not member.endswith(".mp4"):
                        continue
                    scene = Path(member).stem
                    if scene in yielded or (
                        remaining is not None and scene not in remaining
                    ):
                        continue

                    target_mp4 = extract_dir / member
                    mp4_path = (
                        str(target_mp4)
                        if target_mp4.exists()
                        else zf.extract(member, path=extract_dir)
                    )
                    yielded.add(scene)
                    if remaining is not None:
                        remaining.discard(scene)
                    yield scene, mp4_path
        finally:
            if cleanup:
                shutil.rmtree(extract_dir, ignore_errors=True)
                Path(local_zip).unlink(missing_ok=True)


# =====================================================================
# 7. MAIN BENCHMARK ORCHESTRATOR
# =====================================================================
def get_kfs_methods() -> List[Any]:
    """Configure the swappable Stage 1 KFS baselines to benchmark."""
    return [
        UniformSamplingMethod(step=30),
        EgoMotionAndCascadeKFS(
            flow_trigger_thresh=45,
            static_sad_thresh=20,
            blur_thresh=15.0,
            orb_thresh=0.90,
        ),
        # Uncomment any additional Stage 1 method from `methods.py`:
        # QuaternionFourierFusionMethod(threshold=0.52, blur_thresh=15.0, adaptive=True),
        # FourierMethod(threshold=0.55, blur_thresh=15.0),
        # FarnebackOpticalFlowMethod(threshold=65.0, grid_size=(160, 120)),
    ]


def main(
    config: str = "debiased",
    vlm_model: str = DEFAULT_VLM_MODEL,
    stage2_selector: str = "clip_topk",
    max_videos: Optional[int] = 5,
    max_kfs_frames: Optional[int] = None,
    top_k_values: Sequence[int] = (8, 16, 32),
    clip_batch_size: int = 32,
    video_cache_dir: Optional[str] = None,
    cleanup_videos: bool = False,
    print_traces: int = 0,
    save_traces: Optional[str] = None,
) -> None:
    top_k_list = sorted(set(top_k_values))
    cache_root = video_cache_dir or os.environ.get("VSI_CACHE_DIR", "./vsi_videos")

    # 1. Load VSI-Bench annotations grouped by scene
    questions_by_scene: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in load_vsi_bench(config=config, split="test"):
        questions_by_scene[row["scene_name"]].append(row)

    all_scenes = sorted(questions_by_scene)
    sliced_scenes = all_scenes[:max_videos] if max_videos is not None else all_scenes
    selected_scenes = set(sliced_scenes)
    total_q = sum(len(questions_by_scene[s]) for s in selected_scenes)

    print(
        f"Loaded VSI-Bench ({config}): {total_q} questions across "
        f"{len(selected_scenes)} videos."
    )

    # 2. Load zero-shot CLIP retriever and swappable VLM
    clip_bundle = load_clip_retriever("openai/clip-vit-base-patch32")
    vlm_bundle = load_vlm(vlm_model)
    kfs_methods = get_kfs_methods()
    stats: Dict[str, MethodBenchmarkStats] = {
        m.name: MethodBenchmarkStats() for m in kfs_methods
    }

    trace_file = None
    if save_traces:
        Path(save_traces).parent.mkdir(parents=True, exist_ok=True)
        trace_file = open(save_traces, "w", encoding="utf-8")
    printed_traces = 0

    try:
        for vid_idx, (scene_name, video_path) in enumerate(
            iter_vsi_videos(
                target_scenes=selected_scenes,
                cache_dir=cache_root,
                cleanup=cleanup_videos,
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
                m_stats = stats[method.name]

                # Stage 1: Question-agnostic KFS extraction
                keyframes, s1_summary = extract_stage1_keyframes(
                    video_path=video_path,
                    kfs_method=method,
                    max_frames=max_kfs_frames,
                )
                m_stats.selected_frames.append(s1_summary.selected_frames)
                m_stats.compression_ratios.append(s1_summary.compression_ratio)
                m_stats.avg_sharpness.append(s1_summary.avg_sharpness)
                m_stats.latency_ms.append(s1_summary.latency_ms_per_frame)

                # Stage 2A: Single batched CLIP similarity computation
                score_matrix = compute_clip_similarity_matrix(
                    clip_bundle=clip_bundle,
                    keyframes=keyframes,
                    questions=question_texts,
                    batch_size=clip_batch_size,
                )

                # Stage 2B: Retrieve Top-K frames & query VLM (with subset deduplication)
                vlm_memo: Dict[Tuple[int, Tuple[int, ...]], str] = {}

                for k in top_k_list:
                    for q_idx, q in enumerate(scene_questions):
                        retrieved = retrieve_stage2_keyframes(
                            keyframes=keyframes,
                            scores=score_matrix[q_idx],
                            top_k=k,
                            selector=stage2_selector,
                        )
                        frame_sig = tuple(r.keyframe.pool_idx for r in retrieved)
                        memo_key = (q["id"], frame_sig)

                        if memo_key in vlm_memo:
                            vlm_answer = vlm_memo[memo_key]
                            m_stats.vlm_cache_hits += 1
                        else:
                            vlm_answer = ask_vlm(
                                vlm_bundle=vlm_bundle,
                                retrieved=retrieved,
                                question=q["question"],
                                options=q["options"],
                            )
                            vlm_memo[memo_key] = vlm_answer

                        acc = evaluate_accuracy(
                            prediction=vlm_answer,
                            ground_truth=q["ground_truth"],
                            options=q["options"],
                        )
                        m_stats.acc_by_k[k].append(acc)
                        if k == max(top_k_list):
                            m_stats.acc_by_type[q["question_type"]].append(acc)

                        if printed_traces < print_traces and k == min(top_k_list):
                            print(
                                format_decision_trace(
                                    method_name=method.name,
                                    scene_name=scene_name,
                                    question=q["question"],
                                    options=q["options"],
                                    ground_truth=q["ground_truth"],
                                    prediction=vlm_answer,
                                    accuracy=acc,
                                    stage1_summary=s1_summary,
                                    retrieved=retrieved,
                                )
                            )
                            printed_traces += 1

                        if trace_file is not None:
                            record = {
                                "kfs_method": method.name,
                                "stage2_selector": stage2_selector,
                                "top_k": k,
                                "scene_name": scene_name,
                                "question_id": q["id"],
                                "question_type": q["question_type"],
                                "question": q["question"],
                                "prediction": vlm_answer,
                                "ground_truth": q["ground_truth"],
                                "accuracy": acc,
                                "stage1_summary": asdict(s1_summary),
                                "retrieved_frames": [
                                    {
                                        "timestamp": r.keyframe.timestamp,
                                        "raw_frame_idx": r.keyframe.raw_frame_idx,
                                        "stage1_reason": r.keyframe.stage1_reason,
                                        "sharpness": round(r.keyframe.sharpness, 1),
                                        "clip_score": round(r.clip_score, 4),
                                        "clip_rank": r.clip_rank,
                                    }
                                    for r in retrieved
                                ],
                            }
                            trace_file.write(json.dumps(record) + "\n")

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    finally:
        if trace_file is not None:
            trace_file.close()

    # 5. Print summary table
    k_headers = " | ".join(f"{f'Top-{k} Acc':>10}" for k in top_k_list)
    header = (
        f"{'KFS Method':<30} | {'Avg KFs':>7} | {'Keep %':>6} | "
        f"{'Sharpness':>9} | {'ms/frame':>8} | {k_headers}"
    )
    width = len(header)

    print("\n" + "=" * width)
    print(
        f"VSI-BENCH ({config.upper()}) SUMMARY — {len(selected_scenes)} VIDEOS | "
        f"Stage2={stage2_selector} -> VLM={vlm_model}"
    )
    print("=" * width)
    print(header)
    print("-" * width)

    for method in kfs_methods:
        s = stats[method.name]
        avg_kfs = float(np.mean(s.selected_frames)) if s.selected_frames else 0.0
        keep_pct = (
            float(np.mean(s.compression_ratios)) * 100.0
            if s.compression_ratios
            else 0.0
        )
        sharp = float(np.mean(s.avg_sharpness)) if s.avg_sharpness else 0.0
        lat = float(np.mean(s.latency_ms)) if s.latency_ms else 0.0
        k_cells = " | ".join(
            f"{(float(np.mean(s.acc_by_k[k])) * 100.0 if s.acc_by_k[k] else 0.0):>9.2f}%"
            for k in top_k_list
        )
        print(
            f"{method.name:<30} | {avg_kfs:>7.1f} | {keep_pct:>5.1f}% | "
            f"{sharp:>9.1f} | {lat:>8.2f} | {k_cells}"
        )
        if s.vlm_cache_hits > 0:
            print(
                f"  -> Saved {s.vlm_cache_hits} redundant VLM forward passes via subset caching."
            )

    max_k = max(top_k_list)
    print(f"\nPer-Question-Type Accuracy at Top-{max_k} ({vlm_model}):")
    for method in kfs_methods:
        type_dict = stats[method.name].acc_by_type
        if not type_dict:
            continue
        breakdown = ", ".join(
            f"{qtype}: {np.mean(scores) * 100.0:.1f}% (n={len(scores)})"
            for qtype, scores in sorted(type_dict.items())
        )
        print(f"  - {method.name}: {breakdown}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Explainable Training-Free Two-Stage KFS + CLIP Top-K Benchmark on VSI-Bench"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="debiased",
        choices=["debiased", "unbiased", "pruned", "full"],
    )
    parser.add_argument("--vlm-model", type=str, default=DEFAULT_VLM_MODEL)
    parser.add_argument(
        "--stage2-selector",
        type=str,
        default="clip_topk",
        choices=["clip_topk", "clip_nms", "aks"],
        help="Training-free Stage 2 query-aware retrieval algorithm (default: clip_topk).",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=5,
        help="Number of scenes to evaluate (-1 for all scenes).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        nargs="+",
        default=[8, 16, 32],
        help="Top-K frame budgets to evaluate.",
    )
    parser.add_argument("--video-cache-dir", type=str, default=None)
    parser.add_argument("--cleanup-videos", action="store_true")
    parser.add_argument(
        "--print-traces",
        type=int,
        default=0,
        help="Print the first N Stage 1 -> Stage 2 -> VLM decision traces to stdout.",
    )
    parser.add_argument(
        "--save-traces",
        type=str,
        default=None,
        help="Optional JSONL path to save per-question Stage 1 + Stage 2 audit trails.",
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
        cleanup_videos=args.cleanup_videos,
        print_traces=args.print_traces,
        save_traces=args.save_traces,
    )
