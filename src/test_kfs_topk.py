import os
import re
import shutil
import time
import zipfile
import cv2
import torch
import numpy as np

from typing import Any, Dict, Generator, List, Optional, Sequence, Set, Tuple
from collections import defaultdict
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from PIL import Image

from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    CLIPModel,
    CLIPProcessor,
    AutoModelForMultimodalLM,
)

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
# 2. KEYFRAME SELECTION (SWAPPABLE KFS METHOD + INTRINSIC METRICS)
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
                    "timestamp": round(frame_idx / fps, 2),
                    "sharpness": round(sharpness, 1),
                    "trigger_score": round(float(score), 3),
                    "motion_label": getattr(kfs_method, "last_motion_label", "N/A"),
                    "stage_reached": getattr(kfs_method, "last_stage_reached", 0),
                }
            )

        frame_idx += 1

    elapsed_sec = time.perf_counter() - t_start
    cap.release()

    if max_frames is not None and len(sampled_video) > max_frames:
        even_indices = np.linspace(0, len(sampled_video) - 1, max_frames, dtype=int)
        sampled_video = [sampled_video[i] for i in even_indices]
        sharpness_scores = [sharpness_scores[i] for i in even_indices]

    timestamps = [item["timestamp"] for item in sampled_video]
    max_gap_sec = float(np.max(np.diff(timestamps))) if len(timestamps) > 1 else 0.0

    total_frames = max(1, frame_idx)
    selected_count = len(sampled_video)
    metrics = {
        "total_frames": float(total_frames),
        "selected_frames": float(selected_count),
        "compression_ratio": selected_count / total_frames,
        "avg_sharpness": float(np.mean(sharpness_scores)) if sharpness_scores else 0.0,
        "max_gap_sec": max_gap_sec,
        "latency_ms_per_frame": (elapsed_sec * 1000.0) / total_frames,
    }

    return sampled_video, metrics


# =====================================================================
# 3. TWO-STAGE MODELS: CLIP QUESTION FILTER + MULTI-IMAGE VLM (SMOLVLM2)
# =====================================================================
def _unwrap_clip_features(output: Any) -> torch.Tensor:
    """
    Handles transformers >= 5.0 where `get_image_features` / `get_text_features`
    return `BaseModelOutputWithPooling` instead of a raw `torch.Tensor`.
    """
    return output.pooler_output if hasattr(output, "pooler_output") else output


def load_clip_filter(model_id: str = "openai/clip-vit-base-patch32") -> Dict[str, Any]:
    """
    Loads OpenAI CLIP ViT-B/32 (~350 MB VRAM in FP16) to rank and retrieve
    the top-K question-relevant keyframes before multi-image VLM inference.
    """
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
def encode_keyframes_clip(
    clip_bundle: Dict[str, Any],
    sampled_video: List[Dict[str, Any]],
    batch_size: int = 32,
) -> torch.Tensor:
    """
    Encodes all KFS-selected frames into L2-normalized CLIP embeddings in small
    mini-batches (`batch_size=32`). Computed ONCE per video, not per question.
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
def rank_frames_clip_nms(
    clip_bundle,
    image_embeds,
    questions,
    max_top_k,
    sim_threshold=0.90,
    timestamps=None,
    min_gap_sec=0.0,
):
    """
    CLIP Non-Maximum Suppression: picks highest-relevance frames first and
    suppresses candidates too visually similar (or too close in time) to
    already-selected frames, backfilling if needed to reach up to `max_top_k`.
    """
    num_frames = image_embeds.shape[0]
    if num_frames == 0 or not questions:
        return [[] for _ in questions]

    processor = clip_bundle["processor"]
    model = clip_bundle["model"]
    device = clip_bundle["device"]

    text_inputs = processor(
        text=questions, return_tensors="pt", padding=True, truncation=True
    ).to(device)
    text_embeds = _unwrap_clip_features(model.get_text_features(**text_inputs))
    text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)

    rel_np = (text_embeds @ image_embeds.T).float().cpu().numpy()
    sim_np = (image_embeds @ image_embeds.T).float().cpu().numpy()
    ts_np = np.asarray(timestamps, dtype=np.float32) if timestamps is not None else None

    k = min(max_top_k, num_frames)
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
                too_similar = float(sim_np[cand, other]) >= sim_threshold
                too_close_in_time = (
                    ts_np is not None
                    and min_gap_sec > 0.0
                    and abs(float(ts_np[cand] - ts_np[other])) < min_gap_sec
                )
                if too_similar or too_close_in_time:
                    suppressed.add(other)

        if len(kept) < k:
            for cand in order:
                if int(cand) not in kept:
                    kept.append(int(cand))
                if len(kept) == k:
                    break

        ranked.append(kept)

    return ranked


@torch.no_grad()
def compute_clip_diversity(image_embeds: torch.Tensor) -> float:
    """1.0 - mean off-diagonal cosine similarity (higher = more diverse viewpoints)."""
    n = image_embeds.shape[0]
    if n <= 1:
        return 0.0
    sim = (image_embeds @ image_embeds.T).float().cpu().numpy()
    off_diag = sim[~np.eye(n, dtype=bool)]
    return float(1.0 - np.mean(off_diag))


@torch.no_grad()
def rank_frames_clip_diversity(
    clip_bundle: Dict[str, Any],
    image_embeds: torch.Tensor,
    questions: List[str],
    max_top_k: int,
    diversity_weight: float = 0.0,
) -> List[List[int]]:
    """
    Vectorized CLIP retrieval. Always ranks frames (even when num_frames <= max_top_k)
    so Top-8 and Top-16 never fall back to unranked prefix slicing.
    Set `diversity_weight > 0` (e.g., 0.25) to penalize redundant visual frames.
    """
    num_frames = image_embeds.shape[0]
    if num_frames == 0:
        return [[] for _ in questions]

    processor = clip_bundle["processor"]
    model = clip_bundle["model"]
    device = clip_bundle["device"]

    text_inputs = processor(
        text=questions, return_tensors="pt", padding=True, truncation=True
    ).to(device)
    text_embeds = _unwrap_clip_features(model.get_text_features(**text_inputs))
    text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)

    k = min(max_top_k, num_frames)
    scores = text_embeds @ image_embeds.T

    if diversity_weight <= 0.0:
        return torch.topk(scores, k=k, dim=-1).indices.cpu().tolist()

    rel_np = scores.float().cpu().numpy()
    sim_np = (image_embeds @ image_embeds.T).float().cpu().numpy()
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
    return ranked


def load_small_vlm(
    model_id: str = "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
) -> Dict[str, Any]:
    """
    Loads HuggingFaceTB/SmolVLM2-2.2B-Instruct in FP16 (~4.4 GB VRAM) with
    `do_image_splitting=False` so each keyframe uses 1 visual tile (64 tokens),
    allowing up to Top-32 frames to run safely inside a 6 GB GTX 980 Ti.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    # Use "eager" on older GPUs (e.g., Maxwell GTX 980 Ti) and "sdpa" on Ampere+ (A100/L4/3090)
    is_ampere_plus = (
        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    )
    qwen_attn = "sdpa" if is_ampere_plus else "eager"

    match model_id:
        case "HuggingFaceTB/SmolVLM2-2.2B-Instruct":
            # Disable multi-crop image splitting so 32 frames stay well within 6 GB VRAM
            processor = AutoProcessor.from_pretrained(
                model_id, do_image_splitting=False
            )

            # Eager attention + FP16 ensures compatibility with Maxwell GPUs (GTX 980 Ti)
            model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                dtype=dtype,
                attn_implementation="eager",
            ).to(device)

        case (
            "Qwen/Qwen3-VL-4B-Instruct"
            | "Qwen/Qwen3-VL-2B-Instruct"
            | "rayruiyang/VST-3B-SFT"
            | "Qwen/Qwen2.5-VL-7B-Instruct"
            | _
        ):
            # Cap per-frame resolution so 32 frames fit comfortably in VRAM and run fast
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
        "model": model,
        "processor": processor,
        "device": device,
        "dtype": dtype,
    }


@torch.no_grad()
def ask_vlm(
    vlm_bundle: Dict[str, Any],
    keyframes: List[Dict[str, Any]],
    question: str,
    options: Optional[List[str]] = None,
) -> str:
    """
    Passes chronological keyframes natively to SmolVLM2 via chat-template
    <image> placeholders and returns only the newly generated answer string.
    """
    if not keyframes:
        return ""

    frames = [item["frame"] for item in keyframes]
    timestamps = ", ".join(f"{item['timestamp']}s" for item in keyframes)

    if options:
        choices_str = " ".join(options)
        query_text = (
            f"Chronological video frames at timestamps [{timestamps}].\n"
            f"Question: {question}\n"
            f"Options: {choices_str}\n"
            "Reply with only the option letter (A, B, C, or D)."
        )
    else:
        query_text = (
            f"Chronological video frames at timestamps [{timestamps}].\n"
            f"Question: {question}\n"
            "Reply with only a single number."
        )

    # SmolVLM2 requires one {"type": "image"} entry per frame in the chat message
    content = [{"type": "image"} for _ in frames]
    content.append({"type": "text", "text": query_text})
    messages = [{"role": "user", "content": content}]

    processor = vlm_bundle["processor"]
    model = vlm_bundle["model"]
    device = vlm_bundle["device"]
    dtype = vlm_bundle["dtype"]

    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt, images=frames, return_tensors="pt")
    inputs = {
        key: (
            val.to(device, dtype=dtype) if val.is_floating_point() else val.to(device)
        )
        for key, val in inputs.items()
    }

    prompt_len = inputs["input_ids"].shape[1]
    output_ids = model.generate(**inputs, max_new_tokens=12, do_sample=False)
    return processor.decode(
        output_ids[0, prompt_len:], skip_special_tokens=True
    ).strip()


# =====================================================================
# 4. ACCURACY EVALUATION AGAINST GROUND TRUTH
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
# 5. VIDEO STREAMING FROM HUGGING FACE ARCHIVES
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
# 6. MAIN TWO-STAGE EVALUATION PIPELINE
# =====================================================================
def main(
    config: str = "debiased",
    max_videos: Optional[int] = 5,
    max_kfs_frames: Optional[int] = None,
    top_k_values: Sequence[int] = (8, 16, 32),
    clip_batch_size: int = 32,
    video_cache_dir: str = os.environ.get("VSI_CACHE_DIR", "./vsi_videos"),
) -> None:
    """
    Evaluates all swappable KFS methods on VSI-Bench (up to `max_videos`) using:
      Stage 1: Question-agnostic KFS extraction + intrinsic quality metrics
      Stage 2: Batched CLIP embedding + Top-K retrieval + SmolVLM2 scoring
    """
    top_k_list = sorted(set(top_k_values))
    max_top_k = max(top_k_list)

    # 1. Load VSI-Bench questions and group them by scene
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

    VLM_MODEL = "Qwen/Qwen3-VL-4B-Instruct"

    # 2. Load CLIP retriever (~350 MB VRAM) and SmolVLM2-2.2B (~4.4 GB VRAM) once on GPU
    clip_bundle = load_clip_filter("openai/clip-vit-base-patch32")
    vlm_bundle = load_small_vlm(VLM_MODEL)

    # 3. Define the swappable KFS methods to benchmark (including Uniform baseline)
    kfs_methods = [
        UniformSamplingMethod(step=60),
        FourierMethod(threshold=0.55, blur_thresh=15.0),
        PixelIntensityMethod(threshold=70.0),
        ColorHistogramMethod(threshold=0.70, grid_size=(2, 2)),
        LocalDescriptorMethod(threshold=0.96, n_features=250),
        LucasKanadeOpticalFlowMethod(
            threshold=120.0, max_corners=150, min_survival_ratio=0.50
        ),
        FarnebackOpticalFlowMethod(threshold=65.0, grid_size=(160, 120)),
        EgoMotionAndCascadeKFS(
            flow_trigger_thresh=45,
            static_sad_thresh=20,
            blur_thresh=15.0,
            orb_thresh=0.90,
        ),
        # QuaternionFourierFusionMethod(threshold=0.52, blur_thresh=15.0, adaptive=True),
    ]

    # 4. Stream through VSI-Bench scenes and evaluate every KFS method
    stats = defaultdict(
        lambda: {
            "acc_by_k": defaultdict(list),
            "selected_frames": [],
            "compression_ratio": [],
            "avg_sharpness": [],
            "max_gap_sec": [],
            "diversity": [],
            "latency_ms": [],
        }
    )

    for vid_idx, (scene_name, video_path) in enumerate(
        iter_vsi_videos(
            target_scenes=selected_scenes, cache_dir=video_cache_dir, cleanup=False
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
            # Stage 1: Extract keyframes once per video (question-agnostic)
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
            stats[method.name]["max_gap_sec"].append(kfs_metrics["max_gap_sec"])
            stats[method.name]["latency_ms"].append(kfs_metrics["latency_ms_per_frame"])

            image_embeds = encode_keyframes_clip(
                clip_bundle=clip_bundle,
                sampled_video=sampled_video,
                batch_size=clip_batch_size,
            )
            stats[method.name]["diversity"].append(compute_clip_diversity(image_embeds))

            ranked_indices_per_q = rank_frames_clip_diversity(
                clip_bundle=clip_bundle,
                image_embeds=image_embeds,
                questions=question_texts,
                max_top_k=max_top_k,
                diversity_weight=0.00,  # Set e.g. 0.25 for MMR diversity
            )

            # Stage 2: Slice top-K frames per question (sorted chronologically) with subset cache
            vlm_cache = {}
            for k in top_k_list:
                for q, ranked_indices in zip(scene_questions, ranked_indices_per_q):
                    chosen_indices = tuple(sorted(ranked_indices[:k]))
                    cache_key = (q["id"], chosen_indices)

                    if cache_key in vlm_cache:
                        vlm_answer = vlm_cache[cache_key]
                    else:
                        top_frames = [sampled_video[i] for i in chosen_indices]
                        vlm_answer = ask_vlm(
                            vlm_bundle=vlm_bundle,
                            keyframes=top_frames,
                            question=q["question"],
                            options=q["options"],
                        )
                        vlm_cache[cache_key] = vlm_answer

                    acc = evaluate_accuracy(
                        prediction=vlm_answer,
                        ground_truth=q["ground_truth"],
                        options=q["options"],
                    )
                    stats[method.name]["acc_by_k"][k].append(acc)

            del image_embeds
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # 5. Print comprehensive comparison table (Intrinsic KFS + Per-Top-K VLM Accuracies)
    k_headers = " | ".join(f"{f'Top-{k} Acc':>10}" for k in top_k_list)
    header = (
        f"{'KFS Method':<32} | {'Avg KFs':>7} | {'Keep %':>6} | "
        f"{'Sharpness':>9} | {'ms/frame':>8} | {k_headers}"
    )
    table_width = len(header)

    print("\n" + "=" * table_width)
    print(
        f"VSI-BENCH ({config.upper()}) TWO-STAGE SUMMARY — "
        f"{len(selected_scenes)} VIDEOS (CLIP Top-{top_k_list} -> {VLM_MODEL})"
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

    # 6. Print Pearson correlation between Stage 1 metrics and Top-K VQA accuracy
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


if __name__ == "__main__":
    main(
        config="debiased",
        max_videos=5,
        max_kfs_frames=None,
        top_k_values=(8, 16, 32),
    )
