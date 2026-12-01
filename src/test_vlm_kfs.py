from collections import defaultdict
from pathlib import Path
import re
import shutil
import time
import zipfile

import cv2
from datasets import load_dataset
from huggingface_hub import hf_hub_download
import numpy as np
from PIL import Image
import torch
from transformers import (
    AutoModelForImageTextToText,
    AutoModelForMultimodalLM,
    AutoProcessor,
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
# 1. LOAD VSI-BENCH DATASET
# =====================================================================
def load_vsi_bench(config="debiased", split="test"):
    """Loads VSI-Bench annotations from Hugging Face."""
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

    records = []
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
    video_path,
    kfs_method,
    max_frames=None,
    frame_size=(384, 288),
):
    """
    Runs any swappable `kfs_method` on `video_path` without seeing the question.

    Returns:
        sampled_video: [{"frame": PIL.Image, "timestamp": float, "sharpness": float}, ...]
        metrics:       Intrinsic KFS stats dict.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video file: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    sampled_video = []
    sharpness_scores = []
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
                    "sharpness": sharpness,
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
# 3. LOAD VLM (USED FOR BOTH PER-FRAME YES/NO RANKING AND VQA)
# =====================================================================
def load_vlm(model_id="Qwen/Qwen3-VL-4B-Instruct"):
    """Loads a single VLM used for both per-frame Yes/No scoring and VQA."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    # Use "eager" on older GPUs (e.g. Maxwell GTX 980 Ti) and "sdpa" on Ampere+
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


@torch.no_grad()
def rank_frames_with_yes_no(
    vlm_bundle,
    sampled_video,
    questions,
    max_top_k,
    batch_size=16,
    score_size=(256, 192),
):
    """
    Per-frame Yes/No logit selector (no windows, no text generation):
    Scores each individual keyframe by P("Yes" | frame, question) using a
    batched single-token forward pass and returns the top-`max_top_k` frame indices.
    """
    num_frames = len(sampled_video)
    if num_frames == 0:
        return [[] for _ in questions]
    if num_frames <= max_top_k:
        return [list(range(num_frames)) for _ in questions]

    processor = vlm_bundle["processor"]
    model = vlm_bundle["model"]
    device = vlm_bundle["device"]
    dtype = vlm_bundle["dtype"]

    yes_ids, no_ids = _get_yes_no_token_ids(processor.tokenizer)

    # Resize frames once per video for fast batched relevance scoring
    small_frames = [
        item["frame"].resize(score_size, Image.BILINEAR) for item in sampled_video
    ]

    # Ensure left-padding so logits[:, -1] is always the last prompt token
    orig_padding_side = getattr(processor.tokenizer, "padding_side", "right")
    processor.tokenizer.padding_side = "left"

    ranked_per_question = []
    try:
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
            single_prompt = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            frame_scores = []
            for start in range(0, num_frames, batch_size):
                batch_imgs = small_frames[start : start + batch_size]
                batch_prompts = [single_prompt] * len(batch_imgs)
                nested_imgs = [[img] for img in batch_imgs]

                inputs = processor(
                    text=batch_prompts,
                    images=nested_imgs,
                    padding=True,
                    return_tensors="pt",
                )
                inputs = {
                    k: (
                        v.to(device, dtype=dtype)
                        if v.is_floating_point()
                        else v.to(device)
                    )
                    for k, v in inputs.items()
                }

                # Single forward pass -> read next-token Yes vs No probability
                next_logits = model(**inputs).logits[:, -1, :].float()
                yes_logit = torch.logsumexp(next_logits[:, yes_ids], dim=-1)
                no_logit = torch.logsumexp(next_logits[:, no_ids], dim=-1)

                probs = torch.softmax(
                    torch.stack([yes_logit, no_logit], dim=-1), dim=-1
                )[:, 0]
                frame_scores.extend(probs.cpu().tolist())

            top_indices = (
                torch.topk(torch.tensor(frame_scores), k=max_top_k)
                .indices.cpu()
                .tolist()
            )
            ranked_per_question.append(top_indices)
    finally:
        processor.tokenizer.padding_side = orig_padding_side

    return ranked_per_question


@torch.no_grad()
def ask_vlm(vlm_bundle, keyframes, question, options=None):
    """
    Passes chronological keyframes natively to the VLM via chat-template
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
    output_ids = model.generate(**inputs, max_new_tokens=12, do_sample=False)
    return processor.decode(
        output_ids[0, prompt_len:], skip_special_tokens=True
    ).strip()


# =====================================================================
# 4. ACCURACY EVALUATION AGAINST GROUND TRUTH
# =====================================================================
def _score_multiple_choice(prediction, ground_truth, options):
    """Scores multiple-choice questions (1.0 if correct, 0.0 otherwise)."""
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


def _score_numerical_mra(prediction, ground_truth):
    """Scores numerical questions using VSI-Bench Mean Relative Accuracy (MRA)."""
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


def evaluate_accuracy(prediction, ground_truth, options=None):
    """Compares the VLM's answer against the VSI-Bench ground truth."""
    pred_clean = prediction.strip().lower()
    gt_clean = ground_truth.strip().lower()

    if options:
        return _score_multiple_choice(pred_clean, gt_clean, options)
    return _score_numerical_mra(pred_clean, gt_clean)


# =====================================================================
# 5. VIDEO STREAMING FROM HUGGING FACE ARCHIVES
# =====================================================================
def iter_vsi_videos(target_scenes=None, cache_dir="./vsi_videos", cleanup=True):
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
# 6. MAIN TWO-STAGE EVALUATION PIPELINE (STAGE 1 KFS + PER-FRAME YES/NO)
# =====================================================================
def main(
    config="debiased",
    max_videos=5,
    max_kfs_frames=None,
    top_k_values=(8, 16, 32),
    yes_no_batch_size=16,
    video_cache_dir="./vsi_videos",
):
    """
    Evaluates all swappable KFS methods on VSI-Bench using:
      Stage 1: Question-agnostic KFS extraction + intrinsic quality metrics
      Stage 2: Per-frame VLM Yes/No logit ranking + Top-K VLM VQA
    """
    top_k_list = sorted(set(top_k_values))
    max_top_k = max(top_k_list)

    # 1. Load VSI-Bench questions and group them by scene
    vsi_questions = load_vsi_bench(config=config, split="test")
    questions_by_scene = defaultdict(list)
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

    # 2. Load the VLM once (handles both per-frame Yes/No scoring and Stage 2 VQA)
    vlm_bundle = load_vlm(VLM_MODEL)

    # 3. Define the swappable KFS methods to benchmark (including Uniform baseline)
    kfs_methods = [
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
            stats[method.name]["latency_ms"].append(kfs_metrics["latency_ms_per_frame"])

            # Stage 2A: Score each individual keyframe with P("Yes" | frame, question)
            ranked_indices_per_q = rank_frames_with_yes_no(
                vlm_bundle=vlm_bundle,
                sampled_video=sampled_video,
                questions=question_texts,
                max_top_k=max_top_k,
                batch_size=yes_no_batch_size,
            )

            # Stage 2B: Slice top-K frames per question (sorted chronologically) and query VLM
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
        f"{len(selected_scenes)} VIDEOS (PER-FRAME YES/NO Top-{top_k_list} -> {VLM_MODEL})"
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


if __name__ == "__main__":
    main(
        config="debiased",
        max_videos=5,
        max_kfs_frames=None,
        top_k_values=(8, 16, 32),
        yes_no_batch_size=16,
    )
