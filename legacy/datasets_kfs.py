import json
import os
from pathlib import Path
import re
import shutil
import zipfile

import cv2
from datasets import load_dataset
from huggingface_hub import hf_hub_download
import numpy as np
import torch


# =====================================================================
# 1. UNIFIED FRAME READER (WORKS FOR .MP4, FRAME FOLDERS, AND PIL LISTS)
# =====================================================================
def iter_video_frames(video_source, default_fps=2.0):
    """
    Yields `(frame_idx, timestamp_sec, frame_bgr)` from:
      - a path to an `.mp4` / video file (VSI-Bench, Ego4D)
      - a path to a folder of RGB image frames (OpenEQA local frames)
      - a list of PIL Images (OpenEQA Hugging Face mirror)
    """
    if isinstance(video_source, (list, tuple)):
        for idx, pil_img in enumerate(video_source):
            rgb = np.array(pil_img.convert("RGB"))
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            yield idx, round(idx / default_fps, 2), bgr
        return

    path = Path(video_source)
    if path.is_dir():
        exts = {".png", ".jpg", ".jpeg", ".webp"}
        img_files = sorted(
            [p for p in path.iterdir() if p.suffix.lower() in exts],
            key=lambda p: [
                int(tok) if tok.isdigit() else tok.lower()
                for tok in re.split(r"(\d+)", p.name)
            ],
        )
        for idx, img_path in enumerate(img_files):
            bgr = cv2.imread(str(img_path))
            if bgr is not None:
                yield idx, round(idx / default_fps, 2), bgr
        return

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video source: {video_source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx = 0
    try:
        while True:
            ret, frame_bgr = cap.read()
            if not ret:
                break
            yield idx, round(idx / fps, 2), frame_bgr
            idx += 1
    finally:
        cap.release()


# =====================================================================
# 2. VSI-BENCH ADAPTER
# =====================================================================
def _load_vsi(config="debiased", split="test", cache_dir=None, cleanup=False):
    repo_id = "nyu-visionx/VSI-Bench"
    config_files = {
        "debiased": "test_debiased.parquet",
        "unbiased": "test_debiased.parquet",
        "pruned": "test_pruned.parquet",
        "full": "test.jsonl",
    }
    if config not in config_files:
        raise ValueError(f"Unknown VSI config '{config}'. Choose: {list(config_files)}")

    filename = config_files[config]
    local_file = hf_hub_download(
        repo_id=repo_id, repo_type="dataset", filename=filename
    )
    builder = "parquet" if filename.endswith(".parquet") else "json"
    dataset = load_dataset(builder, data_files={split: local_file}, split=split)

    records = []
    for row in dataset:
        options = list(row["options"]) if row.get("options") else None
        records.append(
            {
                "id": str(row["id"]),
                "dataset": str(row["dataset"]),
                "scene_name": str(row["scene_name"]),
                "question_type": str(row.get("question_type", "unknown")),
                "question": str(row["question"]),
                "options": options,
                "ground_truth": str(row["ground_truth"]).strip(),
                "extra_answers": [],
                "gt_window": None,
                "task_type": "mc" if options else "numerical",
            }
        )

    cache_root = cache_dir or os.environ.get("VSI_CACHE_DIR", "./vsi_videos")

    def iter_videos(target_scenes=None):
        archives = ("arkitscenes.zip", "scannet.zip", "scannetpp.zip")
        remaining = set(target_scenes) if target_scenes is not None else None
        base_dir = Path(cache_root)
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
                    shutil.rmtree(extract_dir, ignore_errors=True)
                    Path(local_zip).unlink(missing_ok=True)

    return records, iter_videos


# =====================================================================
# 3. OPEN-EQA ADAPTER (LOCAL FRAMES OR HUGGING FACE MIRROR)
# =====================================================================
def _load_openeqa(
    annotations_path=None,
    frames_dir=None,
    hf_repo="IffYuan/open-eqa",
):
    """
    Supports two modes:
      1. Local official OpenEQA layout:
         `annotations_path="data/open-eqa-v0.json"`, `frames_dir="data/frames"`
         (each `episode_history` maps to `<frames_dir>/<episode_history>/` or `.mp4`)
      2. Hugging Face fallback (`annotations_path=None`):
         streams from `hf_repo` (default: `IffYuan/open-eqa`).
    """
    if annotations_path is not None:
        with open(annotations_path, "r") as f:
            raw_items = json.load(f)

        records = []
        for idx, row in enumerate(raw_items):
            ep = str(row["episode_history"])
            records.append(
                {
                    "id": str(row.get("question_id", idx)),
                    "dataset": "open-eqa",
                    "scene_name": ep,
                    "question_type": str(row.get("category", "unknown")),
                    "question": str(row["question"]),
                    "options": None,
                    "ground_truth": str(row["answer"]).strip(),
                    "extra_answers": [
                        str(a).strip() for a in row.get("extra_answers", [])
                    ],
                    "gt_window": None,
                    "task_type": "open_qa",
                }
            )

        root = Path(frames_dir or os.environ.get("OPENEQA_FRAMES_DIR", "./data/frames"))

        def iter_videos(target_scenes=None):
            scenes = sorted(
                set(target_scenes)
                if target_scenes is not None
                else {r["scene_name"] for r in records}
            )
            for ep in scenes:
                ep_dir = root / ep
                ep_mp4 = root / f"{ep}.mp4"
                if ep_dir.is_dir():
                    yield ep, str(ep_dir)
                elif ep_mp4.is_file():
                    yield ep, str(ep_mp4)
                else:
                    print(
                        f"[OpenEQA] Missing episode frames/video for '{ep}' in {root}, skipping."
                    )

        return records, iter_videos

    # Hugging Face mirror mode (keeps memory low by fetching episode images on demand)
    ds = load_dataset(hf_repo, split="train")
    records = []
    scene_to_row_idx = {}
    for idx, row in enumerate(ds):
        ep = str(row["episode_history"])
        scene_to_row_idx.setdefault(ep, idx)
        records.append(
            {
                "id": str(row.get("question_id", idx)),
                "dataset": "open-eqa",
                "scene_name": ep,
                "question_type": str(row.get("category", "unknown")),
                "question": str(row["question"]),
                "options": None,
                "ground_truth": str(row["answer"]).strip(),
                "extra_answers": [
                    str(a).strip() for a in (row.get("extra_answers") or [])
                ],
                "gt_window": None,
                "task_type": "open_qa",
            }
        )

    def iter_videos(target_scenes=None):
        scenes = sorted(
            set(target_scenes)
            if target_scenes is not None
            else set(scene_to_row_idx.keys())
        )
        for ep in scenes:
            row_idx = scene_to_row_idx.get(ep)
            if row_idx is not None:
                yield ep, ds[row_idx]["videos"]

    return records, iter_videos


# =====================================================================
# 4. EGO4D EPISODIC MEMORY (NLQ) ADAPTER
# =====================================================================
def _load_ego4d_nlq(annotations_path=None, clips_dir=None):
    """
    Loads Ego4D Episodic Memory Natural Language Queries (`nlq_val_v2.json`
    or `nlq_train_v2.json`) and yields local `<clips_dir>/<clip_uid>.mp4` clips.
    """
    ann_path = annotations_path or os.environ.get(
        "EGO4D_NLQ_JSON", "./data/nlq_val_v2.json"
    )
    clip_root = Path(
        clips_dir or os.environ.get("EGO4D_CLIPS_DIR", "./data/ego4d_clips")
    )

    with open(ann_path, "r") as f:
        data = json.load(f)

    records = []
    q_counter = 0
    for video in data.get("videos", []):
        for clip in video.get("clips", []):
            clip_uid = str(clip["clip_uid"])
            for ann in clip.get("annotations", []):
                ann_uid = str(ann.get("annotation_uid", ""))
                for lq in ann.get("language_queries", []):
                    query = lq.get("query")
                    if not query:
                        continue
                    start_s = float(lq["clip_start_sec"])
                    end_s = float(lq["clip_end_sec"])
                    records.append(
                        {
                            "id": f"{clip_uid}_{ann_uid}_{q_counter}",
                            "dataset": "ego4d_nlq",
                            "scene_name": clip_uid,
                            "question_type": str(lq.get("template") or "nlq"),
                            "question": str(query).strip(),
                            "options": None,
                            "ground_truth": f"{start_s:.2f}-{end_s:.2f}s",
                            "extra_answers": [],
                            "gt_window": (start_s, end_s),
                            "task_type": "temporal_grounding",
                        }
                    )
                    q_counter += 1

    def iter_videos(target_scenes=None):
        scenes = sorted(
            set(target_scenes)
            if target_scenes is not None
            else {r["scene_name"] for r in records}
        )
        for clip_uid in scenes:
            clip_path = clip_root / f"{clip_uid}.mp4"
            if clip_path.is_file():
                yield clip_uid, str(clip_path)
            else:
                print(f"[Ego4D-NLQ] Missing clip '{clip_path}', skipping.")

    return records, iter_videos


# =====================================================================
# 5. SINGLE ENTRY POINT
# =====================================================================
def load_benchmark(dataset_name="vsi", **kwargs):
    """
    Plug-and-play dataset loader.
    Supported `dataset_name`: "vsi", "openeqa", "ego4d_nlq".
    Returns: (records, iter_videos_fn)
    """
    name = dataset_name.lower().strip()
    if name in ("vsi", "vsi_bench", "vsi-bench"):
        return _load_vsi(**kwargs)
    if name in ("openeqa", "open-eqa", "open_eqa"):
        return _load_openeqa(**kwargs)
    if name in ("ego4d", "ego4d_nlq", "nlq", "episodic_memory"):
        return _load_ego4d_nlq(**kwargs)
    raise ValueError(
        f"Unknown dataset '{dataset_name}'. Choose: vsi, openeqa, ego4d_nlq"
    )


# =====================================================================
# 6. UNIFIED EVALUATION (MC, MRA, OPEN-EQA LLM-MATCH, EGO4D HIT@K)
# =====================================================================
def _score_multiple_choice(prediction, ground_truth, options):
    letter_match = re.search(r"\b([a-d])\b", prediction)
    if letter_match and letter_match.group(1) == ground_truth:
        return 1.0
    for option in options:
        opt_lower = option.lower().strip()
        is_gt = opt_lower.startswith(f"{ground_truth}.") or opt_lower.startswith(
            f"({ground_truth})"
        )
        if is_gt:
            body = re.sub(r"^\(?[a-d]\)?\.?\s*", "", opt_lower)
            if body and body in prediction:
                return 1.0
    return 1.0 if prediction == ground_truth else 0.0


def _score_numerical_mra(prediction, ground_truth):
    pred_match = re.search(r"[-+]?\d*\.?\d+", prediction)
    gt_match = re.search(r"[-+]?\d*\.?\d+", ground_truth)
    if not pred_match or not gt_match:
        return 1.0 if prediction == ground_truth else 0.0
    pred_val = float(pred_match.group(0))
    gt_val = float(gt_match.group(0))
    if gt_val == 0.0:
        return 1.0 if pred_val == 0.0 else 0.0
    rel_err = abs(pred_val - gt_val) / abs(gt_val)
    thresholds = np.linspace(0.50, 0.95, 10)
    return float(np.mean([1.0 if rel_err < (1.0 - t) else 0.0 for t in thresholds]))


def _score_token_f1(prediction, ground_truths):
    pred_toks = set(re.findall(r"\w+", prediction.lower()))
    if not pred_toks:
        return 0.0
    best_f1 = 0.0
    for gt in ground_truths:
        gt_toks = set(re.findall(r"\w+", gt.lower()))
        if not gt_toks:
            continue
        overlap = len(pred_toks & gt_toks)
        if overlap > 0:
            p = overlap / len(pred_toks)
            r = overlap / len(gt_toks)
            best_f1 = max(best_f1, 2 * p * r / (p + r))
    return float(best_f1)


@torch.no_grad()
def _score_openeqa_llm_match(question, prediction, ground_truths, judge_bundle):
    """
    Local OpenEQA LLM-Match using the already-loaded VLM in text-only mode.
    Rates answer correctness 1-5 and converts to (score - 1) / 4 in [0.0, 1.0].
    """
    gt_str = "; ".join(ground_truths)
    prompt_text = (
        "You are an evaluator grading an embodied QA answer on a 1 to 5 scale.\n"
        "1 = completely wrong, 3 = partially correct, 5 = fully correct.\n"
        f"Question: {question}\n"
        f"Reference answer(s): {gt_str}\n"
        f"Model answer: {prediction}\n"
        "Reply with ONLY a single integer from 1 to 5."
    )
    processor = judge_bundle["processor"]
    model = judge_bundle["model"]
    device = judge_bundle["device"]

    messages = [{"role": "user", "content": [{"type": "text", "text": prompt_text}]}]
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=prompt, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]
    out_ids = model.generate(**inputs, max_new_tokens=4, do_sample=False)
    reply = processor.decode(out_ids[0, prompt_len:], skip_special_tokens=True).strip()

    match = re.search(r"[1-5]", reply)
    if not match:
        return _score_token_f1(prediction, ground_truths)
    return (int(match.group(0)) - 1) / 4.0


def _score_temporal_hit(selected_frames, gt_window, margin_sec=1.0):
    """
    Ego4D-NLQ retrieval metric (Temporal Hit@K):
    Returns 1.0 if at least one selected keyframe timestamp falls inside
    [clip_start_sec - margin_sec, clip_end_sec + margin_sec], else 0.0.
    """
    if not selected_frames or gt_window is None:
        return 0.0
    start_s, end_s = gt_window
    for item in selected_frames:
        t = item["timestamp"]
        if (start_s - margin_sec) <= t <= (end_s + margin_sec):
            return 1.0
    return 0.0


def evaluate_record(record, prediction="", selected_frames=None, judge_bundle=None):
    """Unified evaluator dispatching on `record['task_type']`."""
    task = record["task_type"]
    if task == "temporal_grounding":
        return _score_temporal_hit(selected_frames, record["gt_window"])

    pred_clean = prediction.strip().lower()
    gt_clean = record["ground_truth"].strip().lower()

    if task == "mc":
        return _score_multiple_choice(pred_clean, gt_clean, record["options"])
    if task == "numerical":
        return _score_numerical_mra(pred_clean, gt_clean)
    if task == "open_qa":
        all_gts = [record["ground_truth"]] + record.get("extra_answers", [])
        if judge_bundle is not None:
            return _score_openeqa_llm_match(
                record["question"], prediction, all_gts, judge_bundle
            )
        return _score_token_f1(prediction, all_gts)

    raise ValueError(f"Unknown task_type: {task}")
