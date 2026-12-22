"""Dataset adapters and scorers shared by every pipeline.

Only this file knows how a dataset is laid out on disk or on the Hub.  It
produces ``Record`` objects and video iterators; nothing here loads a model.
"""

from dataclasses import dataclass
import csv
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

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
VSI_CONFIGS = {
    "debiased": "test_debiased.parquet",
    "unbiased": "test_debiased.parquet",
    "pruned": "test_pruned.parquet",
    "full": "test.jsonl",
}
VSI_ARCHIVES = ("arkitscenes.zip", "scannet.zip", "scannetpp.zip")


@dataclass
class Record:
    """One question about one video, in the same shape for all datasets."""

    id: str
    dataset: str
    scene_name: str
    question_type: str
    question: str
    options: list | None
    ground_truth: str
    extra_answers: list
    gt_window: tuple | None
    task_type: str


class RecordList(list):
    """A list of records that also carries its dataset-specific video iterator."""

    def __init__(self, records, video_iterator):
        super().__init__(records)
        self.video_iterator = video_iterator


def _natural_key(path):
    """Sort frame files by their numeric parts rather than lexicographically."""
    return [
        int(token) if token.isdigit() else token.lower()
        for token in re.split(r"(\d+)", path.name)
    ]


def iter_video_frames(video_source, default_fps=2.0):
    """Yield ``(frame_idx, timestamp_sec, frame_bgr)`` for many source types.

    Accepts an ``.mp4`` path, a folder of images, or a list of PIL images.
    Videos use their real fps; folders and image lists use ``default_fps``.
    """
    if isinstance(video_source, (list, tuple)):
        for idx, pil_img in enumerate(video_source):
            rgb = np.array(pil_img.convert("RGB"))
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            yield idx, round(idx / default_fps, 2), bgr
        return

    path = Path(video_source)
    if path.is_dir():
        images = sorted(
            [p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES],
            key=_natural_key,
        )
        for idx, image_path in enumerate(images):
            bgr = cv2.imread(str(image_path))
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
            ok, frame_bgr = cap.read()
            if not ok:
                break
            yield idx, round(idx / fps, 2), frame_bgr
            idx += 1
    finally:
        cap.release()


# ---------------------------------------------------------------------------
# VSI-Bench
# ---------------------------------------------------------------------------
def _load_vsi(config="debiased", split="test", cache_dir=None, cleanup=False):
    if config not in VSI_CONFIGS:
        raise ValueError(f"Unknown VSI config '{config}'. Choose {list(VSI_CONFIGS)}")
    filename = VSI_CONFIGS[config]
    local_file = hf_hub_download(
        repo_id="nyu-visionx/VSI-Bench",
        repo_type="dataset",
        filename=filename,
    )
    builder = "parquet" if filename.endswith(".parquet") else "json"
    rows = load_dataset(builder, data_files={split: local_file}, split=split)

    records = []
    for row in rows:
        options = list(row["options"]) if row.get("options") else None
        records.append(
            Record(
                id=str(row["id"]),
                dataset="vsi",
                scene_name=str(row["scene_name"]),
                question_type=str(row.get("question_type", "unknown")),
                question=str(row["question"]),
                options=options,
                ground_truth=str(row["ground_truth"]).strip(),
                extra_answers=[],
                gt_window=None,
                task_type="mc" if options else "numerical",
            )
        )

    cache_root = cache_dir or os.environ.get("VSI_CACHE_DIR", "./vsi_videos")

    def iter_videos(target_scenes=None):
        remaining = set(target_scenes) if target_scenes is not None else None
        base_dir = Path(cache_root)
        base_dir.mkdir(parents=True, exist_ok=True)
        for zip_name in VSI_ARCHIVES:
            if remaining is not None and not remaining:
                break
            local_zip = hf_hub_download(
                repo_id="nyu-visionx/VSI-Bench",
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
                        extracted = zf.extract(member, path=extract_dir)
                        if remaining is not None:
                            remaining.remove(scene_name)
                        yield scene_name, extracted
            finally:
                if cleanup:
                    shutil.rmtree(extract_dir, ignore_errors=True)
                    Path(local_zip).unlink(missing_ok=True)

    return records, iter_videos


# ---------------------------------------------------------------------------
# OpenEQA
# ---------------------------------------------------------------------------
def _load_openeqa(
    annotations_path=None,
    frames_dir=None,
    hf_repo="IffYuan/open-eqa",
    split="train",
):
    if annotations_path is not None:
        with open(annotations_path, "r", encoding="utf-8") as handle:
            raw_items = json.load(handle)
        records = []
        for idx, row in enumerate(raw_items):
            records.append(
                Record(
                    id=str(row.get("question_id", idx)),
                    dataset="open-eqa",
                    scene_name=str(row["episode_history"]),
                    question_type=str(row.get("category", "unknown")),
                    question=str(row["question"]),
                    options=None,
                    ground_truth=str(row["answer"]).strip(),
                    extra_answers=[str(a).strip() for a in row.get("extra_answers", [])],
                    gt_window=None,
                    task_type="open_qa",
                )
            )
        root = Path(
            frames_dir or os.environ.get("OPENEQA_FRAMES_DIR", "./data/frames")
        )

        def iter_videos(target_scenes=None):
            scenes = sorted(
                set(target_scenes)
                if target_scenes is not None
                else {r.scene_name for r in records}
            )
            for episode in scenes:
                ep_dir = root / episode
                ep_mp4 = root / f"{episode}.mp4"
                if ep_dir.is_dir():
                    yield episode, str(ep_dir)
                elif ep_mp4.is_file():
                    yield episode, str(ep_mp4)

        return records, iter_videos

    rows = load_dataset(hf_repo, split=split)
    records = []
    scene_to_row = {}
    for idx, row in enumerate(rows):
        episode = str(row["episode_history"])
        scene_to_row.setdefault(episode, idx)
        records.append(
            Record(
                id=str(row.get("question_id", idx)),
                dataset="open-eqa",
                scene_name=episode,
                question_type=str(row.get("category", "unknown")),
                question=str(row["question"]),
                options=None,
                ground_truth=str(row["answer"]).strip(),
                extra_answers=[
                    str(a).strip() for a in (row.get("extra_answers") or [])
                ],
                gt_window=None,
                task_type="open_qa",
            )
        )

    def iter_videos(target_scenes=None):
        scenes = sorted(
            set(target_scenes)
            if target_scenes is not None
            else set(scene_to_row)
        )
        for episode in scenes:
            if episode in scene_to_row:
                yield episode, rows[scene_to_row[episode]]["videos"]

    return records, iter_videos


# ---------------------------------------------------------------------------
# Ego4D NLQ
# ---------------------------------------------------------------------------
def _load_ego4d_nlq(annotations_path=None, clips_dir=None, split=None):
    ann_path = annotations_path or os.environ.get(
        "EGO4D_NLQ_JSON", "./data/nlq_val_v2.json"
    )
    clip_root = Path(
        clips_dir or os.environ.get("EGO4D_CLIPS_DIR", "./data/ego4d_clips")
    )
    with open(ann_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    records = []
    counter = 0
    for video in data.get("videos", []):
        for clip in video.get("clips", []):
            clip_uid = str(clip["clip_uid"])
            for ann in clip.get("annotations", []):
                ann_uid = str(ann.get("annotation_uid", ""))
                for query in ann.get("language_queries", []):
                    text = query.get("query")
                    if not text:
                        continue
                    start = float(query["clip_start_sec"])
                    end = float(query["clip_end_sec"])
                    records.append(
                        Record(
                            id=f"{clip_uid}_{ann_uid}_{counter}",
                            dataset="ego4d_nlq",
                            scene_name=clip_uid,
                            question_type=str(query.get("template") or "nlq"),
                            question=str(text).strip(),
                            options=None,
                            ground_truth=f"{start:.2f}-{end:.2f}s",
                            extra_answers=[],
                            gt_window=(start, end),
                            task_type="temporal_grounding",
                        )
                    )
                    counter += 1

    def iter_videos(target_scenes=None):
        scenes = sorted(
            set(target_scenes)
            if target_scenes is not None
            else {r.scene_name for r in records}
        )
        for clip_uid in scenes:
            clip_path = clip_root / f"{clip_uid}.mp4"
            if clip_path.is_file():
                yield clip_uid, str(clip_path)

    return records, iter_videos


# ---------------------------------------------------------------------------
# Generic local adapters (HD-EPIC, Castle, and any new JSON/CSV dataset)
# ---------------------------------------------------------------------------
def _read_rows(path):
    """Read JSON, JSONL or CSV annotations into a list of dictionaries."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        with open(path, newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
    if path.suffix.lower() == ".jsonl":
        with open(path, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    with open(path, encoding="utf-8") as handle:
        rows = json.load(handle)
    return rows if isinstance(rows, list) else rows.get("data", rows.get("questions", []))


def _load_generic(dataset_name, cfg):
    """Build a dataset from a ``field_map`` dict until a native loader exists."""
    cfg = {key: value for key, value in cfg.items() if key != "split"}
    ann_path = cfg["annotation_path"]
    field_map = cfg.get("field_map", {})
    video_root = Path(cfg.get("video_root", "."))
    task_map = cfg.get("task_map", {})
    rows = _read_rows(ann_path)

    def value(row, key, default=""):
        return row.get(field_map.get(key, key), default)

    records = []
    for idx, row in enumerate(rows):
        qtype = str(value(row, "question_type", "unknown"))
        task = task_map.get(qtype, cfg.get("task_type", "open_qa"))
        options = value(row, "options", None)
        if isinstance(options, str):
            options = [part.strip() for part in options.split("|") if part.strip()]
        gt_window = value(row, "gt_window", None)
        if isinstance(gt_window, str):
            parts = [float(p) for p in re.findall(r"[-+]?\d*\.?\d+", gt_window)]
            gt_window = (parts[0], parts[1]) if len(parts) >= 2 else None
        extra = value(row, "extra_answers", [])
        if isinstance(extra, str):
            extra = [part.strip() for part in extra.split("|") if part.strip()]
        scene = str(
            value(row, "video_id", value(row, "scene_name", "unknown"))
        )
        records.append(
            Record(
                id=str(value(row, "id", idx)),
                dataset=dataset_name,
                scene_name=scene,
                question_type=qtype,
                question=str(value(row, "question")),
                options=list(options) if options else None,
                ground_truth=str(value(row, "answer", "")).strip(),
                extra_answers=[str(a) for a in extra],
                gt_window=gt_window,
                task_type=task,
            )
        )

    def iter_videos(target_scenes=None):
        scenes = sorted(
            set(target_scenes)
            if target_scenes is not None
            else {r.scene_name for r in records}
        )
        for scene in scenes:
            candidates = [
                video_root / f"{scene}{ext}" for ext in (".mp4", ".mkv", ".avi")
            ]
            candidates.append(video_root / scene)
            for candidate in candidates:
                if candidate.is_file() or candidate.is_dir():
                    yield scene, str(candidate)
                    break

    return records, iter_videos


ADAPTERS = {
    "vsi": lambda cfg: _load_vsi(**cfg),
    "openeqa": lambda cfg: _load_openeqa(**cfg),
    "ego4d_nlq": lambda cfg: _load_ego4d_nlq(**cfg),
    "hd_epic": lambda cfg: _load_generic("hd_epic", cfg),
    "castle": lambda cfg: _load_generic("castle", cfg),
}


def load_records(dataset_name="vsi", config=None, split=None):
    """Return all ``Record`` objects for a dataset.

    ``config`` is a plain dict of adapter options.  The video iterator is
    attached to the returned ``RecordList`` as ``records.video_iterator`` so
    callers can use one object for both questions and videos.
    """
    name = dataset_name.lower().strip().replace("-", "").replace("_", "")
    key = {
        "vsibench": "vsi",
        "openeqa": "openeqa",
        "ego4dnlq": "ego4d_nlq",
        "hdepic": "hd_epic",
        "castle": "castle",
    }.get(name, dataset_name.lower().strip())
    if key not in ADAPTERS:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Choose {list(ADAPTERS)}")
    config = dict(config or {})
    if split is not None:
        config["split"] = split
    records, video_iterator = ADAPTERS[key](config)
    return RecordList(records, video_iterator)


def iter_videos(dataset_name=None, records=None, target_scenes=None):
    """Yield ``(scene_name, video_source)`` from a loaded record list.

    Both ``iter_videos(records, target_scenes=...)`` and the documented
    ``iter_videos(dataset, records, target_scenes)`` form are accepted.
    """
    if records is None:
        records = dataset_name
    if not hasattr(records, "video_iterator"):
        raise ValueError("records must come from load_records()")
    yield from records.video_iterator(target_scenes=target_scenes)


def validate(dataset_name="vsi", config=None, split=None, max_videos=None, records=None):
    """Preflight: check annotations and video paths before loading any model.

    Returns ``(ok, issues)``.  Missing files become readable messages, never a
    traceback halfway through a GPU run.  Synthetic ``records`` may be passed
    directly by tests that do not need a Hub download.
    """
    if records is None:
        try:
            records = load_records(dataset_name, config, split)
        except Exception as exc:
            return False, [f"cannot load dataset: {exc}"]

    issues = []
    if not records:
        issues.append("no questions were loaded")
    for record in records:
        if not record.id or not record.question or not record.scene_name:
            issues.append(f"schema error in record {record.id!r}")
            break
        if record.task_type not in {
            "mc",
            "numerical",
            "open_qa",
            "temporal_grounding",
        }:
            issues.append(f"unknown task_type {record.task_type!r}")
            break
    scenes = sorted({r.scene_name for r in records})
    if max_videos is not None:
        scenes = scenes[:max_videos]
    if not hasattr(records, "video_iterator"):
        issues.append(
            "records have no video_iterator; pass records from load_records()"
        )
        return False, issues
    found = set()
    for scene, source in iter_videos(records=records, target_scenes=set(scenes)):
        if isinstance(source, (list, tuple)):
            exists = len(source) > 0
        else:
            exists = Path(source).is_file() or Path(source).is_dir()
        if exists:
            found.add(scene)
    missing = [scene for scene in scenes if scene not in found]
    if missing:
        issues.append(f"{len(missing)} video(s) missing, e.g. {missing[:3]}")
    return not issues, issues


def validate_dataset(dataset_name="vsi", config=None, split=None, max_videos=None):
    """Alias used by the requirements; delegates to :func:`validate`."""
    return validate(dataset_name, config, split, max_videos)


# ---------------------------------------------------------------------------
# Scorers
# ---------------------------------------------------------------------------
def score_multiple_choice(prediction, ground_truth, options):
    """MC scoring: accept a letter or the text of the chosen option."""
    pred = prediction.strip().lower()
    gt = ground_truth.strip().lower()
    letter = re.search(r"\b([a-d])\b", pred)
    if letter and letter.group(1) == gt:
        return 1.0
    for option in options or []:
        opt = str(option).lower().strip()
        is_gt = opt.startswith(f"{gt}.") or opt.startswith(f"({gt})")
        if is_gt:
            body = re.sub(r"^\(?[a-d]\)?\.?\s*", "", opt)
            if body and body in pred:
                return 1.0
    return 1.0 if pred == gt else 0.0


def score_numerical_mra(prediction, ground_truth):
    """VSI numerical score: mean relative accuracy at 10 tolerance levels."""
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


def score_token_f1(prediction, ground_truths):
    """Best token-F1 against any reference answer."""
    pred_tokens = set(re.findall(r"\w+", prediction.lower()))
    if not pred_tokens:
        return 0.0
    best = 0.0
    for gt in ground_truths:
        gt_tokens = set(re.findall(r"\w+", gt.lower()))
        if not gt_tokens:
            continue
        overlap = len(pred_tokens & gt_tokens)
        if overlap:
            precision = overlap / len(pred_tokens)
            recall = overlap / len(gt_tokens)
            best = max(best, 2 * precision * recall / (precision + recall))
    return float(best)


def score_openeqa_llm_match(question, prediction, ground_truths, judge_bundle):
    """OpenEQA LLM-Match using the answer VLM in text-only mode."""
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
    try:
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt_text}]}]
        prompt = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(text=prompt, return_tensors="pt").to(device)
        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            output_ids = model.generate(**inputs, max_new_tokens=4, do_sample=False)
        reply = processor.decode(
            output_ids[0, prompt_len:], skip_special_tokens=True
        ).strip()
        match = re.search(r"[1-5]", reply)
        if match:
            return (int(match.group(0)) - 1) / 4.0
    except Exception:
        pass
    return score_token_f1(prediction, ground_truths)


def score_temporal_hit(selected_frames, gt_window, margin_sec=1.0):
    """Ego4D NLQ Temporal Hit@K: any selected timestamp inside the window."""
    if not selected_frames or gt_window is None:
        return 0.0
    start, end = gt_window
    for item in selected_frames:
        timestamp = (
            item["timestamp"]
            if isinstance(item, dict)
            else getattr(item, "timestamp", None)
        )
        if timestamp is None:
            continue
        if start - margin_sec <= timestamp <= end + margin_sec:
            return 1.0
    return 0.0


def evaluate_record(record, prediction="", selected_frames=None, judge_bundle=None):
    """Dispatch to the scorer for the record's task type."""
    if record.task_type == "temporal_grounding":
        return score_temporal_hit(selected_frames, record.gt_window)
    pred = prediction.strip().lower()
    gt = record.ground_truth.strip().lower()
    if record.task_type == "mc":
        return score_multiple_choice(pred, gt, record.options)
    if record.task_type == "numerical":
        return score_numerical_mra(pred, gt)
    if record.task_type == "open_qa":
        gts = [record.ground_truth] + list(record.extra_answers)
        if judge_bundle is not None:
            return score_openeqa_llm_match(record.question, prediction, gts, judge_bundle)
        return score_token_f1(prediction, gts)
    raise ValueError(f"Unknown task_type: {record.task_type}")