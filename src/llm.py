"""Qwen-VL loader and VQA inference.

Loads the answer VLM once and provides ``ask_vlm()`` which takes chronologically
ordered keyframes plus a question and options, and returns the VLM's answer.
Supports 0-frame (blind VLM) inference for language-bias baselines.
"""

import hashlib
import os
import logging
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoProcessor

logger = logging.getLogger(__name__)

AutoModelForVision2Seq = getattr(transformers, "AutoModelForVision2Seq", None)

DEFAULT_VLM = "Qwen/Qwen3-VL-4B-Instruct"

# Controlled frame/pixel budgets.  Keep identical across all arms.
# On small GPUs, lower these via env; on A100 the defaults are safe.
MIN_PIXELS = int(os.environ.get("VLM_MIN_PIXELS", 256 * 28 * 28))
MAX_PIXELS = int(os.environ.get("VLM_MAX_PIXELS", 384 * 28 * 28))
# Default: no effective frame limit — let all selected Top-K frames reach the VLM.
MAX_ANSWER_FRAMES = int(os.environ.get("VLM_MAX_FRAMES", 128))

PROMPTS = {
    "mc": (
        "Chronological video frames at timestamps [{timestamps}].\n"
        "Question: {question}\n"
        "Options: {options}\n"
        "Reply with only the option letter."
    ),
    "numerical": (
        "Chronological video frames at timestamps [{timestamps}].\n"
        "Question: {question}\n"
        "Reply with only a single number."
    ),
    "open_qa": (
        "Chronological video frames at timestamps [{timestamps}].\n"
        "Question: {question}\n"
        "Reply concisely in one short phrase or sentence."
    ),
    "relevance": (
        "Question: {question}\n"
        "Does this image show visual evidence needed to answer the question? "
        "Reply with only Yes or No."
    ),
}

_MODELS = {}


def prompt_signature():
    """Stable hash of every prompt template in this file."""
    payload = "\n".join(f"{key}:{value}" for key, value in sorted(PROMPTS.items()))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_processor(model_id):
    """Load a processor with correct pixel budget.

    Qwen2/2.5/3-VL processors expect ``min_pixels`` and ``max_pixels`` as total
    pixel counts (e.g. ``256 * 28 * 28``), not square-rooted edge lengths.
    """
    try:
        return AutoProcessor.from_pretrained(
            model_id,
            min_pixels=MIN_PIXELS,
            max_pixels=MAX_PIXELS,
            trust_remote_code=True,
        )
    except Exception as exc:
        logger.warning(
            "Processor load with min/max_pixels failed (%s); retrying without bounds", exc
        )
        return AutoProcessor.from_pretrained(model_id, trust_remote_code=True)


def load_vlm(model_id=DEFAULT_VLM):
    """Load a vision-language model once per run and return a small bundle."""
    if model_id in _MODELS:
        return _MODELS[model_id]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    processor = load_processor(model_id)

    model_type = getattr(processor, "model_type", "") or ""
    eager = not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8
    candidates = []
    if "qwen2_vl" in model_type or "qwen2-2vl" in model_type:
        candidates.append(("Qwen2VLForConditionalGeneration", None))
    for name in (
        "Qwen2_5_VLForConditionalGeneration",
        "AutoModelForImageTextToText",
        "AutoModelForMultimodalLM",
        "AutoModelForVision2Seq",
        "AutoModelForCausalLM",
    ):
        factory = getattr(transformers, name, None)
        if factory is not None and factory not in (
            AutoModelForVision2Seq,
            AutoModelForCausalLM,
        ):
            candidates.append((name, factory))
    candidates.extend(
        [("AutoModelForVision2Seq", AutoModelForVision2Seq), ("AutoModelForCausalLM", AutoModelForCausalLM)]
    )

    errors = []
    seen = set()
    for name, factory in candidates:
        if name in seen:
            continue
        seen.add(name)
        if factory is None:
            factory = getattr(transformers, name, None)
        if factory is None:
            errors.append(f"{name}: unavailable in this Transformers version")
            continue
        kwargs = {"dtype": dtype, "trust_remote_code": True}
        if eager:
            kwargs["attn_implementation"] = "eager"
        try:
            model = factory.from_pretrained(model_id, **kwargs)
            break
        except Exception as exc:
            errors.append(f"{name}: {str(exc)[:200]}")
    else:
        raise RuntimeError(
            f"Could not load answer VLM '{model_id}'. Tried:\n  "
            + "\n  ".join(errors)
        )

    model = model.to(device)
    model.eval()
    bundle = {
        "model_id": model_id,
        "model": model,
        "processor": processor,
        "device": device,
        "dtype": dtype,
        "prompt_hash": prompt_signature(),
    }
    _MODELS[model_id] = bundle
    return bundle


def _option_letters(n_options: int) -> str:
    """Return option letters A..{n} for MCQ prompts."""
    return " ".join(chr(65 + i) for i in range(n_options))


def _build_query_text(
    frames,
    question,
    options=None,
    task_type="mc",
    frame_meta_text="",
    include_meta=False,
) -> str:
    """Build the VLM query text for one question.

    Args:
        frames: List of Frame objects (chronologically ordered).
        question: Question string.
        options: List of option strings (for MC).
        task_type: One of "mc", "numerical", "open_qa", "temporal_grounding".
        frame_meta_text: Multi-line per-frame metadata string.
        include_meta: Whether to include frame metadata in the prompt.
    """
    timestamps = ", ".join(f"{getattr(f, 'timestamp', 0.0)}s" for f in frames)

    meta_section = ""
    if include_meta and frame_meta_text:
        meta_section = (
            "Frame metadata (motion, sharpness, trigger score, stage reached):\n"
            f"{frame_meta_text}\n\n"
        )

    if task_type == "mc" and options:
        return (
            f"Chronological video frames at timestamps [{timestamps}].\n"
            f"{meta_section}"
            f"Question: {question}\n"
            f"Options: {_option_letters(len(options))}\n"
            "Reply with only the option letter."
        )
    if task_type == "numerical":
        return (
            f"Chronological video frames at timestamps [{timestamps}].\n"
            f"{meta_section}"
            f"Question: {question}\n"
            "Reply with only a single number."
        )
    return (
        f"Chronological video frames at timestamps [{timestamps}].\n"
        f"{meta_section}"
        f"Question: {question}\n"
        "Reply concisely in one short phrase or sentence."
    )


def ask_vlm(
    bundle,
    frames,
    question,
    options=None,
    task_type="mc",
    frame_meta_text="",
    include_meta=False,
    max_frames=None,
):
    """Ask the VLM using chronologically ordered key frames.

    ``frames`` is a list of objects with an ``image`` attribute (PIL.Image).
    They are expected to already be the Top-K selected frames (chronologically
    ordered).  If more than ``max_frames`` are supplied, only the first
    ``max_frames`` most-relevant frames are kept — no downsampling across the
    full range, so the VLM never sees frames outside the Top-K selection.

    Pass an empty ``frames`` list for 0-frame (blind VLM) inference.

    Args:
        bundle: VLM bundle from ``load_vlm()``.
        frames: List of Frame objects (chronologically ordered, Top-K selected).
        question: Question string.
        options: List of option strings (for MC).
        task_type: One of "mc", "numerical", "open_qa", "temporal_grounding".
        frame_meta_text: Multi-line per-frame metadata string.
        include_meta: Whether to include frame metadata in the prompt.
        max_frames: Max frames to feed VLM (default: no effective limit).
    """
    if frames:
        limit = max_frames or MAX_ANSWER_FRAMES
        if len(frames) > limit:
            frames = frames[:limit]  # keep the most relevant ones, not linspace

    query_text = _build_query_text(
        frames, question, options, task_type, frame_meta_text, include_meta
    )

    images = [f.image for f in frames] if frames else []
    content = [{"type": "image"} for _ in images]
    content.append({"type": "text", "text": query_text})
    messages = [{"role": "user", "content": content}]

    processor = bundle["processor"]
    model = bundle["model"]
    device = bundle["device"]
    dtype = bundle["dtype"]

    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=prompt, images=images if images else None, return_tensors="pt")
    inputs = {
        key: (
            value.to(device, dtype=dtype)
            if isinstance(value, torch.Tensor) and value.is_floating_point()
            else value.to(device) if isinstance(value, torch.Tensor) else value
        )
        for key, value in inputs.items()
    }
    prompt_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=12 if task_type != "open_qa" else 32, do_sample=False)
    return processor.decode(
        output_ids[0, prompt_len:], skip_special_tokens=True
    ).strip()