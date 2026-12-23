"""Qwen2-VL loader and VQA inference.

Loads the answer VLM once and provides ``ask_vlm()`` which takes chronologically
ordered keyframes plus a question and options, and returns the VLM's answer.
"""

import hashlib
import os
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoProcessor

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
        "Reply with only the option letter (A, B, C, or D)."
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
    """Load a processor, tolerating models that reject vision pixel bounds."""
    try:
        return AutoProcessor.from_pretrained(
            model_id,
            size={
                "longest_edge": int(MAX_PIXELS ** 0.5),
                "shortest_edge": int(MIN_PIXELS ** 0.5),
            },
            trust_remote_code=True,
        )
    except Exception:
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


def build_prompt(question, options=None, task_type="mc"):
    """Return the text prompt and token budget for one task type."""
    if task_type == "temporal_grounding":
        return "", 0
    if task_type == "mc" and options:
        return (
            f"Chronological video frames at timestamps [{{timestamps}}].\n"
            f"Question: {question}\n"
            f"Options: {' '.join(options)}\n"
            f"{PROMPTS['mc'].replace('{timestamps}', '{timestamps}').replace('{question}', '{question}').replace('{options}', '{options}')}",
            12,
        )
    if task_type == "numerical":
        return (
            f"Chronological video frames at timestamps [{{timestamps}}].\n"
            f"Question: {question}\n"
            f"{PROMPTS['numerical'].replace('{timestamps}', '{timestamps}').replace('{question}', '{question}')}",
            12,
        )
    return (
        f"Chronological video frames at timestamps [{{timestamps}}].\n"
        f"Question: {question}\n"
        f"{PROMPTS['open_qa'].replace('{timestamps}', '{timestamps}').replace('{question}', '{question}')}",
        32,
    )


def ask_vlm(bundle, frames, question, options=None, task_type="mc", max_frames=None):
    """Ask the VLM using chronologically ordered key frames.

    ``frames`` is a list of objects with an ``image`` attribute (PIL.Image).
    They are expected to already be the Top-K selected frames (chronologically
    ordered).  If more than ``max_frames`` are supplied, only the first
    ``max_frames`` most-relevant frames are kept — no downsampling across the
    full range, so the VLM never sees frames outside the Top-K selection.
    """
    if not frames:
        return ""
    limit = max_frames or MAX_ANSWER_FRAMES
    if len(frames) > limit:
        frames = frames[:limit]  # keep the most relevant ones, not linspace

    timestamps = ", ".join(f"{getattr(f, 'timestamp', 0.0)}s" for f in frames)

    if task_type == "mc" and options:
        query_text = (
            f"Chronological video frames at timestamps [{timestamps}].\n"
            f"Question: {question}\n"
            f"Options: {' '.join(options)}\n"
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

    images = [f.image for f in frames]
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
    inputs = processor(text=prompt, images=images, return_tensors="pt")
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
        output_ids = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
    return processor.decode(
        output_ids[0, prompt_len:], skip_special_tokens=True
    ).strip()


def ask_vlm_with_meta(
    bundle,
    frames,
    question,
    options=None,
    task_type="mc",
    frame_meta_text="",
    max_frames=None,
):
    """Ask the VLM using chronologically ordered key frames with per-frame metadata.

    Same as ``ask_vlm`` but additionally embeds per-frame metadata
    (motion label, sharpness, trigger score) in the prompt so the VLM can
    weight high-motion/high-saliency frames more heavily.

    Args:
        bundle: VLM bundle from ``load_vlm()``.
        frames: List of Frame objects (chronologically ordered, Top-K selected).
        question: Question string.
        options: List of option strings (for MC).
        task_type: One of "mc", "numerical", "open_qa", "temporal_grounding".
        frame_meta_text: Multi-line string with per-frame metadata, e.g.
            "[5] t=2.5s (motion=MOVING FORWARD, sharpness=45.2, trigger=0.150, stage=4)"
        max_frames: Max frames to feed VLM (default: no effective limit).
    """
    if not frames:
        return ""
    limit = max_frames or MAX_ANSWER_FRAMES
    if len(frames) > limit:
        frames = frames[:limit]  # keep the most relevant ones, not linspace

    timestamps = ", ".join(f"{getattr(f, 'timestamp', 0.0)}s" for f in frames)

    # Build metadata section
    meta_section = ""
    if frame_meta_text:
        meta_section = (
            "Frame metadata (motion, sharpness, trigger score, stage reached):\n"
            f"{frame_meta_text}\n\n"
        )

    if task_type == "mc" and options:
        query_text = (
            f"Chronological video frames at timestamps [{timestamps}].\n"
            f"{meta_section}"
            f"Question: {question}\n"
            f"Options: {' '.join(options)}\n"
            "Reply with only the option letter (A, B, C, or D)."
        )
        max_tokens = 12
    elif task_type == "numerical":
        query_text = (
            f"Chronological video frames at timestamps [{timestamps}].\n"
            f"{meta_section}"
            f"Question: {question}\n"
            "Reply with only a single number."
        )
        max_tokens = 12
    else:
        query_text = (
            f"Chronological video frames at timestamps [{timestamps}].\n"
            f"{meta_section}"
            f"Question: {question}\n"
            "Reply concisely in one short phrase or sentence."
        )
        max_tokens = 32

    images = [f.image for f in frames]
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
    inputs = processor(text=prompt, images=images, return_tensors="pt")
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
        output_ids = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
    return processor.decode(
        output_ids[0, prompt_len:], skip_special_tokens=True
    ).strip()