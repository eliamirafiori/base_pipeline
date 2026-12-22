"""Load one answer VLM and ask it questions about selected frames.

Prompt templates are kept here so a change has one place and one stable hash.
The installed Transformers 4.45.2 exposes ``Qwen2VLForConditionalGeneration``
but not the newer ``AutoModelForImageTextToText`` / ``AutoModelForMultimodalLM``
auto classes, so the loader tries a short, explicit chain of available classes.
"""

import hashlib
import os

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoModelForVision2Seq, AutoProcessor

DEFAULT_VLM = "Qwen/Qwen2-VL-2B-Instruct"

# Controlled frame/pixel budgets. Keep identical across all arms.
# On small GPUs, lower these via env; on A100 the defaults are safe.
MIN_PIXELS = int(os.environ.get("VLM_MIN_PIXELS", 256 * 28 * 28))
MAX_PIXELS = int(os.environ.get("VLM_MAX_PIXELS", 384 * 28 * 28))
MAX_ANSWER_FRAMES = int(os.environ.get("VLM_MAX_FRAMES", 8))

PROMPTS = {
    "mc": "Reply with only the option letter (A, B, C, or D).",
    "numerical": "Reply with only a single number.",
    "open_qa": "Reply concisely in one short phrase or sentence.",
    "relevance": (
        "Does this image show visual evidence needed to answer the question? "
        "Reply with only Yes or No."
    ),
}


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
    return {
        "model_id": model_id,
        "model": model,
        "processor": processor,
        "device": device,
        "dtype": dtype,
        "prompt_hash": prompt_signature(),
    }


def build_prompt(question, options=None, task_type="mc"):
    """Return the text prompt and token budget for one task type."""
    if task_type == "temporal_grounding":
        return "", 0
    if task_type == "mc" and options:
        return (
            f"Question: {question}\n"
            f"Options: {' '.join(options)}\n{PROMPTS['mc']}",
            12,
        )
    if task_type == "numerical":
        return f"Question: {question}\n{PROMPTS['numerical']}", 12
    return f"Question: {question}\n{PROMPTS['open_qa']}", 32


def ask_vlm(bundle, frames, question, options=None, task_type="mc", max_frames=None):
    """Ask the VLM using chronologically ordered key frames.

    ``frames`` is a list of ``Frame`` objects from ``src.kfs``.  When more than
    ``max_frames`` are supplied they are downsampled with ``numpy.linspace`` so
    the first and last frames are always kept.
    """
    prompt_text, max_tokens = build_prompt(question, options, task_type)
    if not frames or not prompt_text:
        return ""
    limit = max_frames or MAX_ANSWER_FRAMES
    if len(frames) > limit:
        keep = np.linspace(0, len(frames) - 1, limit, dtype=int)
        frames = [frames[index] for index in keep]

    timestamps = ", ".join(f"{item.timestamp}s" for item in frames)
    text = f"Chronological video frames at timestamps [{timestamps}].\n{prompt_text}"
    images = [item.image for item in frames]
    content = [{"type": "image"} for _ in images]
    content.append({"type": "text", "text": text})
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