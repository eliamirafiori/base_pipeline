"""CLIP loader and encoder.

Loads CLIP ViT-B/32 once and provides functions to embed frames and questions
into L2-normalized 512-dim vectors.  Cosine similarity between a question
vector and frame vectors drives Top-K selection.
"""

import os
import torch
from transformers import CLIPModel, CLIPProcessor

DEFAULT_CLIP = "openai/clip-vit-base-patch32"

_MODELS = {}


def get_clip(model_id=DEFAULT_CLIP, device="auto"):
    """Load CLIP once per run and return a small bundle."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    key = (model_id, device)
    if key not in _MODELS:
        dtype = torch.float16 if device == "cuda" else torch.float32
        processor = CLIPProcessor.from_pretrained(model_id)
        model = CLIPModel.from_pretrained(model_id, torch_dtype=dtype).to(device)
        model.eval()
        _MODELS[key] = {
            "model": model,
            "processor": processor,
            "device": device,
            "dtype": dtype,
        }
    return _MODELS[key]


def _unwrap_clip_output(output):
    """Extract a tensor from CLIP output objects if needed."""
    if hasattr(output, "image_embeds"):
        return output.image_embeds
    if hasattr(output, "pooler_output"):
        return output.pooler_output
    return output


@torch.no_grad()
def encode_frames(bundle, images, batch_size=32):
    """Encode a list of PIL images into L2-normalized CLIP vectors.

    Returns a tensor of shape (N, 512) on the bundle's device.
    """
    if not images:
        return torch.empty(
            (0, 512), device=bundle["device"], dtype=bundle["dtype"]
        )
    chunks = []
    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size]
        inputs = bundle["processor"](images=batch, return_tensors="pt")
        pixels = inputs["pixel_values"].to(bundle["device"], bundle["dtype"])
        raw = bundle["model"].get_image_features(pixel_values=pixels)
        embeds = _unwrap_clip_output(raw)
        embeds = embeds / embeds.norm(dim=-1, keepdim=True)
        chunks.append(embeds)
    return torch.cat(chunks, dim=0)


@torch.no_grad()
def encode_text(bundle, questions):
    """Encode a list of question strings into L2-normalized CLIP vectors.

    Returns a tensor of shape (Q, 512) on the bundle's device.
    """
    if not questions:
        return torch.empty(
            (0, 512), device=bundle["device"], dtype=bundle["dtype"]
        )
    inputs = bundle["processor"](
        text=questions, return_tensors="pt", padding=True, truncation=True
    ).to(bundle["device"])
    raw = bundle["model"].get_text_features(**inputs)
    embeds = _unwrap_clip_output(raw)
    return embeds / embeds.norm(dim=-1, keepdim=True)


def cosine_similarity(text_embeds, frame_embeds):
    """Cosine similarity matrix of shape (Q, N) between questions and frames."""
    return text_embeds @ frame_embeds.T