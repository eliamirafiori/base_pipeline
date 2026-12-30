"""CLIP image + text embeddings.

Loads CLIP once and provides ``embed_image()`` / ``embed_text()`` which each
return ``(vector, dimension)``.  Vectors are L2-normalized float32 so that
cosine similarity is a plain dot product.

``embed_image`` accepts either a ``PIL.Image`` or a file path (str/Path).
"""

import os
from pathlib import Path
from typing import Tuple, Union

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

DEFAULT_CLIP = "openai/clip-vit-base-patch32"

_MODELS = {}


def load_clip(model_id: str = DEFAULT_CLIP, device: str = "auto") -> dict:
    """Load CLIP once per run and return a small bundle."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    key = (model_id, device)
    if key not in _MODELS:
        dtype = torch.float16 if device == "cuda" else torch.float32
        processor = CLIPProcessor.from_pretrained(model_id)
        try:
            model = CLIPModel.from_pretrained(model_id, torch_dtype=dtype)
        except TypeError:
            model = CLIPModel.from_pretrained(model_id, dtype=dtype)
        model = model.to(device)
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


def _normalize(embeds: torch.Tensor) -> np.ndarray:
    """L2-normalize embeddings and return a float32 numpy array."""
    embeds = embeds / (embeds.norm(dim=-1, keepdim=True) + 1e-8)
    return embeds.detach().cpu().numpy().astype(np.float32)


@torch.no_grad()
def encode_frames(bundle: dict, images, batch_size: int = 32) -> np.ndarray:
    """Embed a list of PIL images into an L2-normalized matrix ``(N, D)``.

    Batching is done here so Stage-1 frames are encoded once per
    ``(video, method)`` instead of once per question.
    """
    if not images:
        return np.empty((0, 0), dtype=np.float32)

    model = bundle["model"]
    processor = bundle["processor"]
    device = bundle["device"]
    dtype = bundle["dtype"]
    chunks = []
    rgb_images = [
        item.convert("RGB") if isinstance(item, Image.Image) else Image.open(item).convert("RGB")
        for item in images
    ]
    for start in range(0, len(rgb_images), batch_size):
        batch = rgb_images[start : start + batch_size]
        inputs = processor(images=batch, return_tensors="pt")
        pixels = inputs["pixel_values"].to(device, dtype=dtype)
        raw = model.get_image_features(pixel_values=pixels)
        embeds = _unwrap_clip_output(raw)
        chunks.append(_normalize(embeds))
    return np.concatenate(chunks, axis=0).astype(np.float32)


@torch.no_grad()
def embed_image(
    bundle: dict, image_or_path: Union[Image.Image, str, Path]
) -> Tuple[np.ndarray, int]:
    """Embed a single image into an L2-normalized CLIP vector.

    Args:
        bundle: CLIP bundle from ``load_clip()``.
        image_or_path: A PIL Image or a path to an image file.

    Returns:
        ``(vector, dimension)`` where ``vector`` is a 1-D float32 array.
    """
    if isinstance(image_or_path, (str, Path)):
        image = Image.open(image_or_path).convert("RGB")
    else:
        image = image_or_path.convert("RGB")
    matrix = encode_frames(bundle, [image], batch_size=1)
    vec = matrix[0]
    return vec, int(vec.shape[0])


@torch.no_grad()
def embed_text(bundle: dict, text: str) -> Tuple[np.ndarray, int]:
    """Embed a single text string into an L2-normalized CLIP vector.

    Args:
        bundle: CLIP bundle from ``load_clip()``.
        text: A question string.

    Returns:
        ``(vector, dimension)`` where ``vector`` is a 1-D float32 array.
    """
    model = bundle["model"]
    processor = bundle["processor"]
    device = bundle["device"]
    dtype = bundle["dtype"]

    inputs = processor(
        text=text, return_tensors="pt", padding=True, truncation=True
    ).to(device)
    # Text inputs may contain integer token ids; only cast floating-point tensors.
    inputs = {
        key: (value.to(device, dtype=dtype)
              if isinstance(value, torch.Tensor) and value.is_floating_point()
              else value.to(device))
        for key, value in inputs.items()
    }
    raw = model.get_text_features(**inputs)
    embeds = _unwrap_clip_output(raw)
    vec = _normalize(embeds).reshape(-1)
    return vec, int(vec.shape[0])
