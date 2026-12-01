"""
SKS + QCCR: Synthetic Keyframe Supervision & Question-Conditioned Coverage
Regularization for Explainable Stage 2 Keyframe Selection on VSI-Bench.

Architecture Overview:
    1. Offline Teacher Pseudo-Labeler (`generate_sks_pseudo_labels`):
       Uses a strong VLM teacher (e.g., Qwen2.5-VL-7B-Instruct) conditioned on
       the question and ground-truth answer to identify the minimal causal subset
       of Stage 1 keyframes that justify the answer, alongside a natural-language
       spatial rationale.
    2. Question-Conditioned Coverage Controller (`QuestionCoverageController`):
       Assigns a question-type-aware diversity weight `lambda(Q)`:
         - High `lambda(Q)` for global scene questions (`object_counting`,
           `route_planning`, `room_size_estimation`, `appearance_order`) to push
           Gaussian masks apart across the room walkthrough.
         - Low `lambda(Q)` for local relational/metric queries (`object_abs_distance`,
           `object_rel_distance`, `object_rel_direction`, `object_size_estimation`)
           to allow multiple Gaussians to focus tightly on key viewpoints.
    3. Differentiable Gaussian Mask Selector (`SKSGaussianSelector`):
       Takes Stage 1 keyframe embeddings + normalized timestamps + question
       embedding, predicts `M` temporal Gaussian windows `(mu_m, sigma_m, alpha_m)`,
       and aggregates frame relevance via differentiable Noisy-OR.
    4. Explainable Stage 2 Inference (`select_sks_qccr_frames`):
       Drop-in replacement for `select_stage2_frames` in `test_vlm_kfs.py` that
       returns both the chronologically ordered Top-K keyframes and a structured
       `ExplainableSelection` object detailing the temporal Gaussian windows,
       per-frame causal scores, and coverage regime.

CLI Usage:
    # Step 1: Generate SKS teacher pseudo-labels on scene-disjoint train split
    python sks_qccr.py build-labels --max-scenes 40 --output-dir ./sks_data

    # Step 2: Train the lightweight SKS + QCCR Gaussian selector on GPU
    python sks_qccr.py train --data-dir ./sks_data --epochs 25 --save-path ./sks_qccr.pt

    # Step 3: Inspect explainable predictions on held-out validation scenes
    python sks_qccr.py explain --data-dir ./sks_data --ckpt ./sks_qccr.pt --top-k 8
"""

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# =====================================================================
# 1. QUESTION-CONDITIONED COVERAGE REGULARIZATION (QCCR) POLICY
# =====================================================================
# VSI-Bench question categories mapped to coverage weights lambda(Q).
# Higher values penalize overlapping Gaussian masks, enforcing wider room coverage.
DEFAULT_QCCR_LAMBDA_MAP: Dict[str, float] = {
    # Global spatial synthesis -> require broad multi-view coverage
    "object_counting": 0.35,
    "route_planning": 0.35,
    "room_size_estimation": 0.30,
    "object_appearance_order": 0.30,
    "appearance_order": 0.30,
    # Localized object / pairwise spatial reasoning -> allow concentrated focus
    "object_abs_distance": 0.08,
    "object_rel_distance": 0.12,
    "object_rel_direction": 0.12,
    "object_size_estimation": 0.08,
    "object_reachability": 0.15,
}

# Keyword fallback rules when `question_type` metadata is unavailable at inference
_GLOBAL_QUERY_PATTERNS = (
    r"\bhow many\b",
    r"\bcount\b",
    r"\btotal number\b",
    r"\broute\b",
    r"\bpath\b",
    r"\bturn left\b",
    r"\bturn right\b",
    r"\broom size\b",
    r"\barea of the room\b",
    r"\border\b",
    r"\bfirst\b.*\bthen\b",
)


class QuestionCoverageController:
    """
    Computes the QCCR coverage regularization weight `lambda(Q)` and human-readable
    spatial coverage regime from either explicit VSI-Bench `question_type` metadata
    or zero-shot lexical cues in the question text.
    """

    def __init__(
        self,
        lambda_map: Optional[Dict[str, float]] = None,
        default_lambda: float = 0.18,
    ) -> None:
        self.lambda_map = dict(DEFAULT_QCCR_LAMBDA_MAP)
        if lambda_map:
            self.lambda_map.update(lambda_map)
        self.default_lambda = default_lambda

    def get_lambda(
        self,
        question: str,
        question_type: Optional[str] = None,
    ) -> Tuple[float, str]:
        """
        Returns `(lambda_q, regime_label)` for a given question.
        """
        if question_type:
            qtype_norm = question_type.strip().lower()
            if qtype_norm in self.lambda_map:
                lam = self.lambda_map[qtype_norm]
                regime = (
                    f"Global Room Coverage ({qtype_norm}, lambda={lam:.2f})"
                    if lam >= 0.25
                    else f"Focused Local Viewpoint ({qtype_norm}, lambda={lam:.2f})"
                )
                return lam, regime

        q_lower = question.strip().lower()
        for pat in _GLOBAL_QUERY_PATTERNS:
            if re.search(pat, q_lower):
                lam = 0.32
                return lam, f"Global Room Coverage (inferred, lambda={lam:.2f})"

        lam = self.default_lambda
        return lam, f"Balanced Spatial Coverage (inferred, lambda={lam:.2f})"


# =====================================================================
# 2. EXPLAINABILITY DATA STRUCTURES
# =====================================================================
@dataclass
class GaussianWindowExplanation:
    """Interpretable temporal window produced by one Gaussian mask slot."""

    slot_id: int
    importance: float
    mu_norm: float
    sigma_norm: float
    peak_timestamp_sec: float
    window_start_sec: float
    window_end_sec: float
    covered_frame_indices: List[int] = field(default_factory=list)


@dataclass
class ExplainableSelection:
    """
    Structured explainability payload returned alongside Stage 2 keyframes.
    """

    question: str
    question_type: str
    coverage_regime: str
    lambda_q: float
    selected_indices: List[int]
    selected_timestamps: List[float]
    frame_causal_scores: List[float]
    gaussian_windows: List[GaussianWindowExplanation]
    teacher_rationale: Optional[str] = None

    def format_report(self) -> str:
        lines = [
            f"Question: {self.question}",
            f"Coverage Policy: {self.coverage_regime}",
            f"Selected Frames ({len(self.selected_indices)}): "
            + ", ".join(
                f"#{idx}@{ts:.2f}s (score={self.frame_causal_scores[idx]:.3f})"
                for idx, ts in zip(self.selected_indices, self.selected_timestamps)
            ),
            "Active Temporal Gaussian Evidence Windows:",
        ]
        for w in self.gaussian_windows:
            lines.append(
                f"  - Window {w.slot_id}: peak={w.peak_timestamp_sec:.2f}s "
                f"[{w.window_start_sec:.2f}s .. {w.window_end_sec:.2f}s], "
                f"weight={w.importance:.3f}, mu={w.mu_norm:.3f}, sigma={w.sigma_norm:.3f}, "
                f"frames={w.covered_frame_indices}"
            )
        if self.teacher_rationale:
            lines.append(f"Causal Rationale: {self.teacher_rationale}")
        return "\n".join(lines)


# =====================================================================
# 3. DIFFERENTIABLE GAUSSIAN MASK SELECTOR (SKS + QCCR NETWORK)
# =====================================================================
class SKSGaussianSelector(nn.Module):
    """
    Lightweight cross-modal temporal Gaussian selector.

    Given `N` Stage 1 keyframe embeddings `V in R^{B x N x D}`, normalized
    timestamps `t in [0, 1]^{B x N}`, and question embedding `q in R^{B x D}`,
    predicts `M` temporal Gaussian masks `(mu_m, sigma_m, alpha_m)` over the
    timeline and computes per-frame causal salience scores via Noisy-OR.
    """

    def __init__(
        self,
        embed_dim: int = 512,
        hidden_dim: int = 256,
        num_gaussians: int = 16,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        sigma_min: float = 0.02,
        sigma_max: float = 0.35,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_gaussians = num_gaussians
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

        # Frame + temporal positional projection
        self.frame_proj = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        # 5D temporal features: [t_norm, sin(pi*t), cos(pi*t), sin(2*pi*t), cos(2*pi*t)]
        self.time_proj = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.question_proj = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.context_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )

        # Learnable Gaussian slot queries attending to question-conditioned frames
        self.slot_queries = nn.Parameter(
            torch.randn(1, num_gaussians, hidden_dim) * 0.02
        )
        self.slot_cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.slot_norm = nn.LayerNorm(hidden_dim)

        # Predicts [raw_mu, raw_sigma, raw_alpha] per Gaussian slot
        self.gaussian_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )

        # Initialize centers spread roughly across [0.1, 0.9] for fast convergence
        with torch.no_grad():
            init_centers = torch.linspace(0.1, 0.9, num_gaussians)
            init_logits = torch.log(init_centers / (1.0 - init_centers))
            self.gaussian_head[-1].bias[0] = 0.0
            self.register_buffer("base_mu_bias", init_logits)

    @staticmethod
    def _encode_time(t_norm: torch.Tensor) -> torch.Tensor:
        """Maps normalized timestamps `t_norm in [0, 1]^{B x N}` to 5D Fourier features."""
        t = t_norm.unsqueeze(-1)
        return torch.cat(
            [
                t,
                torch.sin(math.pi * t),
                torch.cos(math.pi * t),
                torch.sin(2.0 * math.pi * t),
                torch.cos(2.0 * math.pi * t),
            ],
            dim=-1,
        )

    def forward(
        self,
        frame_embeds: torch.Tensor,
        t_norm: torch.Tensor,
        question_embed: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            frame_embeds:   `(B, N, D)` L2-normalized keyframe embeddings.
            t_norm:         `(B, N)` normalized timestamps in `[0, 1]`.
            question_embed: `(B, D)` L2-normalized question embeddings.
            valid_mask:     `(B, N)` boolean mask (`True` for real frames, `False` for pad).

        Returns:
            dict with:
                `frame_scores`: `(B, N)` predicted causal relevance in `(0, 1)`.
                `mu`:           `(B, M)` Gaussian centers in `(0, 1)`.
                `sigma`:        `(B, M)` Gaussian widths in `(sigma_min, sigma_max)`.
                `alpha`:        `(B, M)` Gaussian slot weights in `(0, 1)`.
                `gaussian_map`: `(B, M, N)` individual weighted Gaussian curves.
        """
        bsz, num_frames, _ = frame_embeds.shape
        if valid_mask is None:
            valid_mask = torch.ones(
                (bsz, num_frames), dtype=torch.bool, device=frame_embeds.device
            )

        # Fuse visual features, temporal position, and multiplicative question gating
        q_tok = self.question_proj(question_embed).unsqueeze(1)  # (B, 1, H)
        f_tok = self.frame_proj(frame_embeds) + self.time_proj(
            self._encode_time(t_norm)
        )
        f_tok = f_tok * (1.0 + torch.tanh(q_tok))

        # Prepend question token to frame sequence for joint self-attention
        seq = torch.cat([q_tok, f_tok], dim=1)  # (B, 1 + N, H)
        q_valid = torch.ones((bsz, 1), dtype=torch.bool, device=frame_embeds.device)
        key_padding_mask = ~torch.cat([q_valid, valid_mask], dim=1)  # True = ignore

        ctx = self.context_encoder(seq, src_key_padding_mask=key_padding_mask)
        ctx_frames = ctx[:, 1:, :]  # (B, N, H)

        # Slot queries attend over contextualized frames
        queries = self.slot_queries.expand(bsz, -1, -1) + ctx[:, :1, :]
        slot_feats, _ = self.slot_cross_attn(
            query=queries,
            key=ctx_frames,
            value=ctx_frames,
            key_padding_mask=~valid_mask,
        )
        slot_feats = self.slot_norm(queries + slot_feats)

        params = self.gaussian_head(slot_feats)  # (B, M, 3)
        mu = torch.sigmoid(params[..., 0] + self.base_mu_bias.unsqueeze(0))
        sigma = self.sigma_min + (self.sigma_max - self.sigma_min) * torch.sigmoid(
            params[..., 1]
        )
        alpha = torch.sigmoid(params[..., 2])

        # Evaluate 1D Gaussians across normalized timeline coordinates
        # t_norm: (B, 1, N), mu/sigma/alpha: (B, M, 1)
        pos = t_norm.unsqueeze(1)
        mu_e = mu.unsqueeze(-1)
        sig_e = sigma.unsqueeze(-1)
        alpha_e = alpha.unsqueeze(-1)

        gauss = torch.exp(-0.5 * ((pos - mu_e) / sig_e) ** 2)  # (B, M, N)
        weighted_gauss = alpha_e * gauss  # (B, M, N)

        # Differentiable Noisy-OR across M Gaussian windows
        # s_i = 1 - prod_m (1 - alpha_m * G_m(t_i))
        one_minus = torch.clamp(1.0 - weighted_gauss, min=1e-6, max=1.0)
        frame_scores = 1.0 - torch.prod(one_minus, dim=1)  # (B, N)
        frame_scores = frame_scores * valid_mask.float()

        return {
            "frame_scores": frame_scores,
            "mu": mu,
            "sigma": sigma,
            "alpha": alpha,
            "gaussian_map": weighted_gauss,
        }


# =====================================================================
# 4. SKS + QCCR TRAINING LOSS
# =====================================================================
class SKSQCCRLoss(nn.Module):
    """
    Combines:
      1. SKS Causal Supervision Loss: BCE + soft KL alignment against teacher-selected
         justification keyframes.
      2. QCCR Coverage Regularization: Penalizes pairwise Gaussian overlap weighted
         by question-specific `lambda(Q)`.
      3. Sigma Bandwidth Regularization: Prevents degenerate ultra-wide Gaussians.
    """

    def __init__(
        self,
        bce_weight: float = 1.0,
        kl_weight: float = 0.5,
        sigma_reg_weight: float = 0.05,
        target_sigma: float = 0.08,
    ) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.kl_weight = kl_weight
        self.sigma_reg_weight = sigma_reg_weight
        self.target_sigma = target_sigma

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        valid_mask: torch.Tensor,
        lambda_q: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            outputs:    Dict from `SKSGaussianSelector.forward`.
            targets:    `(B, N)` float tensor in `[0, 1]` (1.0 on teacher causal frames).
            valid_mask: `(B, N)` bool tensor (`True` on valid frames).
            lambda_q:   `(B,)` question-conditioned coverage weights from QCCR.
        """
        scores = torch.clamp(outputs["frame_scores"], min=1e-6, max=1.0 - 1e-6)
        mask_f = valid_mask.float()
        denom = mask_f.sum().clamp(min=1.0)

        # 1a. Per-frame BCE against causal teacher pseudo-labels
        bce_raw = F.binary_cross_entropy(scores, targets, reduction="none")
        loss_bce = (bce_raw * mask_f).sum() / denom

        # 1b. Normalized distribution KL divergence (ranking consistency)
        masked_scores = scores * mask_f + 1e-8
        pred_dist = masked_scores / masked_scores.sum(dim=-1, keepdim=True)
        masked_targets = targets * mask_f + 1e-8
        tgt_dist = masked_targets / masked_targets.sum(dim=-1, keepdim=True)
        loss_kl = (
            (tgt_dist * (torch.log(tgt_dist) - torch.log(pred_dist))).sum(dim=-1).mean()
        )

        # 2. QCCR pairwise Gaussian overlap penalty weighted by lambda(Q)
        mu = outputs["mu"]  # (B, M)
        sigma = outputs["sigma"]  # (B, M)
        alpha = outputs["alpha"]  # (B, M)
        bsz, num_m = mu.shape

        if num_m > 1:
            mu_diff2 = (mu.unsqueeze(2) - mu.unsqueeze(1)) ** 2  # (B, M, M)
            sig_sum2 = (sigma.unsqueeze(2) ** 2) + (sigma.unsqueeze(1) ** 2)
            pair_overlap = torch.exp(-mu_diff2 / sig_sum2.clamp(min=1e-6))
            pair_weights = alpha.unsqueeze(2) * alpha.unsqueeze(1)

            off_diag = ~torch.eye(num_m, dtype=torch.bool, device=mu.device).unsqueeze(
                0
            )
            overlap_per_sample = (pair_overlap * pair_weights * off_diag.float()).sum(
                dim=(1, 2)
            ) / float(num_m * (num_m - 1))
            loss_qccr = (lambda_q * overlap_per_sample).mean()
        else:
            loss_qccr = torch.zeros((), device=mu.device)

        # 3. Mild width regularization around `target_sigma`
        loss_sigma = ((sigma - self.target_sigma) ** 2).mean()

        total_loss = (
            self.bce_weight * loss_bce
            + self.kl_weight * loss_kl
            + loss_qccr
            + self.sigma_reg_weight * loss_sigma
        )

        return {
            "loss": total_loss,
            "loss_bce": loss_bce.detach(),
            "loss_kl": loss_kl.detach(),
            "loss_qccr": loss_qccr.detach(),
        }


# =====================================================================
# 5. OFFLINE SKS TEACHER PSEUDO-LABEL GENERATION
# =====================================================================
def _parse_teacher_json(raw_text: str, num_frames: int) -> Tuple[List[int], str]:
    """
    Extracts `{"indices": [...], "rationale": "..."}` from teacher VLM output.
    """
    json_match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
    indices: List[int] = []
    rationale = raw_text.strip()

    if json_match:
        try:
            payload = json.loads(json_match.group(0))
            raw_idx = payload.get("indices", [])
            if isinstance(raw_idx, list):
                indices = [
                    int(i)
                    for i in raw_idx
                    if isinstance(i, (int, float)) and 0 <= int(i) < num_frames
                ]
            if isinstance(payload.get("rationale"), str):
                rationale = payload["rationale"].strip()
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    if not indices:
        # Fallback regex for integer frame IDs cited in text
        found = re.findall(r"\b(\d+)\b", raw_text)
        indices = [int(x) for x in found if 0 <= int(x) < num_frames]

    # Deduplicate while preserving chronological order
    unique_sorted = sorted(set(indices))
    return unique_sorted, rationale


@torch.no_grad()
def generate_sks_teacher_label(
    vlm_bundle: Dict[str, Any],
    sampled_video: List[Dict[str, Any]],
    question: str,
    ground_truth: str,
    options: Optional[List[str]] = None,
    max_teacher_frames: int = 32,
    max_label_frames: int = 8,
) -> Tuple[List[int], str]:
    """
    Queries a strong Teacher VLM (e.g., `Qwen2.5-VL-7B-Instruct`) with the
    question AND ground-truth answer so it identifies the minimal causal subset
    of Stage 1 frames required to justify the answer, plus an explanation.
    """
    num_total = len(sampled_video)
    if num_total == 0:
        return [], ""

    # Subsample candidate pool if extremely long so teacher context fits cleanly
    if num_total > max_teacher_frames:
        candidate_indices = np.linspace(
            0, num_total - 1, max_teacher_frames, dtype=int
        ).tolist()
    else:
        candidate_indices = list(range(num_total))

    frames = [sampled_video[i]["frame"] for i in candidate_indices]
    frame_catalog = ", ".join(
        f"Frame {pos} (t={sampled_video[orig_i]['timestamp']}s)"
        for pos, orig_i in enumerate(candidate_indices)
    )

    options_block = f"Options: {' '.join(options)}\n" if options else ""
    prompt_text = (
        f"You are annotating causal visual evidence for 3D indoor video QA.\n"
        f"Candidate frames: [{frame_catalog}].\n"
        f"Question: {question}\n"
        f"{options_block}"
        f"Verified Ground-Truth Answer: {ground_truth}\n\n"
        f"Select between 1 and {max_label_frames} frame IDs from [0..{len(frames)-1}] "
        f"that are strictly necessary to visually prove the verified answer. "
        f"Avoid redundant viewpoints.\n"
        f'Respond ONLY with valid JSON: {{"indices": [int, ...], "rationale": "short explanation"}}'
    )

    processor = vlm_bundle["processor"]
    model = vlm_bundle["model"]
    device = vlm_bundle["device"]
    dtype = vlm_bundle["dtype"]

    content = [{"type": "image"} for _ in frames]
    content.append({"type": "text", "text": prompt_text})
    messages = [{"role": "user", "content": content}]

    chat_prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[chat_prompt],
        images=frames,
        padding=True,
        return_tensors="pt",
    )
    inputs = {
        k: (v.to(device, dtype=dtype) if v.is_floating_point() else v.to(device))
        for k, v in inputs.items()
    }

    prompt_len = inputs["input_ids"].shape[1]
    out_ids = model.generate(**inputs, max_new_tokens=96, do_sample=False)
    raw_resp = processor.decode(
        out_ids[0, prompt_len:], skip_special_tokens=True
    ).strip()

    local_indices, rationale = _parse_teacher_json(raw_resp, len(frames))
    mapped_indices = sorted(
        {candidate_indices[pos] for pos in local_indices[:max_label_frames]}
    )
    return mapped_indices, rationale


# =====================================================================
# 6. DATASET & VARIABLE-LENGTH COLLATION FOR TRAINING
# =====================================================================
class SKSFrameDataset(Dataset):
    """Loads cached `.pt` SKS training records saved by `build-labels`."""

    def __init__(
        self, records: List[Dict[str, Any]], label_smoothing: float = 0.05
    ) -> None:
        self.records = records
        self.label_smoothing = label_smoothing

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        frame_embeds = rec["frame_embeds"].float()  # (N, D)
        timestamps = rec["timestamps"].float()  # (N,)
        question_embed = rec["question_embed"].float()  # (D,)
        num_frames = frame_embeds.shape[0]

        if num_frames > 1:
            t_min, t_max = timestamps[0], timestamps[-1]
            span = (t_max - t_min).clamp(min=1e-4)
            t_norm = (timestamps - t_min) / span
        else:
            t_norm = torch.zeros(num_frames, dtype=torch.float32)

        target = torch.full((num_frames,), self.label_smoothing, dtype=torch.float32)
        for frame_idx in rec["teacher_indices"]:
            if 0 <= frame_idx < num_frames:
                target[frame_idx] = 1.0

        return {
            "frame_embeds": frame_embeds,
            "t_norm": t_norm,
            "question_embed": question_embed,
            "target": target,
            "lambda_q": float(rec["lambda_q"]),
            "scene_name": rec["scene_name"],
            "question": rec["question"],
            "question_type": rec.get("question_type", "unknown"),
            "timestamps": timestamps,
            "teacher_rationale": rec.get("teacher_rationale", ""),
        }


def collate_sks_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pads variable-length keyframe sequences in a mini-batch."""
    bsz = len(batch)
    max_n = max(item["frame_embeds"].shape[0] for item in batch)
    dim = batch[0]["frame_embeds"].shape[1]

    frame_embeds = torch.zeros((bsz, max_n, dim), dtype=torch.float32)
    t_norm = torch.zeros((bsz, max_n), dtype=torch.float32)
    targets = torch.zeros((bsz, max_n), dtype=torch.float32)
    valid_mask = torch.zeros((bsz, max_n), dtype=torch.bool)
    question_embeds = torch.stack([item["question_embed"] for item in batch], dim=0)
    lambda_q = torch.tensor([item["lambda_q"] for item in batch], dtype=torch.float32)

    for b, item in enumerate(batch):
        n = item["frame_embeds"].shape[0]
        frame_embeds[b, :n] = item["frame_embeds"]
        t_norm[b, :n] = item["t_norm"]
        targets[b, :n] = item["target"]
        valid_mask[b, :n] = True

    return {
        "frame_embeds": frame_embeds,
        "t_norm": t_norm,
        "question_embed": question_embeds,
        "targets": targets,
        "valid_mask": valid_mask,
        "lambda_q": lambda_q,
        "meta": batch,
    }


# =====================================================================
# 7. DROP-IN STAGE 2 INFERENCE & EXPLAINABILITY WRAPPER
# =====================================================================
def save_sks_checkpoint(
    path: str,
    model: SKSGaussianSelector,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> None:
    payload = {
        "config": {
            "embed_dim": model.embed_dim,
            "hidden_dim": model.hidden_dim,
            "num_gaussians": model.num_gaussians,
            "sigma_min": model.sigma_min,
            "sigma_max": model.sigma_max,
        },
        "state_dict": model.state_dict(),
        "meta": extra_meta or {},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_sks_qccr_selector(
    ckpt_path: str,
    device: Optional[str] = None,
) -> Tuple[SKSGaussianSelector, QuestionCoverageController]:
    """Loads a trained `SKSGaussianSelector` checkpoint for Stage 2 inference."""
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=dev)
    cfg = ckpt["config"]
    model = SKSGaussianSelector(**cfg).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, QuestionCoverageController()


@torch.no_grad()
def select_sks_qccr_frames(
    selector_model: SKSGaussianSelector,
    coverage_controller: QuestionCoverageController,
    sampled_video: List[Dict[str, Any]],
    image_embeds: torch.Tensor,
    question_embed: torch.Tensor,
    question: str,
    top_k: int = 8,
    question_type: Optional[str] = None,
    teacher_rationale: Optional[str] = None,
    min_slot_weight: float = 0.25,
) -> Tuple[List[Dict[str, Any]], ExplainableSelection]:
    """
    Drop-in Stage 2 selector for `test_vlm_kfs.py`.

    Returns:
        selected_keyframes: Chronologically ordered `top_k` keyframe dicts.
        explanation:        `ExplainableSelection` with causal frame scores and
                            interpretable temporal Gaussian windows.
    """
    num_frames = len(sampled_video)
    lambda_q, regime = coverage_controller.get_lambda(question, question_type)

    if num_frames == 0:
        empty_exp = ExplainableSelection(
            question=question,
            question_type=question_type or "unknown",
            coverage_regime=regime,
            lambda_q=lambda_q,
            selected_indices=[],
            selected_timestamps=[],
            frame_causal_scores=[],
            gaussian_windows=[],
            teacher_rationale=teacher_rationale,
        )
        return [], empty_exp

    device = next(selector_model.parameters()).device
    timestamps_arr = np.array(
        [item["timestamp"] for item in sampled_video], dtype=np.float32
    )
    t_min, t_max = float(timestamps_arr[0]), float(timestamps_arr[-1])
    span = max(1e-4, t_max - t_min)
    t_norm_arr = (timestamps_arr - t_min) / span

    f_emb = image_embeds.to(device=device, dtype=torch.float32).unsqueeze(0)
    t_norm = torch.from_numpy(t_norm_arr).to(device=device).unsqueeze(0)
    q_emb = question_embed.to(device=device, dtype=torch.float32).view(1, -1)

    outputs = selector_model(f_emb, t_norm, q_emb)
    scores = outputs["frame_scores"][0].cpu().numpy()
    mu = outputs["mu"][0].cpu().numpy()
    sigma = outputs["sigma"][0].cpu().numpy()
    alpha = outputs["alpha"][0].cpu().numpy()

    k_eff = min(top_k, num_frames)
    top_indices = sorted(int(i) for i in np.argpartition(scores, -k_eff)[-k_eff:])
    selected_keyframes = [sampled_video[i] for i in top_indices]
    selected_timestamps = [float(timestamps_arr[i]) for i in top_indices]

    # Build human-readable Gaussian evidence window explanations
    windows: List[GaussianWindowExplanation] = []
    for m_idx in np.argsort(-alpha):
        m_int = int(m_idx)
        imp = float(alpha[m_int])
        if imp < min_slot_weight and len(windows) >= 2:
            continue
        mu_m = float(mu[m_int])
        sig_m = float(sigma[m_int])
        peak_sec = t_min + mu_m * span
        win_start = max(t_min, t_min + (mu_m - sig_m) * span)
        win_end = min(t_max, t_min + (mu_m + sig_m) * span)

        covered = [
            idx
            for idx in top_indices
            if abs(float(t_norm_arr[idx]) - mu_m)
            <= max(sig_m, 1.0 / max(1, num_frames))
        ]
        windows.append(
            GaussianWindowExplanation(
                slot_id=m_int,
                importance=imp,
                mu_norm=mu_m,
                sigma_norm=sig_m,
                peak_timestamp_sec=round(peak_sec, 2),
                window_start_sec=round(win_start, 2),
                window_end_sec=round(win_end, 2),
                covered_frame_indices=covered,
            )
        )

    explanation = ExplainableSelection(
        question=question,
        question_type=question_type or "unknown",
        coverage_regime=regime,
        lambda_q=lambda_q,
        selected_indices=top_indices,
        selected_timestamps=selected_timestamps,
        frame_causal_scores=[round(float(s), 4) for s in scores],
        gaussian_windows=windows,
        teacher_rationale=teacher_rationale,
    )
    return selected_keyframes, explanation


# =====================================================================
# 8. CLI WORKFLOWS: BUILD-LABELS, TRAIN, EXPLAIN
# =====================================================================
def cmd_build_labels(args: argparse.Namespace) -> None:
    """
    Generates SKS teacher pseudo-labels using Stage 1 KFS + CLIP + Teacher VLM.
    Splits scenes deterministically into `train` and `val` to prevent leakage.
    """
    from test_vlm_kfs import (
        _unwrap_clip_features,
        encode_keyframes_clip,
        iter_vsi_videos,
        load_clip_filter,
        load_vlm,
        load_vsi_bench,
        perform_kfs,
    )
    from cascade import EgoMotionAndCascadeKFS

    vsi_questions = load_vsi_bench(config=args.config, split="test")
    by_scene: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for q in vsi_questions:
        by_scene[q["scene_name"]].append(q)

    all_scenes = sorted(by_scene.keys())
    if args.max_scenes > 0:
        all_scenes = all_scenes[: args.max_scenes]

    # Deterministic 80/20 scene-level split so val scenes are completely unseen
    n_train = max(1, int(round(0.8 * len(all_scenes))))
    train_scenes = set(all_scenes[:n_train])

    clip_bundle = load_clip_filter("openai/clip-vit-base-patch32")
    teacher_bundle = load_vlm(args.teacher_model)
    kfs_method = EgoMotionAndCascadeKFS(
        flow_trigger_thresh=45,
        static_sad_thresh=20,
        blur_thresh=15.0,
        orb_thresh=0.90,
    )
    qccr = QuestionCoverageController()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []

    for scene_name, video_path in iter_vsi_videos(
        target_scenes=set(all_scenes),
        cache_dir=args.video_cache_dir,
        cleanup=False,
    ):
        split_tag = "train" if scene_name in train_scenes else "val"
        scene_qs = by_scene[scene_name]
        print(
            f"[SKS Labeler] Scene '{scene_name}' ({split_tag}, {len(scene_qs)} questions)"
        )

        sampled_video, _ = perform_kfs(video_path=video_path, kfs_method=kfs_method)
        if not sampled_video:
            continue

        frame_embeds = encode_keyframes_clip(clip_bundle, sampled_video).cpu()
        timestamps = torch.tensor(
            [item["timestamp"] for item in sampled_video], dtype=torch.float32
        )

        # Encode all scene questions with CLIP in one pass
        q_texts = [q["question"] for q in scene_qs]
        t_in = clip_bundle["processor"](
            text=q_texts, return_tensors="pt", padding=True, truncation=True
        ).to(clip_bundle["device"])
        q_embeds = _unwrap_clip_features(clip_bundle["model"].get_text_features(**t_in))
        q_embeds = (q_embeds / q_embeds.norm(dim=-1, keepdim=True)).cpu()

        for q_idx, q in enumerate(scene_qs):
            teacher_indices, rationale = generate_sks_teacher_label(
                vlm_bundle=teacher_bundle,
                sampled_video=sampled_video,
                question=q["question"],
                ground_truth=q["ground_truth"],
                options=q["options"],
            )
            if not teacher_indices:
                # Fallback to top-4 CLIP frames if teacher returned empty JSON
                sim = (q_embeds[q_idx : q_idx + 1] @ frame_embeds.T).squeeze(0)
                k_fb = min(4, len(sampled_video))
                teacher_indices = sorted(
                    int(i) for i in torch.topk(sim, k=k_fb).indices.tolist()
                )
                rationale = "Fallback CLIP relevance anchor."

            lam_q, _ = qccr.get_lambda(q["question"], q.get("question_type"))
            records.append(
                {
                    "split": split_tag,
                    "scene_name": scene_name,
                    "question_id": q["id"],
                    "question": q["question"],
                    "question_type": q.get("question_type", "unknown"),
                    "options": q["options"],
                    "ground_truth": q["ground_truth"],
                    "frame_embeds": frame_embeds,
                    "timestamps": timestamps,
                    "question_embed": q_embeds[q_idx],
                    "teacher_indices": teacher_indices,
                    "teacher_rationale": rationale,
                    "lambda_q": lam_q,
                }
            )

    dataset_path = out_dir / "sks_qccr_dataset.pt"
    torch.save(records, dataset_path)
    print(f"\nSaved {len(records)} SKS + QCCR records to {dataset_path}")


def cmd_train(args: argparse.Namespace) -> None:
    """Trains `SKSGaussianSelector` with `SKSQCCRLoss` on cached SKS labels."""
    dataset_path = Path(args.data_dir) / "sks_qccr_dataset.pt"
    records: List[Dict[str, Any]] = torch.load(dataset_path)

    train_recs = [r for r in records if r.get("split") == "train"]
    val_recs = [r for r in records if r.get("split") == "val"]
    if not train_recs:
        train_recs = records

    embed_dim = int(train_recs[0]["frame_embeds"].shape[1])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader = DataLoader(
        SKSFrameDataset(train_recs),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_sks_batch,
    )
    val_loader = (
        DataLoader(
            SKSFrameDataset(val_recs),
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_sks_batch,
        )
        if val_recs
        else None
    )

    model = SKSGaussianSelector(
        embed_dim=embed_dim,
        hidden_dim=args.hidden_dim,
        num_gaussians=args.num_gaussians,
    ).to(device)
    criterion = SKSQCCRLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_val_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_losses: List[float] = []
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(
                batch["frame_embeds"].to(device),
                batch["t_norm"].to(device),
                batch["question_embed"].to(device),
                batch["valid_mask"].to(device),
            )
            losses = criterion(
                out,
                batch["targets"].to(device),
                batch["valid_mask"].to(device),
                batch["lambda_q"].to(device),
            )
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_losses.append(float(losses["loss"].item()))

        val_msg = ""
        val_score = float(np.mean(tr_losses))
        if val_loader is not None:
            model.eval()
            v_losses: List[float] = []
            with torch.no_grad():
                for batch in val_loader:
                    out = model(
                        batch["frame_embeds"].to(device),
                        batch["t_norm"].to(device),
                        batch["question_embed"].to(device),
                        batch["valid_mask"].to(device),
                    )
                    losses = criterion(
                        out,
                        batch["targets"].to(device),
                        batch["valid_mask"].to(device),
                        batch["lambda_q"].to(device),
                    )
                    v_losses.append(float(losses["loss"].item()))
            val_score = float(np.mean(v_losses))
            val_msg = f" | val_loss={val_score:.4f}"

        if val_score <= best_val_loss:
            best_val_loss = val_score
            save_sks_checkpoint(
                args.save_path,
                model,
                extra_meta={"best_loss": best_val_loss, "epoch": epoch},
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"[Epoch {epoch:02d}/{args.epochs:02d}] "
                f"train_loss={np.mean(tr_losses):.4f}{val_msg}"
            )

    print(f"\nSaved best SKS + QCCR checkpoint to {args.save_path}")


def cmd_explain(args: argparse.Namespace) -> None:
    """Prints human-readable temporal Gaussian explanations on held-out records."""
    dataset_path = Path(args.data_dir) / "sks_qccr_dataset.pt"
    records: List[Dict[str, Any]] = torch.load(dataset_path)
    val_recs = [r for r in records if r.get("split") == "val"] or records

    model, qccr = load_sks_qccr_selector(args.ckpt)

    for rec in val_recs[: args.num_examples]:
        fake_video = [
            {"frame": None, "timestamp": float(ts)} for ts in rec["timestamps"].tolist()
        ]
        _, explanation = select_sks_qccr_frames(
            selector_model=model,
            coverage_controller=qccr,
            sampled_video=fake_video,
            image_embeds=rec["frame_embeds"],
            question_embed=rec["question_embed"],
            question=rec["question"],
            top_k=args.top_k,
            question_type=rec.get("question_type"),
            teacher_rationale=rec.get("teacher_rationale"),
        )
        print("\n" + "=" * 72)
        print(f"Scene: {rec['scene_name']} | GT: {rec['ground_truth']}")
        print(explanation.format_report())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SKS + QCCR Training and Explainability Module"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_lbl = sub.add_parser("build-labels", help="Generate SKS teacher pseudo-labels")
    p_lbl.add_argument("--config", type=str, default="debiased")
    p_lbl.add_argument("--teacher-model", type=str, default="qwen2.5-vl-7b")
    p_lbl.add_argument("--max-scenes", type=int, default=40)
    p_lbl.add_argument("--video-cache-dir", type=str, default="./vsi_videos")
    p_lbl.add_argument("--output-dir", type=str, default="./sks_data")

    p_trn = sub.add_parser("train", help="Train SKS + QCCR Gaussian selector")
    p_trn.add_argument("--data-dir", type=str, default="./sks_data")
    p_trn.add_argument("--save-path", type=str, default="./sks_qccr.pt")
    p_trn.add_argument("--epochs", type=int, default=25)
    p_trn.add_argument("--batch-size", type=int, default=16)
    p_trn.add_argument("--lr", type=float, default=3e-4)
    p_trn.add_argument("--hidden-dim", type=int, default=256)
    p_trn.add_argument("--num-gaussians", type=int, default=16)

    p_exp = sub.add_parser("explain", help="Inspect explainable temporal masks")
    p_exp.add_argument("--data-dir", type=str, default="./sks_data")
    p_exp.add_argument("--ckpt", type=str, default="./sks_qccr.pt")
    p_exp.add_argument("--top-k", type=int, default=8)
    p_exp.add_argument("--num-examples", type=int, default=3)

    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    if cli_args.command == "build-labels":
        cmd_build_labels(cli_args)
    elif cli_args.command == "train":
        cmd_train(cli_args)
    elif cli_args.command == "explain":
        cmd_explain(cli_args)
