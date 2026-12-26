"""Shared training utilities used across DraftV3Net, DraftGraphNet, Transformer, and MLP."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def select_device(requested: str = "auto") -> torch.device:
    """Pick the best available compute device (CUDA, Apple Silicon MPS, or CPU)."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def mask_used_champs(
    logits: torch.Tensor,
    used_indices: torch.Tensor,
    num_champions: int,
    fill_value: float = -1e4,
) -> torch.Tensor:
    """Mask already picked or banned champion indices in `logits[:, :num_champions]`."""
    safe = used_indices.clamp(min=0, max=num_champions)
    mask = torch.zeros(
        (logits.size(0), num_champions + 1), dtype=torch.bool, device=logits.device
    )
    mask.scatter_(1, safe, True)
    return logits.masked_fill(mask[:, :num_champions], fill_value)


def masked_label_smoothed_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    sample_weights: Optional[torch.Tensor] = None,
    smoothing: float = 0.0,
) -> torch.Tensor:
    """Cross-entropy strictly over valid (unmasked) tokens.

    Unlike `F.cross_entropy(..., label_smoothing=s)` on logits filled with `-1e4`/`-1e9`,
    this never spreads smoothing mass onto masked unavailable champions.
    """
    valid = (valid_mask > 0.5).to(logits.dtype)
    log_probs = F.log_softmax(logits, dim=-1)
    nll = -log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

    if smoothing > 0.0:
        n_valid = valid.sum(dim=-1).clamp(min=1.0)
        safe_lp = log_probs.masked_fill(valid < 0.5, 0.0)
        smooth_loss = -(safe_lp * valid).sum(dim=-1) / n_valid
        per_sample = (1.0 - smoothing) * nll + smoothing * smooth_loss
    else:
        per_sample = nll

    if sample_weights is None:
        return per_sample.mean()
    return (per_sample * sample_weights).sum() / sample_weights.sum().clamp(min=1.0)
