"""Shared training primitives: device selection, masked cross-entropy, masks, and Kendall MTL loss."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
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


def expand_mask(mask: torch.Tensor) -> torch.Tensor:
    """Append trailing zero column for PAD token index `num_champions`."""
    pad_col = torch.zeros(mask.size(0), 1, dtype=mask.dtype, device=mask.device)
    return torch.cat([mask, pad_col], dim=1)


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
    """Cross-entropy strictly over valid (unmasked) tokens without leaking mass onto `-1e4`/`-1e9`."""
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


class MultiTaskLossWrapper(nn.Module):
    """Uncertainty-weighted multi-task loss (Kendall et al., CVPR 2018)."""

    def __init__(self, vec_init: list[float], requires_grad: bool = True):
        super().__init__()
        self.log_vars = nn.Parameter(
            torch.tensor(vec_init, dtype=torch.float32), requires_grad=requires_grad
        )

    def forward(
        self, loss_champ: torch.Tensor, loss_role: torch.Tensor, loss_win: torch.Tensor
    ) -> torch.Tensor:
        losses = (loss_champ, loss_role, loss_win)
        return sum(
            torch.exp(-self.log_vars[i]) * losses[i] + self.log_vars[i]
            for i in range(3)
        )
