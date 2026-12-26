"""Polymorphic base classes and shared head factory for all LoL draft architectures.

Every draft model inherits from `BaseDraftModel` (or `LegacyTupleDraftModel` for tuple-signature
models) and overrides `predict_api` / `forward_*_batch` as needed. Neither base class registers
any `nn.Parameter` or `register_buffer`, keeping `state_dict()` 100% identical to existing `.pth`
checkpoints on disk and Hugging Face Hub.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def head_mlp(kind: str, hidden_dim: int, output_size: int) -> nn.Sequential:
    """Shared task-head MLP factory for pick, ban, role, and winrate projections."""
    match kind:
        case "pick" | "ban":
            return nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, output_size),
            )
        case "role":
            return nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 4),
                nn.GELU(),
                nn.Linear(hidden_dim // 4, output_size),
            )
        case "wr":
            return nn.Sequential(
                nn.Linear(hidden_dim, 64),
                nn.GELU(),
                nn.Linear(64, output_size),
            )
        case _:
            return nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.LayerNorm(hidden_dim // 2),
                nn.Linear(hidden_dim // 2, output_size),
            )


def _pack_slots_left(slots: torch.Tensor, pad_idx: int) -> torch.Tensor:
    is_pad = (slots >= pad_idx).long()
    order = torch.argsort(is_pad, dim=1, stable=True)
    return torch.gather(slots, 1, order)


class BaseDraftModel(nn.Module, ABC):
    """Abstract base class unifying training, benchmarking, and FastAPI inference."""

    num_champions: int
    pad_idx: int

    @staticmethod
    def apply_mask(
        logits: torch.Tensor, mask: torch.Tensor, fill_value: float = -1.0e9
    ) -> torch.Tensor:
        """Mask unavailable items (`mask == 0`) with `fill_value`."""
        return logits.masked_fill(mask == 0, fill_value)

    @abstractmethod
    def predict_api(
        self, tensors: Dict[str, torch.Tensor], **kwargs: Any
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run single-request API inference returning `(champ_logits, role_logits, wr_logit)`."""

    @abstractmethod
    def forward_pick_batch(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(pick_logits[B, C], role_logits[B, 5])` for `UnifiedTrainer`."""

    @abstractmethod
    def forward_ban_batch(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Return `ban_logits[B, C]` for `UnifiedTrainer`."""

    @abstractmethod
    def forward_wr_batch(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Return `wr_logit[B]` (Blue-side win logit) for `UnifiedTrainer`."""

    def configure_training_context(
        self,
        *,
        cross_counter: Optional[torch.Tensor] = None,
        team_synergy: Optional[torch.Tensor] = None,
        pack_slots: bool = False,
    ) -> "BaseDraftModel":
        """Attach optional non-persistent training priors without altering `state_dict()`."""
        return self

    def antisymmetry_error(self, batch: Dict[str, torch.Tensor]) -> float:
        """Estimate max antisymmetry deviation under Blue/Red team swap."""
        with torch.no_grad():
            w1 = self.forward_wr_batch(batch)
            sw = dict(batch)
            sw["blue_by_role"] = batch["red_by_role"]
            sw["red_by_role"] = batch["blue_by_role"]
            sw["blue_bans"] = batch["red_bans"]
            sw["red_bans"] = batch["blue_bans"]
            sw["blue_roles_available"] = batch["red_roles_available"]
            sw["red_roles_available"] = batch["blue_roles_available"]
            w2 = self.forward_wr_batch(sw)
            diff = (w1 + w2) - (w1 + w2).mean()
            return float(diff.abs().max().item())


class LegacyTupleDraftModel(BaseDraftModel):
    """Base class for tuple-signature models `(X, bp, rp, bb, rb, avail, b_roles, r_roles, step, side, phase)`."""

    needs_x_static: bool = True

    def configure_training_context(
        self,
        *,
        cross_counter: Optional[torch.Tensor] = None,
        team_synergy: Optional[torch.Tensor] = None,
        pack_slots: bool = False,
    ) -> "LegacyTupleDraftModel":
        C = getattr(self, "num_champions", getattr(self, "pad_idx", 173))
        cc = (
            F.pad(cross_counter.float(), (0, 1, 0, 1), value=0.0)
            if cross_counter is not None
            else torch.zeros(C + 1, C + 1)
        )
        ts = (
            F.pad(team_synergy.float(), (0, 1, 0, 1), value=0.0)
            if team_synergy is not None
            else torch.zeros(C + 1, C + 1)
        )
        object.__setattr__(self, "_ctx_cross_pad", cc)
        object.__setattr__(self, "_ctx_syn_pad", ts)
        object.__setattr__(self, "_ctx_pack_slots", pack_slots)
        return self

    def predict_api(
        self, tensors: Dict[str, torch.Tensor], **kwargs: Any
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self(
            tensors["X"],
            tensors["bp"],
            tensors["rp"],
            tensors["bb"],
            tensors["rb"],
            tensors["champ_availability"],
            tensors["blue_roles_available"],
            tensors["red_roles_available"],
            tensors["step"],
            tensors["next_side"],
            tensors["next_phase"],
        )

    def _call_batch(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        C = int(getattr(self, "num_champions", getattr(self, "pad_idx", 173)))
        pad_idx = int(getattr(self, "pad_idx", C))
        bp = batch["blue_by_role"]
        rp = batch["red_by_role"]
        bb = batch["blue_bans"]
        rb = batch["red_bans"]
        if getattr(self, "_ctx_pack_slots", False):
            bp = _pack_slots_left(bp, pad_idx)
            rp = _pack_slots_left(rp, pad_idx)
            bb = _pack_slots_left(bb, pad_idx)
            rb = _pack_slots_left(rb, pad_idx)

        side = batch["target_side"]
        x_static = None
        if self.needs_x_static:
            from src.training.data import compute_legacy_x_static

            cc = getattr(self, "_ctx_cross_pad", None)
            ts = getattr(self, "_ctx_syn_pad", None)
            if cc is None or cc.device != bp.device:
                cc = (cc if cc is not None else torch.zeros(C + 1, C + 1)).to(bp.device)
                object.__setattr__(self, "_ctx_cross_pad", cc)
            if ts is None or ts.device != bp.device:
                ts = (ts if ts is not None else torch.zeros(C + 1, C + 1)).to(bp.device)
                object.__setattr__(self, "_ctx_syn_pad", ts)
            x_static = compute_legacy_x_static(bp, rp, side, cc, ts, C)

        return self(
            x_static,
            bp,
            rp,
            bb,
            rb,
            batch["champ_avail"],
            batch["blue_roles_available"],
            batch["red_roles_available"],
            batch["step"],
            side.unsqueeze(1),
            batch["phase"],
        )

    def forward_pick_batch(
        self, batch: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        C = int(getattr(self, "num_champions", getattr(self, "pad_idx", 173)))
        cl, rl, _ = self._call_batch(batch)
        return cl[:, :C], rl

    def forward_ban_batch(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        C = int(getattr(self, "num_champions", getattr(self, "pad_idx", 173)))
        cl, _, _ = self._call_batch(batch)
        return cl[:, :C]

    def forward_wr_batch(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        _, _, wl = self._call_batch(batch)
        return wl.squeeze(-1)
