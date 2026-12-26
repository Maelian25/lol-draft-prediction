"""Unified adapters so any architecture (dict-based v3+ or legacy tuple-based) runs in UnifiedTrainer."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.training.data import compute_legacy_x_static


def _pack_slots_left(slots: torch.Tensor, pad_idx: int) -> torch.Tensor:
    """Move non-PAD tokens to the left (matches legacy unordered slot checkpoints)."""
    is_pad = (slots >= pad_idx).long()
    order = torch.argsort(is_pad, dim=1, stable=True)
    return torch.gather(slots, 1, order)


class UnifiedModelAdapter(nn.Module, ABC):
    """Thin adapter exposing a uniform pick/ban/wr interface over any draft nn.Module.

    Always exposes `raw_model` so saved checkpoints store the exact unwrapped state_dict
    compatible with FastAPI inference (`app/backend/src/predictor.py`).
    """

    def __init__(self, model: nn.Module, num_champions: int, pad_idx: int):
        super().__init__()
        self.raw_model = model
        self.num_champions = num_champions
        self.pad_idx = pad_idx

    @abstractmethod
    def forward_pick(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (pick_logits[B, C], role_logits[B, 5])."""

    @abstractmethod
    def forward_ban(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Return ban_logits[B, C]."""

    @abstractmethod
    def forward_wr(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Return wr_logit[B] predicting Blue-side win logit."""

    def antisymmetry_error(self, batch: Dict[str, torch.Tensor]) -> float:
        """Max |wr_logit(blue, red) - b + wr_logit(red, blue) - b| estimate."""
        with torch.no_grad():
            w1 = self.forward_wr(batch)
            sw = dict(batch)
            sw["blue_by_role"] = batch["red_by_role"]
            sw["red_by_role"] = batch["blue_by_role"]
            sw["blue_bans"] = batch["red_bans"]
            sw["red_bans"] = batch["blue_bans"]
            sw["blue_roles_available"] = batch["red_roles_available"]
            sw["red_roles_available"] = batch["blue_roles_available"]
            w2 = self.forward_wr(sw)
            # Remove constant side bias via batch mean centering check
            diff = (w1 + w2) - (w1 + w2).mean()
            return float(diff.abs().max().item())


class DictModelAdapter(UnifiedModelAdapter):
    """Adapter for DraftV3Net and any new model returning dict(pick_logits, ban_logits, role_logits, wr_logit)."""

    def __init__(self, model: nn.Module, num_champions: int, pad_idx: int):
        super().__init__(model, num_champions, pad_idx)

    def _call(self, batch: Dict[str, torch.Tensor], compute_wr: bool) -> Dict[str, torch.Tensor]:
        return self.raw_model(
            batch["blue_by_role"],
            batch["red_by_role"],
            batch["bans"],
            batch["target_side"],
            batch["target_role"],
            patch=batch.get("patch"),
            region=batch.get("region"),
            tier=batch.get("tier"),
            compute_wr=compute_wr,
        )

    def forward_pick(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self._call(batch, compute_wr=False)
        return out["pick_logits"], out["role_logits"]

    def forward_ban(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        out = self._call(batch, compute_wr=False)
        return out["ban_logits"]

    def forward_wr(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        out = self._call(batch, compute_wr=True)
        return out["wr_logit"]


class LegacyModelAdapter(UnifiedModelAdapter):
    """Adapter for tuple-based models (DraftMLPModel, DraftTransformer, DraftGraphNet)."""

    def __init__(
        self,
        model: nn.Module,
        num_champions: int,
        pad_idx: int,
        cross_counter: Optional[torch.Tensor] = None,
        team_synergy: Optional[torch.Tensor] = None,
        pack_slots: bool = False,
        needs_x_static: bool = True,
    ):
        super().__init__(model, num_champions, pad_idx)
        self.pack_slots = pack_slots
        self.needs_x_static = needs_x_static
        if cross_counter is not None:
            self.register_buffer("cross_counter_pad", F.pad(cross_counter.float(), (0, 1, 0, 1), value=0.0))
        else:
            self.register_buffer("cross_counter_pad", torch.zeros(num_champions + 1, num_champions + 1))
        if team_synergy is not None:
            self.register_buffer("team_syn_pad", F.pad(team_synergy.float(), (0, 1, 0, 1), value=0.0))
        else:
            self.register_buffer("team_syn_pad", torch.zeros(num_champions + 1, num_champions + 1))

    def _call(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bp = batch["blue_by_role"]
        rp = batch["red_by_role"]
        bb = batch["blue_bans"]
        rb = batch["red_bans"]
        if self.pack_slots:
            bp = _pack_slots_left(bp, self.pad_idx)
            rp = _pack_slots_left(rp, self.pad_idx)
            bb = _pack_slots_left(bb, self.pad_idx)
            rb = _pack_slots_left(rb, self.pad_idx)

        side = batch["target_side"]
        x_static = None
        if self.needs_x_static:
            x_static = compute_legacy_x_static(
                bp, rp, side, self.cross_counter_pad, self.team_syn_pad, self.num_champions
            )
        return self.raw_model(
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

    def forward_pick(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        cl, rl, _ = self._call(batch)
        return cl[:, : self.num_champions], rl

    def forward_ban(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        cl, _, _ = self._call(batch)
        return cl[:, : self.num_champions]

    def forward_wr(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        _, _, wl = self._call(batch)
        return wl.squeeze(-1)
