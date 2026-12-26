"""Canonical draft dataset & batch samplers shared by all model architectures.

Backed by `data/v3/matches_v3.pt` (~30 MB, 152,496 clean role-slotted matches) and
`data/v3/priors_v3.pt` (train-only matchup/synergy/anti-OTP/DDragon priors).
Eliminates legacy `game_states.pt` (4.8 GB) bloat, fake `TOURNAMENT_STEPS`, lost roles,
and random `missing_ban` corruption across every model family.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch

from src.training.features import ROLE_PAIRS

DEFAULT_MATCHES_PATH = "data/v3/matches_v3.pt"
DEFAULT_PRIORS_PATH = "data/v3/priors_v3.pt"


@dataclass
class DraftV3Data:
    blue_picks: torch.Tensor     # [N, 5] long (role-slotted TOP..SUP)
    red_picks: torch.Tensor      # [N, 5] long
    blue_bans: torch.Tensor      # [N, 5] long
    red_bans: torch.Tensor       # [N, 5] long
    region: torch.Tensor         # [N] long
    tier: torch.Tensor           # [N] long
    patch: torch.Tensor          # [N] long
    missing_ban: torch.Tensor    # [N] long (0 = clean bans)
    blue_win: torch.Tensor       # [N] float
    is_val: torch.Tensor         # [N] bool
    train_idx: torch.Tensor
    val_idx: torch.Tensor
    clean_train_idx: torch.Tensor
    num_champions: int
    pad_idx: int
    patches: list[str]
    regions: list[str]
    tiers: list[str]
    priors: Dict[str, torch.Tensor]

    @classmethod
    def load(
        cls,
        matches_path: str = DEFAULT_MATCHES_PATH,
        priors_path: str = DEFAULT_PRIORS_PATH,
    ) -> "DraftV3Data":
        raw = torch.load(matches_path, map_location="cpu", weights_only=False)
        priors = torch.load(priors_path, map_location="cpu", weights_only=False)
        is_val = raw["is_val"].bool()
        missing_ban = raw["missing_ban"].long()
        return cls(
            blue_picks=raw["blue_picks"].long(),
            red_picks=raw["red_picks"].long(),
            blue_bans=raw["blue_bans"].long(),
            red_bans=raw["red_bans"].long(),
            region=raw["region"].long(),
            tier=raw["tier"].long(),
            patch=raw["patch"].long(),
            missing_ban=missing_ban,
            blue_win=raw["blue_win"].float(),
            is_val=is_val,
            train_idx=torch.nonzero(~is_val, as_tuple=False).squeeze(-1),
            val_idx=torch.nonzero(is_val, as_tuple=False).squeeze(-1),
            clean_train_idx=torch.nonzero(
                (~is_val) & (missing_ban == 0), as_tuple=False
            ).squeeze(-1),
            num_champions=int(raw["num_champions"]),
            pad_idx=int(raw["pad_idx"]),
            patches=list(raw["patches"]),
            regions=list(raw["regions"]),
            tiers=list(raw["tiers"]),
            priors=priors,
        )


def build_availability_mask(
    bp: torch.Tensor,
    rp: torch.Tensor,
    bans: torch.Tensor,
    num_champions: int,
) -> torch.Tensor:
    """Return [B, num_champions + 1] availability mask (1=available, 0=used or PAD)."""
    bsz = bp.size(0)
    avail = torch.ones((bsz, num_champions + 1), dtype=torch.long, device=bp.device)
    avail[:, num_champions] = 0
    used = torch.cat([bp, rp, bans], dim=1).clamp(min=0, max=num_champions)
    avail.scatter_(1, used, 0)
    avail[:, num_champions] = 0
    return avail


def compute_draft_step(
    bp: torch.Tensor, rp: torch.Tensor, bans: torch.Tensor, pad_idx: int
) -> torch.Tensor:
    """Approximate draft step index (0..19) from filled pick/ban counts."""
    n_filled = (
        (bp < pad_idx).sum(dim=1)
        + (rp < pad_idx).sum(dim=1)
        + (bans < pad_idx).sum(dim=1)
    )
    return n_filled.clamp(0, 19).long()


def compute_legacy_x_static(
    bp: torch.Tensor,
    rp: torch.Tensor,
    side: torch.Tensor,
    cross_counter_pad: torch.Tensor,
    team_syn_pad: torch.Tensor,
    num_champions: int,
) -> torch.Tensor:
    """Populate 10-col legacy X_static with leak-free [blue_syn, red_syn, counter, side] at [-4:]."""
    bsz = bp.size(0)
    device = bp.device
    bv = (bp < num_champions).float()
    rv = (rp < num_champions).float()
    bs = bp.clamp(min=0, max=num_champions)
    rs = rp.clamp(min=0, max=num_champions)

    b_syn = torch.zeros(bsz, device=device, dtype=torch.float32)
    r_syn = torch.zeros(bsz, device=device, dtype=torch.float32)
    b_cnt = torch.zeros(bsz, device=device, dtype=torch.float32)
    r_cnt = torch.zeros(bsz, device=device, dtype=torch.float32)
    for r1, r2 in ROLE_PAIRS:
        mb = bv[:, r1] * bv[:, r2]
        mr = rv[:, r1] * rv[:, r2]
        b_syn = b_syn + team_syn_pad[bs[:, r1], bs[:, r2]] * mb
        r_syn = r_syn + team_syn_pad[rs[:, r1], rs[:, r2]] * mr
        b_cnt = b_cnt + mb
        r_cnt = r_cnt + mr
    b_syn = b_syn / b_cnt.clamp_min(1.0)
    r_syn = r_syn / r_cnt.clamp_min(1.0)

    # Mean cross-lane counter (blue minus red)
    cnt_sum = torch.zeros(bsz, device=device, dtype=torch.float32)
    cnt_n = torch.zeros(bsz, device=device, dtype=torch.float32)
    for r1 in range(5):
        for r2 in range(5):
            m = bv[:, r1] * rv[:, r2]
            cnt_sum = cnt_sum + cross_counter_pad[bs[:, r1], rs[:, r2]] * m
            cnt_n = cnt_n + m
    counter = cnt_sum / cnt_n.clamp_min(1.0)

    x = torch.zeros((bsz, 10), device=device, dtype=torch.float32)
    x[:, -4] = b_syn
    x[:, -3] = r_syn
    x[:, -2] = counter
    x[:, -1] = side.float()
    return x


def sample_pick_batch(
    bp_full: torch.Tensor,
    rp_full: torch.Tensor,
    bb_full: torch.Tensor,
    rb_full: torch.Tensor,
    patch: torch.Tensor,
    region: torch.Tensor,
    tier: torch.Tensor,
    num_champions: int,
    pad_idx: int,
    any_role_prob: float = 0.20,
    gen: Optional[torch.Generator] = None,
    min_keep_prob: float = 0.0,
    max_keep_prob: float = 0.95,
    always_full_bans: bool = False,
) -> Dict[str, torch.Tensor]:
    """Create a realistic masked draft batch for pick & role prediction."""
    bsz = bp_full.size(0)
    device = bp_full.device

    target_side = torch.randint(0, 2, (bsz,), device=device, generator=gen)
    true_role = torch.randint(0, 5, (bsz,), device=device, generator=gen)
    is_blue = target_side == 1
    row_idx = torch.arange(bsz, device=device)
    target_champ = torch.where(is_blue, bp_full[row_idx, true_role], rp_full[row_idx, true_role])

    p_keep = min_keep_prob + (max_keep_prob - min_keep_prob) * torch.rand(
        (bsz, 1), device=device, generator=gen
    )
    keep_b = torch.rand((bsz, 5), device=device, generator=gen) < p_keep
    keep_r = torch.rand((bsz, 5), device=device, generator=gen) < p_keep
    rg = torch.arange(5, device=device).unsqueeze(0)
    keep_b = keep_b & ~(is_blue.unsqueeze(1) & (rg == true_role.unsqueeze(1)))
    keep_r = keep_r & ~((~is_blue).unsqueeze(1) & (rg == true_role.unsqueeze(1)))

    bp_in = torch.where(keep_b, bp_full, torch.full_like(bp_full, pad_idx))
    rp_in = torch.where(keep_r, rp_full, torch.full_like(rp_full, pad_idx))

    if always_full_bans:
        bb_in, rb_in = bb_full, rb_full
    else:
        p_kb = 0.25 + 0.75 * torch.rand((bsz, 1), device=device, generator=gen)
        kb = torch.rand((bsz, 5), device=device, generator=gen) < p_kb
        kr = torch.rand((bsz, 5), device=device, generator=gen) < p_kb
        bb_in = torch.where(kb, bb_full, torch.full_like(bb_full, pad_idx))
        rb_in = torch.where(kr, rb_full, torch.full_like(rb_full, pad_idx))
    bans_in = torch.cat([bb_in, rb_in], dim=1)

    hide_role = torch.rand((bsz,), device=device, generator=gen) < any_role_prob
    target_role = torch.where(hide_role, torch.full_like(true_role, 5), true_role)

    return {
        "blue_by_role": bp_in,
        "red_by_role": rp_in,
        "blue_bans": bb_in,
        "red_bans": rb_in,
        "bans": bans_in,
        "blue_roles_available": (bp_in >= pad_idx).long(),
        "red_roles_available": (rp_in >= pad_idx).long(),
        "champ_avail": build_availability_mask(bp_in, rp_in, bans_in, num_champions),
        "step": compute_draft_step(bp_in, rp_in, bans_in, pad_idx),
        "target_side": target_side,
        "target_role": target_role,
        "true_role": true_role,
        "target_champ": target_champ,
        "phase": torch.ones(bsz, dtype=torch.long, device=device),
        "patch": patch,
        "region": region,
        "tier": tier,
    }


def sample_ban_batch(
    bb_full: torch.Tensor,
    rb_full: torch.Tensor,
    patch: torch.Tensor,
    region: torch.Tensor,
    tier: torch.Tensor,
    num_champions: int,
    pad_idx: int,
    gen: Optional[torch.Generator] = None,
    min_keep_prob: float = 0.0,
    max_keep_prob: float = 0.90,
) -> Dict[str, torch.Tensor]:
    """Create a masked ban batch strictly from clean-ban matches."""
    bsz = bb_full.size(0)
    device = bb_full.device
    bans_full = torch.cat([bb_full, rb_full], dim=1)
    t_slot = torch.randint(0, 10, (bsz,), device=device, generator=gen)
    target_side = (t_slot < 5).long()
    target_champ = bans_full[torch.arange(bsz, device=device), t_slot]

    p_keep = min_keep_prob + (max_keep_prob - min_keep_prob) * torch.rand(
        (bsz, 1), device=device, generator=gen
    )
    keep = torch.rand((bsz, 10), device=device, generator=gen) < p_keep
    sg = torch.arange(10, device=device).unsqueeze(0)
    keep = keep & (sg != t_slot.unsqueeze(1))
    bans_in = torch.where(keep, bans_full, torch.full_like(bans_full, pad_idx))

    empty = torch.full((bsz, 5), pad_idx, dtype=torch.long, device=device)
    open_roles = torch.ones((bsz, 5), dtype=torch.long, device=device)

    return {
        "blue_by_role": empty,
        "red_by_role": empty,
        "blue_bans": bans_in[:, :5],
        "red_bans": bans_in[:, 5:],
        "bans": bans_in,
        "blue_roles_available": open_roles,
        "red_roles_available": open_roles,
        "champ_avail": build_availability_mask(empty, empty, bans_in, num_champions),
        "step": compute_draft_step(empty, empty, bans_in, pad_idx),
        "target_side": target_side,
        "target_role": torch.full((bsz,), 5, dtype=torch.long, device=device),
        "target_champ": target_champ,
        "phase": torch.zeros(bsz, dtype=torch.long, device=device),
        "patch": patch,
        "region": region,
        "tier": tier,
    }


def sample_wr_batch(
    bp_full: torch.Tensor,
    rp_full: torch.Tensor,
    bb_full: torch.Tensor,
    rb_full: torch.Tensor,
    blue_win: torch.Tensor,
    patch: torch.Tensor,
    region: torch.Tensor,
    tier: torch.Tensor,
    num_champions: int,
    pad_idx: int,
    keep_prob_min: float = 0.6,
    force_full: bool = False,
    drop_each: Optional[int] = None,
    gen: Optional[torch.Generator] = None,
) -> Dict[str, torch.Tensor]:
    """Create a batch for winrate prediction (full 10/10, late 8/10, or random partial)."""
    bsz = bp_full.size(0)
    device = bp_full.device
    if force_full:
        bp_in, rp_in = bp_full, rp_full
    elif drop_each is not None:
        bp_in, rp_in = bp_full.clone(), rp_full.clone()
        row = torch.arange(bsz, device=device)
        for _ in range(drop_each):
            bp_in[row, torch.randint(0, 5, (bsz,), device=device, generator=gen)] = pad_idx
            rp_in[row, torch.randint(0, 5, (bsz,), device=device, generator=gen)] = pad_idx
    else:
        is_full = torch.rand((bsz, 1), device=device, generator=gen) < 0.5
        p_keep = torch.where(
            is_full,
            torch.ones((bsz, 1), device=device),
            keep_prob_min + (1.0 - keep_prob_min) * torch.rand((bsz, 1), device=device, generator=gen),
        )
        kb = torch.rand((bsz, 5), device=device, generator=gen) < p_keep
        kr = torch.rand((bsz, 5), device=device, generator=gen) < p_keep
        bp_in = torch.where(kb, bp_full, torch.full_like(bp_full, pad_idx))
        rp_in = torch.where(kr, rp_full, torch.full_like(rp_full, pad_idx))

    bans_in = torch.cat([bb_full, rb_full], dim=1)
    return {
        "blue_by_role": bp_in,
        "red_by_role": rp_in,
        "blue_bans": bb_full,
        "red_bans": rb_full,
        "bans": bans_in,
        "blue_roles_available": (bp_in >= pad_idx).long(),
        "red_roles_available": (rp_in >= pad_idx).long(),
        "champ_avail": build_availability_mask(bp_in, rp_in, bans_in, num_champions),
        "step": compute_draft_step(bp_in, rp_in, bans_in, pad_idx),
        "target_side": torch.ones(bsz, dtype=torch.long, device=device),
        "target_role": torch.full((bsz,), 5, dtype=torch.long, device=device),
        "phase": torch.ones(bsz, dtype=torch.long, device=device),
        "blue_win": blue_win,
        "patch": patch,
        "region": region,
        "tier": tier,
    }
