"""Unified inference helper for DraftV3Net + leak-free LOO+OneHot-Role Winrate Ensemble.

Handles both:
- Role-explicit drafts (each pick carries its role index 0..4)
- Legacy role-less drafts (auto-assigns picks to distinct roles via max-likelihood
  assignment using train-computed P(role | champion))
"""

from __future__ import annotations

from itertools import permutations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.training.features import ROLE_PAIRS
from src.ML_models.draft_v3 import DraftV3Net


def assign_picks_to_roles(
    champ_idxs: Sequence[int],
    p_role_given_champ: np.ndarray,
    num_champions: int,
    pad_idx: int,
    explicit_roles: Optional[Sequence[Optional[int]]] = None,
) -> List[int]:
    """Place up to 5 champion indices into canonical [TOP, JGL, MID, BOT, SUP] slots."""
    slots = [pad_idx] * 5
    used_roles: set[int] = set()
    unassigned: List[int] = []

    for i, c in enumerate(champ_idxs):
        if i >= 5:
            break
        if c < 0 or c >= num_champions:
            continue
        r = explicit_roles[i] if (explicit_roles is not None and i < len(explicit_roles)) else None
        if r is not None and 0 <= int(r) < 5 and int(r) not in used_roles:
            slots[int(r)] = int(c)
            used_roles.add(int(r))
        else:
            unassigned.append(int(c))

    if not unassigned:
        return slots

    open_roles = [r for r in range(5) if r not in used_roles]
    if len(unassigned) > len(open_roles):
        unassigned = unassigned[: len(open_roles)]

    # Exact optimal assignment over <= 5! = 120 permutations
    best_score = -1e9
    best_perm = tuple(open_roles[: len(unassigned)])
    for perm in permutations(open_roles, len(unassigned)):
        sc = 0.0
        for c, r in zip(unassigned, perm):
            sc += float(np.log(max(float(p_role_given_champ[c, r]), 1e-6)))
        if sc > best_score:
            best_score = sc
            best_perm = perm

    for c, r in zip(unassigned, best_perm):
        slots[r] = c
    return slots


def compute_ensemble_winrate(
    blue_by_role: Sequence[int],
    red_by_role: Sequence[int],
    wr_ens: Dict[str, torch.Tensor],
) -> Tuple[float, float, float]:
    """Return (blue_winrate, red_winrate, blue_logit) from leak-free WR ensemble."""
    C = int(wr_ens["num_champions"])
    bp = [int(c) for c in blue_by_role[:5]]
    rp = [int(c) for c in red_by_role[:5]]

    bv = [1.0 if 0 <= c < C else 0.0 for c in bp]
    rv = [1.0 if 0 <= c < C else 0.0 for c in rp]
    bs = [c if 0 <= c < C else 0 for c in bp]
    rs = [c if 0 <= c < C else 0 for c in rp]

    wr_role = wr_ens["wr_role_mat"].numpy()
    lane = wr_ens["lane_mat"].float().numpy()
    cross = wr_ens["cross_mat"].float().numpy()
    syn = wr_ens["syn_mat"].float().numpy()
    duo = wr_ens["duo_mat"].float().numpy()
    oh = wr_ens["onehot_coef"].numpy()

    wr_d = 0.0
    lc = 0.0
    oh_logit = float(wr_ens["onehot_intercept"])
    for r in range(5):
        wr_d += wr_role[r, bs[r]] * bv[r] - wr_role[r, rs[r]] * rv[r]
        lc += lane[r, bs[r], rs[r]] * (bv[r] * rv[r])
        oh_logit += oh[r, bs[r]] * bv[r] - oh[r, rs[r]] * rv[r]

    xc = 0.0
    for r1 in range(5):
        for r2 in range(5):
            xc += cross[bs[r1], rs[r2]] * (bv[r1] * rv[r2])
    xc /= 5.0

    ts = 0.0
    ds = 0.0
    for k, (r1, r2) in enumerate(ROLE_PAIRS):
        mb = bv[r1] * bv[r2]
        mr = rv[r1] * rv[r2]
        ts += syn[bs[r1], bs[r2]] * mb - syn[rs[r1], rs[r2]] * mr
        ds += duo[k, bs[r1], bs[r2]] * mb - duo[k, rs[r1], rs[r2]] * mr

    coef = wr_ens["loo_coef"].numpy()
    loo_logit = float(wr_ens["loo_intercept"]) + float(
        coef[0] * wr_d + coef[1] * lc + coef[2] * xc + coef[3] * ts + coef[4] * ds
    )
    w = float(wr_ens.get("blend_weight_loo", 0.5))
    logit = w * loo_logit + (1.0 - w) * oh_logit
    blue_wr = float(1.0 / (1.0 + np.exp(-logit)))
    return blue_wr, 1.0 - blue_wr, logit


def predict_v3(
    model: DraftV3Net,
    blue_picks: Sequence[int],
    red_picks: Sequence[int],
    blue_bans: Sequence[int],
    red_bans: Sequence[int],
    next_side: int,
    next_phase: int,
    target_role: Optional[int] = None,
    blue_pick_roles: Optional[Sequence[Optional[int]]] = None,
    red_pick_roles: Optional[Sequence[Optional[int]]] = None,
    otp_penalty: float = 0.18,
    wr_boost: float = 0.12,
    wr_ensemble: Optional[Dict[str, torch.Tensor]] = None,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (champ_logits[1, C], role_logits[1, 5], wr_logit[1]) matching legacy backend contract."""
    C = model.num_champions
    pad_idx = model.pad_idx
    p_rc = model.p_role_given_champ.detach().cpu().numpy()

    b_slots = assign_picks_to_roles(blue_picks, p_rc, C, pad_idx, blue_pick_roles)
    r_slots = assign_picks_to_roles(red_picks, p_rc, C, pad_idx, red_pick_roles)

    bans_list: List[int] = []
    for lst in (blue_bans, red_bans):
        for c in lst:
            if len(bans_list) >= 10:
                break
            if 0 <= int(c) < C:
                bans_list.append(int(c))
    while len(bans_list) < 10:
        bans_list.append(pad_idx)

    tr = int(target_role) if (target_role is not None and 0 <= int(target_role) < 5) else 5

    bp_t = torch.tensor([b_slots], dtype=torch.long, device=device)
    rp_t = torch.tensor([r_slots], dtype=torch.long, device=device)
    bans_t = torch.tensor([bans_list], dtype=torch.long, device=device)
    ts_t = torch.tensor([1 if int(next_side) == 1 else 0], dtype=torch.long, device=device)
    tr_t = torch.tensor([tr], dtype=torch.long, device=device)

    with torch.no_grad():
        out = model(
            bp_t,
            rp_t,
            bans_t,
            ts_t,
            tr_t,
            compute_wr=(wr_ensemble is None),
            otp_penalty=otp_penalty,
            wr_boost=wr_boost,
        )

    is_ban = int(next_phase) == 0
    champ_logits = out["ban_logits"] if is_ban else out["pick_logits"]
    role_logits = out["role_logits"]

    # Mask already filled roles for the acting side so suggested role is always open
    acting_slots = b_slots if int(next_side) == 1 else r_slots
    rl = role_logits.clone()
    for r in range(5):
        if acting_slots[r] < C:
            rl[0, r] = -1e4

    if wr_ensemble is not None:
        _, _, blue_logit = compute_ensemble_winrate(b_slots, r_slots, wr_ensemble)
        wr_logit = torch.tensor([blue_logit], dtype=torch.float32, device=device)
    else:
        wr_logit = out["wr_logit"]

    return champ_logits, rl, wr_logit
