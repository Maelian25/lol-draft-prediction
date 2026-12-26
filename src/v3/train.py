"""Fast vectorized training & evaluation for DraftV3Net on MPS/CUDA/CPU.

Uses on-the-fly realistic SoloQ draft state sampling (no fake TOURNAMENT_STEPS),
strictly clean-ban supervision, exact per-pick roles, and stratified validation.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from src.v3.model import DraftV3Net


def _pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _mask_used_champs(
    logits: torch.Tensor,
    bp: torch.Tensor,
    rp: torch.Tensor,
    bans: torch.Tensor,
    num_champions: int,
) -> torch.Tensor:
    """Set logits of already picked/banned champions to -1e9."""
    used = torch.cat([bp, rp, bans], dim=1)  # [B, 20]
    safe = used.clamp(min=0, max=num_champions)
    mask = torch.zeros((logits.size(0), num_champions + 1), dtype=torch.bool, device=logits.device)
    mask.scatter_(1, safe, True)
    return logits.masked_fill(mask[:, :num_champions], -1e4)


def _sample_pick_batch(
    bp_full: torch.Tensor,   # [B, 5]
    rp_full: torch.Tensor,   # [B, 5]
    bb_full: torch.Tensor,   # [B, 5]
    rb_full: torch.Tensor,   # [B, 5]
    pad_idx: int,
    any_role_prob: float = 0.20,
    gen: torch.Generator | None = None,
):
    """Create realistic masked draft states for pick & role prediction."""
    B = bp_full.size(0)
    device = bp_full.device

    # Random target side (1=blue, 0=red)
    target_side = torch.randint(0, 2, (B,), device=device, generator=gen)
    # Random target role (0..4)
    true_role = torch.randint(0, 5, (B,), device=device, generator=gen)

    # Random number of OTHER picks kept on each side
    is_blue = target_side == 1
    target_champ = torch.where(
        is_blue,
        bp_full[torch.arange(B, device=device), true_role],
        rp_full[torch.arange(B, device=device), true_role],
    )

    # Per-slot keep probability drawn uniformly per match to cover early/mid/late drafts!
    p_keep = torch.rand((B, 1), device=device, generator=gen) * 0.95
    keep_b = torch.rand((B, 5), device=device, generator=gen) < p_keep
    keep_r = torch.rand((B, 5), device=device, generator=gen) < p_keep

    # Always hide target slot
    role_grid = torch.arange(5, device=device).unsqueeze(0)
    is_target_slot = role_grid == true_role.unsqueeze(1)
    keep_b = keep_b & ~(is_blue.unsqueeze(1) & is_target_slot)
    keep_r = keep_r & ~((~is_blue).unsqueeze(1) & is_target_slot)

    bp_in = torch.where(keep_b, bp_full, torch.full_like(bp_full, pad_idx))
    rp_in = torch.where(keep_r, rp_full, torch.full_like(rp_full, pad_idx))

    # Bans: randomly keep 0..10 bans (mostly full bans since bans happen before picks)
    bans_full = torch.cat([bb_full, rb_full], dim=1)  # [B, 10]
    p_keep_ban = 0.25 + 0.75 * torch.rand((B, 1), device=device, generator=gen)
    keep_ban = torch.rand((B, 10), device=device, generator=gen) < p_keep_ban
    bans_in = torch.where(keep_ban, bans_full, torch.full_like(bans_full, pad_idx))

    # Role conditioning: 80% known target_role, 20% ANY (5)
    hide_role = torch.rand((B,), device=device, generator=gen) < any_role_prob
    target_role_in = torch.where(hide_role, torch.full_like(true_role, 5), true_role)

    return bp_in, rp_in, bans_in, target_side, target_role_in, true_role, target_champ


def _sample_ban_batch(
    bp_full: torch.Tensor,
    rp_full: torch.Tensor,
    bb_full: torch.Tensor,
    rb_full: torch.Tensor,
    pad_idx: int,
    gen: torch.Generator | None = None,
):
    """Create masked ban states (0..9 prior bans, usually 0 picks)."""
    B = bp_full.size(0)
    device = bp_full.device
    bans_full = torch.cat([bb_full, rb_full], dim=1)  # [B, 10]
    target_ban_slot = torch.randint(0, 10, (B,), device=device, generator=gen)
    target_side = (target_ban_slot < 5).long()  # 0..4 blue, 5..9 red
    target_champ = bans_full[torch.arange(B, device=device), target_ban_slot]

    # Keep random subset of OTHER bans
    p_keep = torch.rand((B, 1), device=device, generator=gen) * 0.9
    keep_ban = torch.rand((B, 10), device=device, generator=gen) < p_keep
    slot_grid = torch.arange(10, device=device).unsqueeze(0)
    keep_ban = keep_ban & (slot_grid != target_ban_slot.unsqueeze(1))
    bans_in = torch.where(keep_ban, bans_full, torch.full_like(bans_full, pad_idx))

    empty = torch.full_like(bp_full, pad_idx)
    return empty, empty, bans_in, target_side, target_champ


def _sample_wr_partial_batch(
    bp_full: torch.Tensor,
    rp_full: torch.Tensor,
    pad_idx: int,
    keep_prob_min: float = 0.6,
    gen: torch.Generator | None = None,
):
    B = bp_full.size(0)
    device = bp_full.device
    # 50% full 10/10 drafts, 50% partial drafts
    is_full = torch.rand((B, 1), device=device, generator=gen) < 0.5
    p_keep = torch.where(
        is_full,
        torch.ones((B, 1), device=device),
        keep_prob_min + (1.0 - keep_prob_min) * torch.rand((B, 1), device=device, generator=gen),
    )
    kb = torch.rand((B, 5), device=device, generator=gen) < p_keep
    kr = torch.rand((B, 5), device=device, generator=gen) < p_keep
    return (
        torch.where(kb, bp_full, torch.full_like(bp_full, pad_idx)),
        torch.where(kr, rp_full, torch.full_like(rp_full, pad_idx)),
    )


@torch.no_grad()
def evaluate(
    model: DraftV3Net,
    data: Dict[str, torch.Tensor],
    val_indices: torch.Tensor,
    device: torch.device,
    batch_size: int = 1024,
    seed: int = 123,
) -> Dict[str, float]:
    model.eval()
    C = model.num_champions
    pad_idx = model.pad_idx

    bp_all = data["blue_picks"][val_indices].long()
    rp_all = data["red_picks"][val_indices].long()
    bb_all = data["blue_bans"][val_indices].long()
    rb_all = data["red_bans"][val_indices].long()
    reg_all = data["region"][val_indices].long()
    tier_all = data["tier"][val_indices].long()
    patch_all = data["patch"][val_indices].long()
    mb_all = data["missing_ban"][val_indices].long()
    bw_all = data["blue_win"][val_indices].float()

    n = len(val_indices)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Metrics accumulators
    rp_ce_sum, rp_t1, rp_t5, rp_t10, rp_n = 0.0, 0, 0, 0, 0
    ap_ce_sum, ap_t1, ap_t5, ap_t10, ap_n = 0.0, 0, 0, 0, 0
    bn_ce_sum, bn_t1, bn_t5, bn_t10, bn_n = 0.0, 0, 0, 0, 0
    role_ok, role_n = 0, 0
    wr_preds_full, wr_targets_full = [], []
    wr_preds_late, wr_targets_late = [], []
    antisym_err = 0.0

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        bp = bp_all[start:end].to(device)
        rp = rp_all[start:end].to(device)
        bb = bb_all[start:end].to(device)
        rb = rb_all[start:end].to(device)
        reg = reg_all[start:end].to(device)
        tier = tier_all[start:end].to(device)
        patch = patch_all[start:end].to(device)
        mb = mb_all[start:end].to(device)
        bw = bw_all[start:end].to(device)
        B = end - start

        # Deterministic CPU sampling then move to device for exact cross-run reproducibility
        t_side = torch.randint(0, 2, (B,), generator=gen).to(device)
        t_role = torch.randint(0, 5, (B,), generator=gen).to(device)
        is_blue = t_side == 1
        t_champ = torch.where(
            is_blue,
            bp[torch.arange(B, device=device), t_role],
            rp[torch.arange(B, device=device), t_role],
        )

        # Evaluate realistic mid/late draft: keep 50%-90% other picks + all bans
        p_keep = (0.5 + 0.4 * torch.rand((B, 1), generator=gen)).to(device)
        kb = (torch.rand((B, 5), generator=gen).to(device) < p_keep)
        kr = (torch.rand((B, 5), generator=gen).to(device) < p_keep)
        rg = torch.arange(5, device=device).unsqueeze(0)
        kb = kb & ~(is_blue.unsqueeze(1) & (rg == t_role.unsqueeze(1)))
        kr = kr & ~((~is_blue).unsqueeze(1) & (rg == t_role.unsqueeze(1)))
        bp_in = torch.where(kb, bp, torch.full_like(bp, pad_idx))
        rp_in = torch.where(kr, rp, torch.full_like(rp, pad_idx))
        bans_full = torch.cat([bb, rb], dim=1)

        # 1. Role-conditioned Pick
        out_r = model(bp_in, rp_in, bans_full, t_side, t_role, patch, reg, tier, compute_wr=False)
        logits_r = _mask_used_champs(out_r["pick_logits"], bp_in, rp_in, bans_full, C)
        rp_ce_sum += float(F.cross_entropy(logits_r, t_champ, reduction="sum").item())
        top10_r = logits_r.topk(10, dim=-1).indices
        rp_t1 += int((top10_r[:, :1] == t_champ.unsqueeze(1)).any(dim=1).sum().item())
        rp_t5 += int((top10_r[:, :5] == t_champ.unsqueeze(1)).any(dim=1).sum().item())
        rp_t10 += int((top10_r == t_champ.unsqueeze(1)).any(dim=1).sum().item())
        rp_n += B

        # 2. Unconditional Pick (target_role=5) + Role prediction
        any_role = torch.full((B,), 5, dtype=torch.long, device=device)
        out_a = model(bp_in, rp_in, bans_full, t_side, any_role, patch, reg, tier, compute_wr=False)
        logits_a = _mask_used_champs(out_a["pick_logits"], bp_in, rp_in, bans_full, C)
        ap_ce_sum += float(F.cross_entropy(logits_a, t_champ, reduction="sum").item())
        top10_a = logits_a.topk(10, dim=-1).indices
        ap_t1 += int((top10_a[:, :1] == t_champ.unsqueeze(1)).any(dim=1).sum().item())
        ap_t5 += int((top10_a[:, :5] == t_champ.unsqueeze(1)).any(dim=1).sum().item())
        ap_t10 += int((top10_a == t_champ.unsqueeze(1)).any(dim=1).sum().item())
        ap_n += B

        # Mask already-filled roles for target_side in role_logits
        self_in = torch.where(is_blue.unsqueeze(1), bp_in, rp_in)
        r_logits = out_a["role_logits"].masked_fill(self_in < pad_idx, -1e4)
        role_ok += int((r_logits.argmax(dim=-1) == t_role).sum().item())
        role_n += B

        # 3. Clean Bans (ONLY missing_ban == 0!)
        clean_m = mb == 0
        if clean_m.any():
            bc = int(clean_m.sum().item())
            bans_c = bans_full[clean_m]
            t_slot = torch.randint(0, 10, (bc,), generator=gen).to(device)
            t_bside = (t_slot < 5).long()
            t_bchamp = bans_c[torch.arange(bc, device=device), t_slot]
            valid_b = t_bchamp < C
            if valid_b.any():
                bans_c = bans_c[valid_b]
                t_slot = t_slot[valid_b]
                t_bside = t_bside[valid_b]
                t_bchamp = t_bchamp[valid_b]
                bc = len(t_bchamp)
                # Keep first 0..9 bans excluding target slot
                p_kb = (0.3 + 0.5 * torch.rand((bc, 1), generator=gen)).to(device)
                keep_b = torch.rand((bc, 10), generator=gen).to(device) < p_kb
                sg = torch.arange(10, device=device).unsqueeze(0)
                keep_b = keep_b & (sg != t_slot.unsqueeze(1))
                bans_in_c = torch.where(keep_b, bans_c, torch.full_like(bans_c, pad_idx))
                empty = torch.full((bc, 5), pad_idx, dtype=torch.long, device=device)
                any_r = torch.full((bc,), 5, dtype=torch.long, device=device)
                out_b = model(
                    empty, empty, bans_in_c, t_bside, any_r,
                    patch[clean_m][valid_b], reg[clean_m][valid_b], tier[clean_m][valid_b],
                    compute_wr=False,
                )
                logits_b = _mask_used_champs(out_b["ban_logits"], empty, empty, bans_in_c, C)
                bn_ce_sum += float(F.cross_entropy(logits_b, t_bchamp, reduction="sum").item())
                top10_b = logits_b.topk(10, dim=-1).indices
                bn_t1 += int((top10_b[:, :1] == t_bchamp.unsqueeze(1)).any(dim=1).sum().item())
                bn_t5 += int((top10_b[:, :5] == t_bchamp.unsqueeze(1)).any(dim=1).sum().item())
                bn_t10 += int((top10_b == t_bchamp.unsqueeze(1)).any(dim=1).sum().item())
                bn_n += bc

        # 4. Full 10/10 Winrate
        t_one = torch.ones((B,), dtype=torch.long, device=device)
        out_wf = model(bp, rp, bans_full, t_one, any_role, patch, reg, tier, compute_wr=True)
        probs_f = torch.sigmoid(out_wf["wr_logit"]).detach().cpu().numpy()
        wr_preds_full.append(probs_f)
        wr_targets_full.append(bw.cpu().numpy())

        # Check exact antisymmetry on first batch
        if start == 0:
            out_sw = model(rp, bp, bans_full, torch.zeros_like(t_one), any_role, patch, reg, tier, compute_wr=True)
            diff = ((out_wf["wr_logit"] - model.wr_side_bias) + (out_sw["wr_logit"] - model.wr_side_bias)).abs().max()
            antisym_err = float(diff.item())

        # 5. Late 8/10 Winrate (drop 1 random blue + 1 random red)
        bp_l = bp.clone()
        rp_l = rp.clone()
        db = torch.randint(0, 5, (B,), generator=gen).to(device)
        dr = torch.randint(0, 5, (B,), generator=gen).to(device)
        bp_l[torch.arange(B, device=device), db] = pad_idx
        rp_l[torch.arange(B, device=device), dr] = pad_idx
        out_wl = model(bp_l, rp_l, bans_full, t_one, any_role, patch, reg, tier, compute_wr=True)
        wr_preds_late.append(torch.sigmoid(out_wl["wr_logit"]).detach().cpu().numpy())
        wr_targets_late.append(bw.cpu().numpy())

    pf = np.concatenate(wr_preds_full)
    tf = np.concatenate(wr_targets_full)
    pl = np.concatenate(wr_preds_late)
    tl = np.concatenate(wr_targets_late)
    pf_clip = np.clip(pf, 1e-6, 1.0 - 1e-6)

    return {
        "role_pick_ce": rp_ce_sum / max(rp_n, 1),
        "role_pick_top1": rp_t1 / max(rp_n, 1),
        "role_pick_top5": rp_t5 / max(rp_n, 1),
        "role_pick_top10": rp_t10 / max(rp_n, 1),
        "any_pick_ce": ap_ce_sum / max(ap_n, 1),
        "any_pick_top1": ap_t1 / max(ap_n, 1),
        "any_pick_top5": ap_t5 / max(ap_n, 1),
        "any_pick_top10": ap_t10 / max(ap_n, 1),
        "clean_ban_ce": bn_ce_sum / max(bn_n, 1),
        "clean_ban_top1": bn_t1 / max(bn_n, 1),
        "clean_ban_top5": bn_t5 / max(bn_n, 1),
        "clean_ban_top10": bn_t10 / max(bn_n, 1),
        "role_acc": role_ok / max(role_n, 1),
        "wr_full_acc": float(((pf >= 0.5) == (tf >= 0.5)).mean()),
        "wr_full_auc": float(roc_auc_score(tf, pf)),
        "wr_full_brier": float(((pf - tf) ** 2).mean()),
        "wr_full_logloss": float(-(tf * np.log(pf_clip) + (1.0 - tf) * np.log(1.0 - pf_clip)).mean()),
        "wr_late_acc": float(((pl >= 0.5) == (tl >= 0.5)).mean()),
        "wr_late_auc": float(roc_auc_score(tl, pl)),
        "antisym_err": antisym_err,
    }


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = _pick_device()
    print(f"Device: {device}")

    data = torch.load(args.matches_path, map_location="cpu", weights_only=False)
    priors = torch.load(args.priors_path, map_location="cpu", weights_only=False)

    C = int(data["num_champions"])
    pad_idx = int(data["pad_idx"])
    train_idx = torch.nonzero(~data["is_val"], as_tuple=False).squeeze(-1)
    val_idx = torch.nonzero(data["is_val"], as_tuple=False).squeeze(-1)
    clean_train_idx = torch.nonzero((~data["is_val"]) & (data["missing_ban"] == 0), as_tuple=False).squeeze(-1)
    print(f"Train={len(train_idx)} (clean_ban={len(clean_train_idx)}) | Val={len(val_idx)} | C={C}")

    model = DraftV3Net(
        num_champions=C,
        static_dim=priors["static_feats"].size(1),
        meta_dim=priors["meta_feats"].size(1),
        num_patches=len(data["patches"]),
        num_regions=len(data["regions"]),
        num_tiers=len(data["tiers"]),
        d_model=args.d_model,
        n_heads=args.n_heads,
        num_layers=args.num_layers,
        ffn_dim=args.ffn_dim,
        dropout=args.dropout,
        priors=priors,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"DraftV3Net trainable params: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(train_idx) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = min(steps_per_epoch, max(20, int(0.05 * total_steps)))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / args.save_name

    # Pre-load train tensors on CPU (tiny, ~15 MB)
    bp_all = data["blue_picks"].long()
    rp_all = data["red_picks"].long()
    bb_all = data["blue_bans"].long()
    rb_all = data["red_bans"].long()
    reg_all = data["region"].long()
    tier_all = data["tier"].long()
    patch_all = data["patch"].long()
    bw_all = data["blue_win"].float()

    best_score = -1.0
    best_metrics: Dict[str, float] = {}
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        perm = train_idx[torch.randperm(len(train_idx))]
        loss_sum, pick_l_sum, ban_l_sum, wr_l_sum, n_steps = 0.0, 0.0, 0.0, 0.0, 0

        for start in range(0, len(perm), args.batch_size):
            idx = perm[start : start + args.batch_size]
            bp = bp_all[idx].to(device)
            rp = rp_all[idx].to(device)
            bb = bb_all[idx].to(device)
            rb = rb_all[idx].to(device)
            reg = reg_all[idx].to(device)
            tier = tier_all[idx].to(device)
            patch = patch_all[idx].to(device)
            bw = bw_all[idx].to(device)
            B = len(idx)

            # Metadata dropout (10%) so model handles unknown region/tier/patch at inference
            reg_in = torch.where(torch.rand(B, device=device) < 0.1, torch.full_like(reg, model.num_regions), reg)
            tier_in = torch.where(torch.rand(B, device=device) < 0.1, torch.full_like(tier, model.num_tiers), tier)
            patch_in = torch.where(torch.rand(B, device=device) < 0.1, torch.full_like(patch, model.num_patches), patch)

            # 1. Pick + Role loss
            bp_in, rp_in, bans_in, t_side, t_role_in, true_role, t_champ = _sample_pick_batch(
                bp, rp, bb, rb, pad_idx, any_role_prob=args.any_role_prob
            )
            out_p = model(bp_in, rp_in, bans_in, t_side, t_role_in, patch_in, reg_in, tier_in, compute_wr=False)
            p_logits = _mask_used_champs(out_p["pick_logits"], bp_in, rp_in, bans_in, C)
            pick_loss = F.cross_entropy(p_logits, t_champ, label_smoothing=args.label_smoothing)

            # Role loss only when target_role is hidden (t_role_in == 5)
            role_m = t_role_in == 5
            if role_m.any():
                self_in = torch.where((t_side == 1).unsqueeze(1), bp_in, rp_in)
                r_logits = out_p["role_logits"][role_m].masked_fill(self_in[role_m] < pad_idx, -1e4)
                role_loss = F.cross_entropy(r_logits, true_role[role_m])
            else:
                role_loss = torch.tensor(0.0, device=device)

            # 2. Clean Ban loss (sampled from clean_train_idx!)
            c_idx = clean_train_idx[torch.randint(0, len(clean_train_idx), (B // 2,))]
            bp_c, rp_c = bp_all[c_idx].to(device), rp_all[c_idx].to(device)
            bb_c, rb_c = bb_all[c_idx].to(device), rb_all[c_idx].to(device)
            reg_c, tier_c, patch_c = reg_all[c_idx].to(device), tier_all[c_idx].to(device), patch_all[c_idx].to(device)
            e1, e2, bans_c_in, t_bside, t_bchamp = _sample_ban_batch(bp_c, rp_c, bb_c, rb_c, pad_idx)
            valid_b = t_bchamp < C
            if valid_b.any():
                any_rb = torch.full((int(valid_b.sum().item()),), 5, dtype=torch.long, device=device)
                out_b = model(
                    e1[valid_b], e2[valid_b], bans_c_in[valid_b],
                    t_bside[valid_b], any_rb,
                    patch_c[valid_b], reg_c[valid_b], tier_c[valid_b],
                    compute_wr=False,
                )
                b_logits = _mask_used_champs(out_b["ban_logits"], e1[valid_b], e2[valid_b], bans_c_in[valid_b], C)
                ban_loss = F.cross_entropy(b_logits, t_bchamp[valid_b], label_smoothing=args.label_smoothing)
            else:
                ban_loss = torch.tensor(0.0, device=device)

            # 3. Winrate loss (optional; default off because leak-free wr_ensemble.pt handles WR)
            if args.train_wr:
                bp_w, rp_w = _sample_wr_partial_batch(bp, rp, pad_idx, keep_prob_min=0.6)
                ones_w = torch.ones((B,), dtype=torch.long, device=device)
                any_rw = torch.full((B,), 5, dtype=torch.long, device=device)
                out_w = model(bp_w, rp_w, bans_in, ones_w, any_rw, patch_in, reg_in, tier_in, compute_wr=True)
                wr_loss = F.binary_cross_entropy_with_logits(out_w["wr_logit"], bw)
            else:
                wr_loss = torch.tensor(0.0, device=device)

            loss = pick_loss + 0.40 * ban_loss + 0.25 * role_loss + (0.5 * wr_loss if args.train_wr else 0.0)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            loss_sum += float(loss.item())
            pick_l_sum += float(pick_loss.item())
            ban_l_sum += float(ban_loss.item())
            wr_l_sum += float(wr_loss.item())
            n_steps += 1

        metrics = evaluate(model, data, val_idx, device, batch_size=1024)
        dt = time.time() - t0
        # Composite selection score: prioritize role_pick_top10 + clean_ban_top10 + any_pick_top10
        score = (
            0.55 * metrics["role_pick_top10"]
            + 0.25 * metrics["clean_ban_top10"]
            + 0.20 * metrics["any_pick_top10"]
        )
        print(
            f"Ep {epoch:02d}/{args.epochs} ({dt:.1f}s) | "
            f"TrL={loss_sum/n_steps:.4f} (P={pick_l_sum/n_steps:.3f} B={ban_l_sum/n_steps:.3f} W={wr_l_sum/n_steps:.3f}) | "
            f"RolePick@1/5/10={metrics['role_pick_top1']:.2%}/{metrics['role_pick_top5']:.2%}/{metrics['role_pick_top10']:.2%} (CE={metrics['role_pick_ce']:.3f}) | "
            f"AnyPick@10={metrics['any_pick_top10']:.2%} | "
            f"CleanBan@10={metrics['clean_ban_top10']:.2%} | "
            f"WR={metrics['wr_full_acc']:.2%} (AUC={metrics['wr_full_auc']:.4f}, Brier={metrics['wr_full_brier']:.4f}) | "
            f"LateWR={metrics['wr_late_acc']:.2%} | Role={metrics['role_acc']:.2%}"
        )

        rec = {"epoch": epoch, "score": score, "train_loss": loss_sum / n_steps, **metrics}
        history.append(rec)

        if score > best_score:
            best_score = score
            best_metrics = dict(metrics)
            ckpt = {
                "epoch": epoch - 1,
                "best_val_metric": best_score,
                "best_metrics": best_metrics,
                "model_state_dict": model.state_dict(),
                "architecture": {
                    "num_champions": C,
                    "static_dim": priors["static_feats"].size(1),
                    "meta_dim": priors["meta_feats"].size(1),
                    "num_patches": len(data["patches"]),
                    "num_regions": len(data["regions"]),
                    "num_tiers": len(data["tiers"]),
                    "d_model": args.d_model,
                    "n_heads": args.n_heads,
                    "num_layers": args.num_layers,
                    "ffn_dim": args.ffn_dim,
                    "dropout": args.dropout,
                },
                "hyperparameters": {
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "label_smoothing": args.label_smoothing,
                    "any_role_prob": args.any_role_prob,
                },
                "patches": data["patches"],
                "regions": data["regions"],
                "tiers": data["tiers"],
                "run_name": args.run_name,
            }
            torch.save(ckpt, best_path)
            if args.export_backend:
                backend_path = Path("app/backend/models/v3_model.pth")
                backend_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(ckpt, backend_path)
            print(f"  -> Saved new best (score={best_score:.5f}) to {best_path}")

    with open(out_dir / f"{args.run_name}_history.json", "w", encoding="utf-8") as f:
        json.dump({"best_score": best_score, "best_metrics": best_metrics, "history": history}, f, indent=2)
    print(f"Done. Best score={best_score:.5f}")
    print(json.dumps(best_metrics, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--matches-path", default="data/v3/matches_v3.pt")
    p.add_argument("--priors-path", default="data/v3/priors_v3.pt")
    p.add_argument("--out-dir", default="data/V3_checkpoints")
    p.add_argument("--save-name", default="best_v3.pth")
    p.add_argument("--run-name", default="draft_v3_run1")
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--ffn-dim", type=int, default=640)
    p.add_argument("--dropout", type=float, default=0.20)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--weight-decay", type=float, default=2e-2)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--any-role-prob", type=float, default=0.20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-wr", action="store_true")
    p.add_argument("--export-backend", action="store_true")
    args = p.parse_args()
    train(args)


if __name__ == "__main__":
    main()
