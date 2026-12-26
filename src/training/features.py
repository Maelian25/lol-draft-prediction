"""Leak-free domain-grounded priors, matchup matrices, and DDragon features for DraftV3.

Strictly computed on the TRAIN split (`~is_val`) only.
Exports `data/v3/priors_v3.pt` containing:
- base_wr[C], role_base_wr[5, C], wr_ci_lower[C], role_wr_ci_lower[5, C]
- pick_count[C], role_pick_count[5, C], ban_count[C]
- p_pick_given_role[5, C], p_role_given_champ[C, 5], p_clean_ban[C]
- p_pick_role_patch[P, 5, C], p_pick_role_region[3, 5, C], p_pick_role_tier[3, 5, C]
- lane_counter[5, C, C]       (strictly antisymmetric: delta WR of blue c1 vs red c2 in same role)
- cross_counter[C, C]         (strictly antisymmetric: delta WR across all 25 role pairs)
- team_synergy[C, C]          (strictly symmetric: delta WR when c1 & c2 on same team)
- role_pair_synergy[10, C, C] (strictly symmetric: delta WR for each unordered role pair)
- static_feats[C, F]          (normalized DDragon attributes + tags)
- meta_feats[C, M]            (train-only pick/ban/wr/ci/role-entropy features)
- side_wr_prior[3, 3, P]      (smoothed blue WR by region, tier, patch)
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from src.utils.champions_helper import champ_id_to_idx_map

DEFAULT_MATCHES_PATH = "data/v3/matches_v3.pt"
DEFAULT_OUT_PATH = "data/v3/priors_v3.pt"
DDRAGON_CACHE_PATH = "data/representation/ddragon_champions_cache.json"

# 10 unordered role pairs (r1 < r2)
ROLE_PAIRS = [(i, j) for i in range(5) for j in range(i + 1, 5)]
ROLE_PAIR_TO_IDX = {(i, j): k for k, (i, j) in enumerate(ROLE_PAIRS)}

TAG_VOCAB = ["Fighter", "Tank", "Mage", "Assassin", "Marksman", "Support"]
STAT_KEYS = [
    "hp",
    "hpperlevel",
    "mp",
    "mpperlevel",
    "movespeed",
    "armor",
    "armorperlevel",
    "spellblock",
    "spellblockperlevel",
    "attackrange",
    "hpregen",
    "hpregenperlevel",
    "mpregen",
    "mpregenperlevel",
    "attackdamage",
    "attackdamageperlevel",
    "attackspeed",
    "attackspeedperlevel",
]
INFO_KEYS = ["attack", "defense", "magic", "difficulty"]


def _wilson_lower_bound(wins: np.ndarray, total: np.ndarray, z: float = 1.645) -> np.ndarray:
    """95% one-sided Wilson score lower bound for winrate (anti-OTP reliability)."""
    n = np.maximum(total, 1e-6)
    p = wins / n
    denom = 1.0 + (z * z) / n
    center = p + (z * z) / (2.0 * n)
    rad = z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)
    lb = (center - rad) / denom
    return np.where(total > 0, lb, 0.5).astype(np.float32)


def _load_static_features(num_champions: int) -> tuple[np.ndarray, List[str]]:
    id2idx = champ_id_to_idx_map()
    feat_names = (
        [f"tag_{t}" for t in TAG_VOCAB]
        + [f"info_{k}" for k in INFO_KEYS]
        + [f"stat_{k}" for k in STAT_KEYS]
        + ["is_ranged", "is_ap_bias", "is_ad_bias"]
    )
    feats = np.zeros((num_champions, len(feat_names)), dtype=np.float32)

    if not os.path.exists(DDRAGON_CACHE_PATH):
        return feats, feat_names

    with open(DDRAGON_CACHE_PATH, "r", encoding="utf-8") as f:
        dd = json.load(f)

    data = dd.get("data", dd)
    for champ_info in data.values():
        key = str(champ_info.get("key", ""))
        idx = id2idx.get(key)
        if idx is None or idx >= num_champions:
            continue
        col = 0
        tags = set(champ_info.get("tags", []))
        for t in TAG_VOCAB:
            feats[idx, col] = 1.0 if t in tags else 0.0
            col += 1
        info = champ_info.get("info", {})
        for k in INFO_KEYS:
            feats[idx, col] = float(info.get(k, 0.0)) / 10.0
            col += 1
        stats = champ_info.get("stats", {})
        for k in STAT_KEYS:
            feats[idx, col] = float(stats.get(k, 0.0))
            col += 1
        atk_range = float(stats.get("attackrange", 175.0))
        feats[idx, col] = 1.0 if atk_range >= 325.0 else 0.0
        col += 1
        magic = float(info.get("magic", 0.0))
        attack = float(info.get("attack", 0.0))
        feats[idx, col] = 1.0 if magic > attack else 0.0
        col += 1
        feats[idx, col] = 1.0 if attack > magic else 0.0

    # Standardize continuous stat columns (indices 10..27)
    start_s = len(TAG_VOCAB) + len(INFO_KEYS)
    end_s = start_s + len(STAT_KEYS)
    sub = feats[:, start_s:end_s]
    mean = sub.mean(axis=0, keepdims=True)
    std = np.maximum(sub.std(axis=0, keepdims=True), 1e-6)
    feats[:, start_s:end_s] = (sub - mean) / std
    return feats, feat_names


def build_v3_priors(
    matches_path: str = DEFAULT_MATCHES_PATH,
    out_path: str = DEFAULT_OUT_PATH,
) -> Dict[str, torch.Tensor]:
    ds = torch.load(matches_path, map_location="cpu", weights_only=False)
    C = int(ds["num_champions"])
    P = len(ds["patches"])
    R = len(ds["regions"])
    T = len(ds["tiers"])

    train_mask = ~ds["is_val"].numpy()
    bp = ds["blue_picks"].numpy()[train_mask].astype(np.int64)  # [N, 5]
    rp = ds["red_picks"].numpy()[train_mask].astype(np.int64)   # [N, 5]
    bb = ds["blue_bans"].numpy()[train_mask].astype(np.int64)   # [N, 5]
    rb = ds["red_bans"].numpy()[train_mask].astype(np.int64)    # [N, 5]
    reg = ds["region"].numpy()[train_mask].astype(np.int64)     # [N]
    tier = ds["tier"].numpy()[train_mask].astype(np.int64)      # [N]
    patch = ds["patch"].numpy()[train_mask].astype(np.int64)    # [N]
    mb = ds["missing_ban"].numpy()[train_mask].astype(np.int64) # [N]
    bw = ds["blue_win"].numpy()[train_mask].astype(np.float32)  # [N]
    rw = 1.0 - bw
    N = len(bw)
    global_blue_wr = float(bw.mean())

    # 1. Pick counts & win counts (overall and by role)
    role_pick_cnt = np.zeros((5, C), dtype=np.float64)
    role_win_cnt = np.zeros((5, C), dtype=np.float64)
    role_pick_patch = np.zeros((P, 5, C), dtype=np.float64)
    role_pick_region = np.zeros((R, 5, C), dtype=np.float64)
    role_pick_tier = np.zeros((T, 5, C), dtype=np.float64)

    for r in range(5):
        np.add.at(role_pick_cnt[r], bp[:, r], 1.0)
        np.add.at(role_pick_cnt[r], rp[:, r], 1.0)
        np.add.at(role_win_cnt[r], bp[:, r], bw)
        np.add.at(role_win_cnt[r], rp[:, r], rw)

        for p_i in range(P):
            pm = patch == p_i
            if pm.any():
                np.add.at(role_pick_patch[p_i, r], bp[pm, r], 1.0)
                np.add.at(role_pick_patch[p_i, r], rp[pm, r], 1.0)
        for reg_i in range(R):
            rm = reg == reg_i
            if rm.any():
                np.add.at(role_pick_region[reg_i, r], bp[rm, r], 1.0)
                np.add.at(role_pick_region[reg_i, r], rp[rm, r], 1.0)
        for t_i in range(T):
            tm = tier == t_i
            if tm.any():
                np.add.at(role_pick_tier[t_i, r], bp[tm, r], 1.0)
                np.add.at(role_pick_tier[t_i, r], rp[tm, r], 1.0)

    pick_cnt = role_pick_cnt.sum(axis=0)
    win_cnt = role_win_cnt.sum(axis=0)

    # Bayesian-shrunk base WRs
    base_wr = ((win_cnt + 50.0 * 0.5) / (pick_cnt + 50.0)).astype(np.float32)
    role_base_wr = ((role_win_cnt + 40.0 * base_wr[None, :]) / (role_pick_cnt + 40.0)).astype(np.float32)
    wr_ci_lower = _wilson_lower_bound(win_cnt, pick_cnt)
    role_wr_ci_lower = _wilson_lower_bound(role_win_cnt, role_pick_cnt)

    # Smoothed pick probabilities
    alpha_pick = 1.0
    p_pick_given_role = ((role_pick_cnt + alpha_pick) / (role_pick_cnt.sum(axis=1, keepdims=True) + alpha_pick * C)).astype(np.float32)
    p_role_given_champ = ((role_pick_cnt.T + 2.0) / (pick_cnt[:, None] + 10.0)).astype(np.float32)

    p_pick_role_patch = ((role_pick_patch + alpha_pick) / (role_pick_patch.sum(axis=2, keepdims=True) + alpha_pick * C)).astype(np.float32)
    p_pick_role_region = ((role_pick_region + alpha_pick) / (role_pick_region.sum(axis=2, keepdims=True) + alpha_pick * C)).astype(np.float32)
    p_pick_role_tier = ((role_pick_tier + alpha_pick) / (role_pick_tier.sum(axis=2, keepdims=True) + alpha_pick * C)).astype(np.float32)

    # 2. Clean ban prior (STRICTLY missing_ban == 0!)
    clean_m = mb == 0
    ban_cnt = np.zeros(C, dtype=np.float64)
    if clean_m.any():
        bb_c = bb[clean_m].reshape(-1)
        rb_c = rb[clean_m].reshape(-1)
        np.add.at(ban_cnt, bb_c[bb_c < C], 1.0)
        np.add.at(ban_cnt, rb_c[rb_c < C], 1.0)
    p_clean_ban = ((ban_cnt + 1.0) / (ban_cnt.sum() + C)).astype(np.float32)

    # Context-specific side WR bias (region, tier, patch)
    side_wr_prior = np.full((R, T, P), global_blue_wr, dtype=np.float32)
    for r_i in range(R):
        for t_i in range(T):
            for p_i in range(P):
                m = (reg == r_i) & (tier == t_i) & (patch == p_i)
                cnt = float(m.sum())
                if cnt > 0:
                    side_wr_prior[r_i, t_i, p_i] = (float(bw[m].sum()) + 200.0 * global_blue_wr) / (cnt + 200.0)

    # 3. Lane-vs-Lane direct counter matrix [5, C, C] (strictly antisymmetric)
    # Positive value [r, a, b] => champion a beats champion b in role r
    lane_cnt = np.zeros((5, C, C), dtype=np.float64)
    lane_win = np.zeros((5, C, C), dtype=np.float64)
    # Center match outcomes around global_blue_wr to remove side bias from matchup signal!
    bw_centered = (bw - global_blue_wr).astype(np.float64)  # >0 when blue outperformed side avg
    for r in range(5):
        b_c = bp[:, r]
        r_c = rp[:, r]
        np.add.at(lane_cnt[r], (b_c, r_c), 1.0)
        np.add.at(lane_win[r], (b_c, r_c), bw_centered)
        # Symmetry: red champ beating blue champ = -bw_centered
        np.add.at(lane_cnt[r], (r_c, b_c), 1.0)
        np.add.at(lane_win[r], (r_c, b_c), -bw_centered)

    # Residualize against each champion's role base WR delta
    lane_counter = np.zeros((5, C, C), dtype=np.float32)
    m_lane = 25.0
    for r in range(5):
        wr_r = role_base_wr[r] - 0.5  # [C]
        expected_diff = wr_r[:, None] - wr_r[None, :]
        # Shrunk observed excess minus expected individual diff
        obs_diff = lane_win[r] / np.maximum(lane_cnt[r], 1.0)
        shrunk = ((lane_cnt[r] * (obs_diff - expected_diff)) / (lane_cnt[r] + m_lane))
        # Enforce exact antisymmetry
        lane_counter[r] = (0.5 * (shrunk - shrunk.T)).astype(np.float32)

    # 4. Cross-lane counter matrix [C, C] (strictly antisymmetric)
    cross_cnt = np.zeros((C, C), dtype=np.float64)
    cross_win = np.zeros((C, C), dtype=np.float64)
    for r1 in range(5):
        b_c = bp[:, r1]
        for r2 in range(5):
            r_c = rp[:, r2]
            np.add.at(cross_cnt, (b_c, r_c), 1.0)
            np.add.at(cross_win, (b_c, r_c), bw_centered)
            np.add.at(cross_cnt, (r_c, b_c), 1.0)
            np.add.at(cross_win, (r_c, b_c), -bw_centered)
    wr_all = base_wr - 0.5
    exp_cross = wr_all[:, None] - wr_all[None, :]
    obs_cross = cross_win / np.maximum(cross_cnt, 1.0)
    shrunk_cross = (cross_cnt * (obs_cross - exp_cross)) / (cross_cnt + 50.0)
    cross_counter = (0.5 * (shrunk_cross - shrunk_cross.T)).astype(np.float32)

    # 5. Team synergy [C, C] & Role-pair duo synergy [10, C, C] (strictly symmetric)
    syn_cnt = np.zeros((10, C, C), dtype=np.float64)
    syn_win = np.zeros((10, C, C), dtype=np.float64)
    rw_centered = -bw_centered
    for k, (r1, r2) in enumerate(ROLE_PAIRS):
        b1, b2 = bp[:, r1], bp[:, r2]
        r_1, r_2 = rp[:, r1], rp[:, r2]
        np.add.at(syn_cnt[k], (b1, b2), 1.0)
        np.add.at(syn_win[k], (b1, b2), bw_centered)
        np.add.at(syn_cnt[k], (r_1, r_2), 1.0)
        np.add.at(syn_win[k], (r_1, r_2), rw_centered)

    role_pair_synergy = np.zeros((10, C, C), dtype=np.float32)
    m_duo = 30.0
    for k, (r1, r2) in enumerate(ROLE_PAIRS):
        # Symmetrize counts & wins so [a,b] == [b,a]
        cnt_sym = syn_cnt[k] + syn_cnt[k].T
        win_sym = syn_win[k] + syn_win[k].T
        # Expected combined delta
        exp_sym = 0.5 * (
            (role_base_wr[r1] - 0.5)[:, None] + (role_base_wr[r2] - 0.5)[None, :]
            + (role_base_wr[r2] - 0.5)[:, None] + (role_base_wr[r1] - 0.5)[None, :]
        )
        obs_sym = win_sym / np.maximum(cnt_sym, 1.0)
        shrunk_sym = (cnt_sym * (obs_sym - exp_sym)) / (cnt_sym + m_duo)
        role_pair_synergy[k] = (0.5 * (shrunk_sym + shrunk_sym.T)).astype(np.float32)

    tot_syn_cnt = (syn_cnt + syn_cnt.transpose(0, 2, 1)).sum(axis=0)
    tot_syn_win = (syn_win + syn_win.transpose(0, 2, 1)).sum(axis=0)
    exp_tot = wr_all[:, None] + wr_all[None, :]
    obs_tot = tot_syn_win / np.maximum(tot_syn_cnt, 1.0)
    shrunk_tot = (tot_syn_cnt * (obs_tot - exp_tot)) / (tot_syn_cnt + 50.0)
    team_synergy = (0.5 * (shrunk_tot + shrunk_tot.T)).astype(np.float32)

    # 6. Static DDragon features + train meta features
    static_feats, static_names = _load_static_features(C)
    # Role entropy (flexibility score)
    p_rc = np.clip(p_role_given_champ, 1e-6, 1.0)
    role_entropy = -(p_rc * np.log(p_rc)).sum(axis=1) / math.log(5.0)
    pick_rate = pick_cnt / max(N * 2.0, 1.0)
    ban_rate = ban_cnt / max(float(clean_m.sum()) * 2.0, 1.0)

    meta_feats = np.column_stack(
        [
            base_wr - 0.5,
            wr_ci_lower - 0.5,
            np.log1p(pick_cnt) / 12.0,
            pick_rate * 10.0,
            ban_rate * 10.0,
            role_entropy,
            p_role_given_champ,  # 5 cols
        ]
    ).astype(np.float32)

    payload: Dict[str, object] = {
        "num_champions": C,
        "num_patches": P,
        "num_regions": R,
        "num_tiers": T,
        "global_blue_wr": global_blue_wr,
        "base_wr": torch.from_numpy(base_wr),
        "role_base_wr": torch.from_numpy(role_base_wr),
        "wr_ci_lower": torch.from_numpy(wr_ci_lower),
        "role_wr_ci_lower": torch.from_numpy(role_wr_ci_lower),
        "pick_count": torch.from_numpy(pick_cnt.astype(np.float32)),
        "role_pick_count": torch.from_numpy(role_pick_cnt.astype(np.float32)),
        "ban_count": torch.from_numpy(ban_cnt.astype(np.float32)),
        "p_pick_given_role": torch.from_numpy(p_pick_given_role),
        "p_role_given_champ": torch.from_numpy(p_role_given_champ),
        "p_clean_ban": torch.from_numpy(p_clean_ban),
        "p_pick_role_patch": torch.from_numpy(p_pick_role_patch),
        "p_pick_role_region": torch.from_numpy(p_pick_role_region),
        "p_pick_role_tier": torch.from_numpy(p_pick_role_tier),
        "side_wr_prior": torch.from_numpy(side_wr_prior),
        "lane_counter": torch.from_numpy(lane_counter).half(),
        "cross_counter": torch.from_numpy(cross_counter).half(),
        "team_synergy": torch.from_numpy(team_synergy).half(),
        "role_pair_synergy": torch.from_numpy(role_pair_synergy).half(),
        "static_feats": torch.from_numpy(static_feats),
        "meta_feats": torch.from_numpy(meta_feats),
        "static_names": static_names,
        "role_pairs": ROLE_PAIRS,
    }

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    return payload


if __name__ == "__main__":
    p = build_v3_priors()
    print("Built data/v3/priors_v3.pt")
    print(f"global_blue_wr={p['global_blue_wr']:.4f}")
    print(f"lane_counter shape={tuple(p['lane_counter'].shape)} std={p['lane_counter'].float().std():.5f} max={p['lane_counter'].float().abs().max():.4f}")
    print(f"cross_counter shape={tuple(p['cross_counter'].shape)} std={p['cross_counter'].float().std():.5f}")
    print(f"team_synergy shape={tuple(p['team_synergy'].shape)} std={p['team_synergy'].float().std():.5f}")
    print(f"role_pair_synergy shape={tuple(p['role_pair_synergy'].shape)} std={p['role_pair_synergy'].float().std():.5f}")
    print(f"static_feats={tuple(p['static_feats'].shape)} meta_feats={tuple(p['meta_feats'].shape)}")
    print("Done.")
