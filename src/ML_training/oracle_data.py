"""Leak-free role-aware priors & co-occurrence matrices for DraftOracleNet v2.

Computes strictly on TRAIN matches (50,202 matches across patches 16.23 + 16.24,
holding out the exact 9,941 legacy val matches `is_val=True` for apples-to-apples comparison):

1. Canonical role-conditional champion distribution:
   - `role_champ_prior` (5, C): log P(champ | role) with Empirical-Bayes smoothing
   - `champ_role_prior` (C+1, 5): P(role | champ) canonical [TOP, JUNGLE, MID, BOT, SUP]
2. Pointwise Mutual Information (PMI) co-occurrence matrices (smoothed, clamped):
   - `ally_pmi`  (C+1, C): how often champion c is picked WITH ally a vs independence
   - `enemy_pmi` (C+1, C): how often champion c is picked INTO enemy e vs independence
   - `ban_pick_pmi` (C+1, C): how often champion c is picked when b is banned
   - `ban_ban_pmi`  (C+1, C): how often champion c is banned alongside ban b
3. Exact Winrate Signal Matrices:
   - `synergy_eb` (C+1, C+1): Empirical-Bayes ally synergy winrate delta in [-0.5, 0.5]
   - `counter_eb` (C+1, C+1): strictly antisymmetric counter winrate delta C[a,b]=-C[b,a]
   - `lane_counter_eb` (5, C+1, C+1): direct lane-vs-lane counter (TOPvTOP, JGvJG, ...)
4. Clean ban & pick frequency priors (anti-OTP EB reliability).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch

from src.ML_training.graph_data import (
    DEFAULT_GRAPH_CACHE_PATH,
    DEFAULT_LEGACY_STATES_PATH,
    DEFAULT_MATCHES_PATH,
    ROLE_NAME_TO_IDX,
    _extract_val_match_ids,
    build_or_load_graph_dataset,
)
from src.utils.champions_helper import champ_id_to_idx_map
from src.utils.logger_config import get_logger

logger = get_logger("OracleData", "draft_training.log")

DEFAULT_ORACLE_CACHE_PATH = Path("data/representation/oracle_v2_priors.pt")


@dataclass
class OraclePriors:
    role_champ_logp: torch.Tensor     # (5, C)
    champ_role_prob: torch.Tensor     # (C+1, 5)
    pick_logp: torch.Tensor           # (C,)
    ban_logp: torch.Tensor            # (C,)
    ally_pmi: torch.Tensor            # (C+1, C)
    enemy_pmi: torch.Tensor           # (C+1, C)
    ban_pick_pmi: torch.Tensor        # (C+1, C)
    ban_ban_pmi: torch.Tensor         # (C+1, C)
    synergy_eb: torch.Tensor          # (C+1, C+1)
    counter_eb: torch.Tensor          # (C+1, C+1)
    lane_counter_eb: torch.Tensor     # (5, C+1, C+1)
    champ_eb_wr: torch.Tensor         # (C+1,)
    champ_reliability: torch.Tensor   # (C,)
    step_role_logp: torch.Tensor      # (20, 5)
    num_champions: int
    pad_idx: int


def _compute_pmi(
    cooc: np.ndarray,
    count_row: np.ndarray,
    count_col: np.ndarray,
    total_events: float,
    alpha: float = 5.0,
    clip: float = 2.5,
) -> np.ndarray:
    """Smoothed Pointwise Mutual Information PMI(a, b) = log(P(a,b) / (P(a) P(b)))."""
    c_num = cooc.shape[0]
    p_a = (count_row + alpha) / (total_events + alpha * c_num)
    p_b = (count_col + alpha) / (total_events + alpha * c_num)
    expected = np.outer(p_a, p_b) * total_events
    pmi = np.log((cooc + alpha * (expected / (total_events + 1e-6) + 1e-6)) / (expected + alpha * 1e-6 + 1e-6))
    # Simpler numerically stable shrunk PMI: log((cooc + shrink) / (expected + shrink))
    shrink = alpha * np.maximum(expected, 1.0) / (np.maximum(expected, 1.0) + 10.0) + 1.5
    pmi = np.log((cooc + shrink) / (expected + shrink))
    np.fill_diagonal(pmi, 0.0)
    return np.clip(pmi, -clip, clip).astype(np.float32)


def build_or_load_oracle_dataset(
    matches_path: Path = DEFAULT_MATCHES_PATH,
    legacy_states_path: Path = DEFAULT_LEGACY_STATES_PATH,
    graph_cache_path: Path = DEFAULT_GRAPH_CACHE_PATH,
    oracle_cache_path: Path = DEFAULT_ORACLE_CACHE_PATH,
    rebuild: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], OraclePriors]:
    """Load exact train/val tensors + rich leak-free OraclePriors."""
    train_tensors, val_tensors, graph_priors = build_or_load_graph_dataset(
        matches_path=matches_path,
        legacy_states_path=legacy_states_path,
        cache_path=graph_cache_path,
        rebuild=False,
    )

    if oracle_cache_path.exists() and not rebuild:
        logger.info("Loading cached Oracle v2 priors from %s", oracle_cache_path)
        blob = torch.load(oracle_cache_path, map_location="cpu", weights_only=False)
        return train_tensors, val_tensors, OraclePriors(**blob)

    id2idx = champ_id_to_idx_map()
    num_champs = len(id2idx) - 1
    pad_idx = int(id2idx["PAD"])

    df = pd.read_parquet(matches_path)
    val_ids = _extract_val_match_ids(legacy_states_path)
    if val_ids:
        train_df = df.loc[~df["match_id"].isin(val_ids)].reset_index(drop=True)
    else:
        train_df = df

    logger.info("Computing Oracle v2 PMI & lane-matchup priors on %d train matches...", len(train_df))

    pick_counts = np.zeros(num_champs, dtype=np.float64)
    ban_counts = np.zeros(num_champs, dtype=np.float64)
    role_champ = np.zeros((5, num_champs), dtype=np.float64)

    ally_cooc = np.zeros((num_champs, num_champs), dtype=np.float64)
    enemy_cooc = np.zeros((num_champs, num_champs), dtype=np.float64)
    bp_cooc = np.zeros((num_champs, num_champs), dtype=np.float64)
    bb_cooc = np.zeros((num_champs, num_champs), dtype=np.float64)

    lane_cnt_wins = np.zeros((5, num_champs, num_champs), dtype=np.float64)
    lane_cnt_games = np.zeros((5, num_champs, num_champs), dtype=np.float64)

    n_clean_ban_matches = 0.0
    n_matches = float(len(train_df))

    for picks, bans, blue_win, missing_ban in zip(
        train_df["picks"], train_df["bans"], train_df["blue_side_win"], train_df["missing_ban"]
    ):
        b_win = 1.0 if bool(blue_win) else 0.0
        b_by_role = [-1] * 5
        r_by_role = [-1] * 5
        b_ids = []
        r_ids = []

        for p in picks:
            c = id2idx.get(str(p["championId"]))
            if c is None or c >= num_champs:
                continue
            r = ROLE_NAME_TO_IDX.get(str(p.get("position", "")).upper(), -1)
            pick_counts[c] += 1.0
            if 0 <= r < 5:
                role_champ[r, c] += 1.0
            if p["side"] == "blue":
                b_ids.append(c)
                if 0 <= r < 5:
                    b_by_role[r] = c
            else:
                r_ids.append(c)
                if 0 <= r < 5:
                    r_by_role[r] = c

        # Ally pick co-occurrence (symmetric)
        for team in (b_ids, r_ids):
            for i in range(len(team)):
                ci = team[i]
                for j in range(i + 1, len(team)):
                    cj = team[j]
                    ally_cooc[ci, cj] += 1.0
                    ally_cooc[cj, ci] += 1.0

        # Enemy pick co-occurrence (symmetric)
        for bi in b_ids:
            for rj in r_ids:
                enemy_cooc[bi, rj] += 1.0
                enemy_cooc[rj, bi] += 1.0

        # Direct lane-vs-lane counter wins (strictly antisymmetric)
        for r in range(5):
            bc, rc = b_by_role[r], r_by_role[r]
            if bc >= 0 and rc >= 0:
                lane_cnt_games[r, bc, rc] += 1.0
                lane_cnt_games[r, rc, bc] += 1.0
                lane_cnt_wins[r, bc, rc] += b_win
                lane_cnt_wins[r, rc, bc] += (1.0 - b_win)

        # Clean bans only for ban PMI & ban frequencies
        if not bool(missing_ban):
            n_clean_ban_matches += 1.0
            all_bans = []
            for b in bans:
                c = id2idx.get(str(b["championId"]))
                if c is not None and c < num_champs:
                    all_bans.append(c)
                    ban_counts[c] += 1.0
            all_picks = b_ids + r_ids
            for bi in all_bans:
                for pi in all_picks:
                    bp_cooc[bi, pi] += 1.0
            for i in range(len(all_bans)):
                for j in range(i + 1, len(all_bans)):
                    bb_cooc[all_bans[i], all_bans[j]] += 1.0
                    bb_cooc[all_bans[j], all_bans[i]] += 1.0

    # Role-conditional log priors (smooth low-sample noise)
    role_champ_prob = (role_champ + 0.5) / (role_champ.sum(axis=1, keepdims=True) + 0.5 * num_champs)
    role_champ_logp = np.log(role_champ_prob + 1e-9).astype(np.float32)

    champ_role_prob = np.zeros((num_champs + 1, 5), dtype=np.float32)
    champ_role_prob[:num_champs] = (
        (role_champ.T + 0.5) / (role_champ.T.sum(axis=1, keepdims=True) + 2.5)
    ).astype(np.float32)

    pick_logp = np.log((pick_counts + 1.0) / (pick_counts.sum() + num_champs)).astype(np.float32)
    ban_logp = np.log((ban_counts + 1.0) / (ban_counts.sum() + num_champs)).astype(np.float32)

    # Smoothed PMI matrices padded with 0 row for PAD
    def _pad_pmi(mat: np.ndarray) -> np.ndarray:
        out = np.zeros((num_champs + 1, num_champs), dtype=np.float32)
        out[:num_champs] = mat
        return out

    ally_pmi = _pad_pmi(
        _compute_pmi(ally_cooc, pick_counts * 0.4, pick_counts, max(1.0, n_matches * 2.0), alpha=4.0)
    )
    enemy_pmi = _pad_pmi(
        _compute_pmi(enemy_cooc, pick_counts * 0.5, pick_counts, max(1.0, n_matches * 2.0), alpha=4.0)
    )
    # Ban->Pick & Ban->Ban PMI
    p_pick = (pick_counts + 2.0) / (pick_counts.sum() + 2.0 * num_champs)
    p_ban = (ban_counts + 2.0) / (ban_counts.sum() + 2.0 * num_champs)
    exp_bp = np.outer(p_ban, p_pick) * max(1.0, bp_cooc.sum())
    bp_pmi_raw = np.clip(np.log((bp_cooc + 4.0) / (exp_bp + 4.0)), -2.0, 2.0).astype(np.float32)
    np.fill_diagonal(bp_pmi_raw, 0.0)
    ban_pick_pmi = _pad_pmi(bp_pmi_raw)

    exp_bb = np.outer(p_ban, p_ban) * max(1.0, bb_cooc.sum())
    bb_pmi_raw = np.clip(np.log((bb_cooc + 4.0) / (exp_bb + 4.0)), -2.0, 2.0).astype(np.float32)
    np.fill_diagonal(bb_pmi_raw, 0.0)
    ban_ban_pmi = _pad_pmi(bb_pmi_raw)

    # Direct lane-vs-lane antisymmetric counter matrix (5, C+1, C+1)
    lane_cnt_eb = np.zeros((5, num_champs + 1, num_champs + 1), dtype=np.float32)
    shrink_lane = 20.0
    for r in range(5):
        inner = (lane_cnt_wins[r] + 0.5 * shrink_lane) / (lane_cnt_games[r] + shrink_lane) - 0.5
        inner = 0.5 * (inner - inner.T)
        np.fill_diagonal(inner, 0.0)
        lane_cnt_eb[r, :num_champs, :num_champs] = inner.astype(np.float32)

    # Empirical step -> role log prior from train_tensors
    st = train_tensors["step"].numpy()
    yr = train_tensors["y_role"].numpy()
    ph = train_tensors["phase"].numpy()
    step_role_counts = np.full((20, 5), 1.0, dtype=np.float64)
    for s in range(6, 20):
        m = (ph == 1) & (st == s) & (yr >= 0) & (yr < 5)
        if m.any():
            for r in range(5):
                step_role_counts[s, r] += float((yr[m] == r).sum())
    step_role_prob = step_role_counts / step_role_counts.sum(axis=1, keepdims=True)
    step_role_logp = np.log(step_role_prob + 1e-9).astype(np.float32)

    reliability = (pick_counts / (pick_counts + 120.0)).astype(np.float32)
    champ_eb_wr = graph_priors.meta_prior[:, 0].clone().float()

    payload = {
        "role_champ_logp": torch.from_numpy(role_champ_logp),
        "champ_role_prob": torch.from_numpy(champ_role_prob),
        "pick_logp": torch.from_numpy(pick_logp),
        "ban_logp": torch.from_numpy(ban_logp),
        "ally_pmi": torch.from_numpy(ally_pmi),
        "enemy_pmi": torch.from_numpy(enemy_pmi),
        "ban_pick_pmi": torch.from_numpy(ban_pick_pmi),
        "ban_ban_pmi": torch.from_numpy(ban_ban_pmi),
        "synergy_eb": graph_priors.synergy_matrix.clone().float(),
        "counter_eb": graph_priors.counter_matrix.clone().float(),
        "lane_counter_eb": torch.from_numpy(lane_cnt_eb),
        "champ_eb_wr": champ_eb_wr,
        "champ_reliability": torch.from_numpy(reliability),
        "step_role_logp": torch.from_numpy(step_role_logp),
        "num_champions": num_champs,
        "pad_idx": pad_idx,
    }

    oracle_cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, oracle_cache_path)
    logger.info("Saved Oracle v2 priors cache to %s", oracle_cache_path)
    return train_tensors, val_tensors, OraclePriors(**payload)
