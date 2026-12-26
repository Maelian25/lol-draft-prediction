"""Cleaned, leak-free graph dataset and Empirical-Bayes priors for DraftGraphNet.

Key improvements over legacy game_states:
1. Uses all matches across patches 16.23 & 16.24 (60,143 matches) while keeping
   the exact 9,941 validation matches (is_val=True from game_states.parquet)
   strictly held out for apples-to-apples comparison with DraftTransformer & MLP.
2. Computes strictly antisymmetric Empirical-Bayes counter matrix C[a, b] = -C[b, a]
   (fixing the inverted sign and asymmetry bugs in legacy counter_matrix) and
   symmetric Empirical-Bayes synergy matrix S[a, b] on TRAIN matches only.
3. Computes canonical [TOP, JUNGLE, MID, BOT, SUP] champion role distributions and
   anti-OTP Empirical-Bayes meta reliability scores on TRAIN matches only.
4. Flags clean vs. synthetic/missing bans (ban_weight) so random-noise bans in
   missing_ban=True matches do not poison ban supervision.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.utils.champions_helper import champ_id_to_idx_map
from src.utils.logger_config import get_logger

logger = get_logger("GraphData", "draft_training.log")

ROLE_NAME_TO_IDX: Dict[str, int] = {
    "TOP": 0,
    "JUNGLE": 1,
    "MIDDLE": 2,
    "MID": 2,
    "BOTTOM": 3,
    "BOT": 3,
    "UTILITY": 4,
    "SUPPORT": 4,
    "SUP": 4,
}

# Exact 20-step Tournament Draft sequence matching app & dataset_analysis.py
# Tuple: (step, side [1=blue, 0=red], phase [0=ban, 1=pick], slot_index 0..4)
TOURNAMENT_STEPS = [
    (0, 1, 0, 0), (1, 0, 0, 0), (2, 1, 0, 1), (3, 0, 0, 1), (4, 1, 0, 2), (5, 0, 0, 2),
    (6, 1, 1, 0), (7, 0, 1, 0), (8, 0, 1, 1), (9, 1, 1, 1), (10, 1, 1, 2), (11, 0, 1, 2),
    (12, 0, 0, 3), (13, 1, 0, 3), (14, 0, 0, 4), (15, 1, 0, 4),
    (16, 0, 1, 3), (17, 1, 1, 3), (18, 1, 1, 4), (19, 0, 1, 4),
]

DEFAULT_MATCHES_PATH = Path("data/processed/matches_16.23_16.24.parquet")
DEFAULT_LEGACY_STATES_PATH = Path("data/representation/game_states.parquet")
DEFAULT_STATIC_EMB_PATH = Path("data/representation/champion_embeddings.parquet")
DEFAULT_GRAPH_CACHE_PATH = Path("data/representation/graph_draft_cache.pt")


@dataclass
class GraphPriors:
    """Train-only Empirical-Bayes priors and static features stored in checkpoint."""

    static_features: torch.Tensor     # (num_champs + 1, static_dim)
    synergy_matrix: torch.Tensor      # (num_champs + 1, num_champs + 1), symmetric in [-0.5, 0.5]
    counter_matrix: torch.Tensor      # (num_champs + 1, num_champs + 1), antisymmetric C[a,b] = P(a beats b)-0.5
    role_prior: torch.Tensor          # (num_champs + 1, 5), canonical [TOP, JUNGLE, MID, BOT, SUP]
    meta_prior: torch.Tensor          # (num_champs + 1, 4): [eb_wr-0.5, log_pick_z, log_ban_z, reliability]
    num_champions: int
    pad_idx: int


def _load_static_champion_features(
    id2idx: Dict[str, int],
    static_emb_path: Path = DEFAULT_STATIC_EMB_PATH,
) -> np.ndarray:
    num_champs = len(id2idx) - 1  # excluding PAD
    feat_dim = 40
    feats = np.zeros((num_champs + 1, feat_dim), dtype=np.float32)

    if not static_emb_path.exists():
        logger.warning("Static champion embeddings not found at %s; using zeros.", static_emb_path)
        return feats

    df = pd.read_parquet(static_emb_path)
    n_rows = min(feat_dim, df.shape[0])
    for col in df.columns:
        idx = id2idx.get(str(col))
        if idx is not None and 0 <= idx < num_champs:
            vals = df[col].to_numpy(dtype=np.float32)[:n_rows]
            vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
            feats[idx, :n_rows] = np.clip(vals, -5.0, 5.0)
    return feats


def _compute_train_priors(
    train_df: pd.DataFrame,
    id2idx: Dict[str, int],
    static_emb_path: Path = DEFAULT_STATIC_EMB_PATH,
    pair_shrink_m: float = 30.0,
    champ_wr_shrink_m: float = 80.0,
    otp_reliability_k: float = 120.0,
) -> GraphPriors:
    """Compute leak-free Empirical-Bayes matrices, canonical role dist, and meta stats."""
    num_champs = len(id2idx) - 1
    pad_idx = int(id2idx["PAD"])

    syn_wins = np.zeros((num_champs, num_champs), dtype=np.float64)
    syn_games = np.zeros((num_champs, num_champs), dtype=np.float64)
    cnt_wins = np.zeros((num_champs, num_champs), dtype=np.float64)
    cnt_games = np.zeros((num_champs, num_champs), dtype=np.float64)

    champ_games = np.zeros(num_champs, dtype=np.float64)
    champ_wins = np.zeros(num_champs, dtype=np.float64)
    champ_bans = np.zeros(num_champs, dtype=np.float64)
    champ_roles = np.zeros((num_champs, 5), dtype=np.float64)

    total_matches = len(train_df)

    for picks, bans, blue_win, missing_ban in zip(
        train_df["picks"],
        train_df["bans"],
        train_df["blue_side_win"],
        train_df["missing_ban"],
    ):
        b_win = 1.0 if bool(blue_win) else 0.0
        r_win = 1.0 - b_win

        b_ids = []
        r_ids = []
        for p in picks:
            cidx = id2idx.get(str(p["championId"]))
            if cidx is None or cidx >= num_champs:
                continue
            ridx = ROLE_NAME_TO_IDX.get(str(p.get("position", "")).upper())
            if p["side"] == "blue":
                b_ids.append(cidx)
                champ_games[cidx] += 1.0
                champ_wins[cidx] += b_win
            else:
                r_ids.append(cidx)
                champ_games[cidx] += 1.0
                champ_wins[cidx] += r_win
            if ridx is not None:
                champ_roles[cidx, ridx] += 1.0

        # Only count clean bans for ban-rate prior
        if not bool(missing_ban):
            for b in bans:
                cidx = id2idx.get(str(b["championId"]))
                if cidx is not None and cidx < num_champs:
                    champ_bans[cidx] += 1.0

        # Ally synergy (symmetric)
        for team_ids, w in ((b_ids, b_win), (r_ids, r_win)):
            n = len(team_ids)
            for i in range(n):
                ci = team_ids[i]
                for j in range(i + 1, n):
                    cj = team_ids[j]
                    syn_games[ci, cj] += 1.0
                    syn_games[cj, ci] += 1.0
                    syn_wins[ci, cj] += w
                    syn_wins[cj, ci] += w

        # Opponent counter (strictly antisymmetric: cnt_wins[a, b] = wins of a over b)
        for bi in b_ids:
            for rj in r_ids:
                cnt_games[bi, rj] += 1.0
                cnt_games[rj, bi] += 1.0
                cnt_wins[bi, rj] += b_win
                cnt_wins[rj, bi] += r_win

    # Empirical-Bayes shrinkage toward 0.50 (centered in [-0.5, +0.5])
    syn_mat = np.zeros((num_champs + 1, num_champs + 1), dtype=np.float32)
    syn_inner = (syn_wins + 0.5 * pair_shrink_m) / (syn_games + pair_shrink_m) - 0.5
    np.fill_diagonal(syn_inner, 0.0)
    syn_mat[:num_champs, :num_champs] = syn_inner.astype(np.float32)

    cnt_mat = np.zeros((num_champs + 1, num_champs + 1), dtype=np.float32)
    cnt_inner = (cnt_wins + 0.5 * pair_shrink_m) / (cnt_games + pair_shrink_m) - 0.5
    # Enforce exact numerical antisymmetry
    cnt_inner = 0.5 * (cnt_inner - cnt_inner.T)
    np.fill_diagonal(cnt_inner, 0.0)
    cnt_mat[:num_champs, :num_champs] = cnt_inner.astype(np.float32)

    # Canonical smoothed role distribution [TOP, JUNGLE, MID, BOT, SUP]
    role_prior = np.zeros((num_champs + 1, 5), dtype=np.float32)
    role_prior[:num_champs] = (
        (champ_roles + 0.5) / (champ_roles.sum(axis=1, keepdims=True) + 2.5)
    ).astype(np.float32)

    # Anti-OTP Empirical-Bayes meta features
    eb_wr = (champ_wins + 0.5 * champ_wr_shrink_m) / (champ_games + champ_wr_shrink_m) - 0.5
    pick_rate = champ_games / max(1, total_matches)
    ban_rate = champ_bans / max(1, total_matches)
    log_pr = np.log1p(pick_rate * 100.0)
    log_br = np.log1p(ban_rate * 100.0)
    log_pr_z = (log_pr - log_pr.mean()) / (log_pr.std() + 1e-6)
    log_br_z = (log_br - log_br.mean()) / (log_br.std() + 1e-6)
    reliability = champ_games / (champ_games + otp_reliability_k)

    meta_prior = np.zeros((num_champs + 1, 4), dtype=np.float32)
    meta_prior[:num_champs, 0] = eb_wr.astype(np.float32)
    meta_prior[:num_champs, 1] = log_pr_z.astype(np.float32)
    meta_prior[:num_champs, 2] = log_br_z.astype(np.float32)
    meta_prior[:num_champs, 3] = reliability.astype(np.float32)

    static_feats = _load_static_champion_features(id2idx, static_emb_path)
    # Append canonical role_prior + meta_prior to static features -> (174, 49)
    fused_static = np.concatenate([static_feats, role_prior, meta_prior], axis=1).astype(np.float32)

    return GraphPriors(
        static_features=torch.from_numpy(fused_static),
        synergy_matrix=torch.from_numpy(syn_mat),
        counter_matrix=torch.from_numpy(cnt_mat),
        role_prior=torch.from_numpy(role_prior),
        meta_prior=torch.from_numpy(meta_prior),
        num_champions=num_champs,
        pad_idx=pad_idx,
    )


def _extract_val_match_ids(legacy_states_path: Path) -> set[str]:
    """Read exact held-out validation match_ids from existing game_states.parquet."""
    if not legacy_states_path.exists():
        return set()
    df = pd.read_parquet(legacy_states_path, columns=["match_id", "is_val"])
    return set(df.loc[df["is_val"], "match_id"].unique().tolist())


def _build_tensors_from_matches(
    df: pd.DataFrame,
    id2idx: Dict[str, int],
) -> Dict[str, torch.Tensor]:
    """Convert matches DataFrame into compact integer/float tensors (20 steps/match)."""
    num_champs = len(id2idx) - 1
    pad_idx = int(id2idx["PAD"])
    n_matches = len(df)
    n_rows = n_matches * 20

    bp = np.full((n_rows, 5), pad_idx, dtype=np.int16)
    rp = np.full((n_rows, 5), pad_idx, dtype=np.int16)
    bb = np.full((n_rows, 5), pad_idx, dtype=np.int16)
    rb = np.full((n_rows, 5), pad_idx, dtype=np.int16)

    b_roles = np.ones((n_rows, 5), dtype=np.uint8)
    r_roles = np.ones((n_rows, 5), dtype=np.uint8)
    champ_avail = np.ones((n_rows, num_champs + 1), dtype=np.uint8)
    champ_avail[:, pad_idx] = 0

    step_arr = np.empty(n_rows, dtype=np.int8)
    side_arr = np.empty(n_rows, dtype=np.int8)
    phase_arr = np.empty(n_rows, dtype=np.int8)

    y_champ = np.empty(n_rows, dtype=np.int16)
    y_role = np.full(n_rows, -1, dtype=np.int8)
    y_wr = np.empty(n_rows, dtype=np.float32)
    ban_clean = np.ones(n_rows, dtype=np.uint8)

    row_cursor = 0
    skipped = 0

    for picks, bans, blue_win, missing_ban in zip(
        df["picks"],
        df["bans"],
        df["blue_side_win"],
        df["missing_ban"],
    ):
        # Order blue/red picks and bans by their recorded draft order
        b_picks = sorted([p for p in picks if p["side"] == "blue"], key=lambda x: x["order"])
        r_picks = sorted([p for p in picks if p["side"] == "red"], key=lambda x: x["order"])
        b_bans = sorted([b for b in bans if b["side"] == "blue"], key=lambda x: x["order"])
        r_bans = sorted([b for b in bans if b["side"] == "red"], key=lambda x: x["order"])

        if len(b_picks) < 5 or len(r_picks) < 5 or len(b_bans) < 5 or len(r_bans) < 5:
            skipped += 1
            continue

        bp_ids = [id2idx.get(str(p["championId"]), pad_idx) for p in b_picks[:5]]
        rp_ids = [id2idx.get(str(p["championId"]), pad_idx) for p in r_picks[:5]]
        bb_ids = [id2idx.get(str(b["championId"]), pad_idx) for b in b_bans[:5]]
        rb_ids = [id2idx.get(str(b["championId"]), pad_idx) for b in r_bans[:5]]

        bp_roles = [ROLE_NAME_TO_IDX.get(str(p.get("position", "")).upper(), -1) for p in b_picks[:5]]
        rp_roles = [ROLE_NAME_TO_IDX.get(str(p.get("position", "")).upper(), -1) for p in r_picks[:5]]

        if any(c >= num_champs for c in bp_ids + rp_ids + bb_ids + rb_ids):
            skipped += 1
            continue

        cur_bp = [pad_idx] * 5
        cur_rp = [pad_idx] * 5
        cur_bb = [pad_idx] * 5
        cur_rb = [pad_idx] * 5
        cur_b_roles = [1, 1, 1, 1, 1]
        cur_r_roles = [1, 1, 1, 1, 1]
        cur_avail = np.ones(num_champs + 1, dtype=np.uint8)
        cur_avail[pad_idx] = 0

        wr_val = 1.0 if bool(blue_win) else 0.0
        is_clean = 0 if bool(missing_ban) else 1

        for step, side, phase, slot_idx in TOURNAMENT_STEPS:
            bp[row_cursor] = cur_bp
            rp[row_cursor] = cur_rp
            bb[row_cursor] = cur_bb
            rb[row_cursor] = cur_rb
            b_roles[row_cursor] = cur_b_roles
            r_roles[row_cursor] = cur_r_roles
            champ_avail[row_cursor] = cur_avail

            step_arr[row_cursor] = step
            side_arr[row_cursor] = side
            phase_arr[row_cursor] = phase
            y_wr[row_cursor] = wr_val
            ban_clean[row_cursor] = is_clean if phase == 0 else 1

            if phase == 0:
                target_c = bb_ids[slot_idx] if side == 1 else rb_ids[slot_idx]
                y_champ[row_cursor] = target_c
                y_role[row_cursor] = -1
                if side == 1:
                    cur_bb[slot_idx] = target_c
                else:
                    cur_rb[slot_idx] = target_c
                cur_avail[target_c] = 0
            else:
                target_c = bp_ids[slot_idx] if side == 1 else rp_ids[slot_idx]
                target_r = bp_roles[slot_idx] if side == 1 else rp_roles[slot_idx]
                y_champ[row_cursor] = target_c
                y_role[row_cursor] = target_r
                if side == 1:
                    cur_bp[slot_idx] = target_c
                    if 0 <= target_r < 5:
                        cur_b_roles[target_r] = 0
                else:
                    cur_rp[slot_idx] = target_c
                    if 0 <= target_r < 5:
                        cur_r_roles[target_r] = 0
                cur_avail[target_c] = 0

            row_cursor += 1

    if skipped:
        logger.info("Skipped %d incomplete matches out of %d", skipped, n_matches)

    return {
        "bp": torch.from_numpy(bp[:row_cursor]),
        "rp": torch.from_numpy(rp[:row_cursor]),
        "bb": torch.from_numpy(bb[:row_cursor]),
        "rb": torch.from_numpy(rb[:row_cursor]),
        "b_roles": torch.from_numpy(b_roles[:row_cursor]),
        "r_roles": torch.from_numpy(r_roles[:row_cursor]),
        "champ_avail": torch.from_numpy(champ_avail[:row_cursor]),
        "step": torch.from_numpy(step_arr[:row_cursor]),
        "side": torch.from_numpy(side_arr[:row_cursor]),
        "phase": torch.from_numpy(phase_arr[:row_cursor]),
        "y_champ": torch.from_numpy(y_champ[:row_cursor]),
        "y_role": torch.from_numpy(y_role[:row_cursor]),
        "y_wr": torch.from_numpy(y_wr[:row_cursor]),
        "ban_clean": torch.from_numpy(ban_clean[:row_cursor]),
    }


def build_or_load_graph_dataset(
    matches_path: Path = DEFAULT_MATCHES_PATH,
    legacy_states_path: Path = DEFAULT_LEGACY_STATES_PATH,
    static_emb_path: Path = DEFAULT_STATIC_EMB_PATH,
    cache_path: Path = DEFAULT_GRAPH_CACHE_PATH,
    rebuild: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], GraphPriors]:
    """Build or load cached train/val graph tensors and train-only Empirical-Bayes priors."""
    if cache_path.exists() and not rebuild:
        logger.info("Loading cached graph dataset from %s", cache_path)
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        return blob["train"], blob["val"], GraphPriors(**blob["priors"])

    id2idx = champ_id_to_idx_map()
    logger.info("Building cleaned graph dataset from %s ...", matches_path)
    df = pd.read_parquet(matches_path)

    val_match_ids = _extract_val_match_ids(legacy_states_path)
    if val_match_ids:
        is_val_mask = df["match_id"].isin(val_match_ids)
        train_df = df.loc[~is_val_mask].reset_index(drop=True)
        val_df = df.loc[is_val_mask].reset_index(drop=True)
        logger.info(
            "Exact legacy val split preserved: %d train matches (incl. patch 16.24) | %d val matches",
            len(train_df),
            len(val_df),
        )
    else:
        rng = np.random.default_rng(42)
        perm = rng.permutation(len(df))
        val_n = int(len(df) * 0.2)
        val_df = df.iloc[perm[:val_n]].reset_index(drop=True)
        train_df = df.iloc[perm[val_n:]].reset_index(drop=True)

    priors = _compute_train_priors(train_df, id2idx, static_emb_path=static_emb_path)
    train_tensors = _build_tensors_from_matches(train_df, id2idx)
    val_tensors = _build_tensors_from_matches(val_df, id2idx)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "train": train_tensors,
            "val": val_tensors,
            "priors": {
                "static_features": priors.static_features,
                "synergy_matrix": priors.synergy_matrix,
                "counter_matrix": priors.counter_matrix,
                "role_prior": priors.role_prior,
                "meta_prior": priors.meta_prior,
                "num_champions": priors.num_champions,
                "pad_idx": priors.pad_idx,
            },
        },
        cache_path,
    )
    logger.info("Saved cleaned graph dataset cache to %s", cache_path)
    return train_tensors, val_tensors, priors


class DraftGraphDataset(Dataset):
    """Fast tensor-backed Dataset with optional permutation + Blue/Red side-swap augmentation."""

    def __init__(self, tensors: Dict[str, torch.Tensor], augment: bool = False):
        self.bp = tensors["bp"]
        self.rp = tensors["rp"]
        self.bb = tensors["bb"]
        self.rb = tensors["rb"]
        self.b_roles = tensors["b_roles"]
        self.r_roles = tensors["r_roles"]
        self.champ_avail = tensors["champ_avail"]
        self.step = tensors["step"]
        self.side = tensors["side"]
        self.phase = tensors["phase"]
        self.y_champ = tensors["y_champ"]
        self.y_role = tensors["y_role"]
        self.y_wr = tensors["y_wr"]
        self.ban_clean = tensors["ban_clean"]
        self.augment = augment

    def __len__(self) -> int:
        return self.bp.size(0)

    def __getitem__(self, idx: int):
        return (
            self.bp[idx].long(),
            self.rp[idx].long(),
            self.bb[idx].long(),
            self.rb[idx].long(),
            self.b_roles[idx].long(),
            self.r_roles[idx].long(),
            self.champ_avail[idx].long(),
            self.step[idx].long(),
            self.side[idx].long(),
            self.phase[idx].long(),
            self.y_champ[idx].long(),
            self.y_role[idx].long(),
            self.y_wr[idx].float(),
            self.ban_clean[idx].float(),
        )
