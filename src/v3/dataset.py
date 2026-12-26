"""Clean from-scratch dataset extraction directly from raw Riot JSON files.

Replaces legacy game_states.parquet:
- Preserves exact per-pick position (TOP/JUNGLE/MIDDLE/BOTTOM/SUPPORT)
- Preserves region (EU/KR/US), tier (master/grandmaster/challenger), patch
- Preserves game_duration, game_creation, blue_side_win, missing_ban flag
- Builds a stratified v3 train/val split across (region, tier, patch, missing_ban)
- Optionally tags legacy val match_ids for apples-to-apples comparison
"""

from __future__ import annotations

import glob
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from src.utils.champions_helper import champ_id_to_idx_map, get_num_champions

ROLE_TO_IDX: Dict[str, int] = {
    "TOP": 0,
    "JUNGLE": 1,
    "MIDDLE": 2,
    "BOTTOM": 3,
    "SUPPORT": 4,
}
IDX_TO_ROLE = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "SUPPORT"]

REGION_TO_IDX: Dict[str, int] = {"EU": 0, "KR": 1, "US": 2}
IDX_TO_REGION = ["EU", "KR", "US"]

TIER_TO_IDX: Dict[str, int] = {
    "master": 0,
    "grandmaster": 1,
    "challenger": 2,
}
IDX_TO_TIER = ["master", "grandmaster", "challenger"]

DEFAULT_RAW_GLOB = "data/datasets/*/*.json"
DEFAULT_OUT_PATH = "data/v3/matches_v3.pt"
LEGACY_GAME_STATES_PATH = "data/representation/game_states.parquet"


def _parse_creation_ts(val) -> int:
    if val is None:
        return 0
    if isinstance(val, (int, float)):
        return int(val)
    s = str(val).strip()
    if not s:
        return 0
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return int(datetime.strptime(s[:19], fmt).replace(tzinfo=timezone.utc).timestamp())
        except ValueError:
            continue
    return 0


def _load_legacy_val_ids() -> set[str]:
    if not os.path.exists(LEGACY_GAME_STATES_PATH):
        return set()
    try:
        import pandas as pd

        df = pd.read_parquet(LEGACY_GAME_STATES_PATH, columns=["match_id", "is_val"])
        val_ids = set(df.loc[df["is_val"] == True, "match_id"].astype(str).unique())
        return val_ids
    except Exception:
        return set()


def build_v3_dataset(
    raw_glob: str = DEFAULT_RAW_GLOB,
    out_path: str = DEFAULT_OUT_PATH,
    val_frac: float = 0.10,
    seed: int = 42,
) -> Dict[str, object]:
    files = sorted(glob.glob(raw_glob))
    if not files:
        raise FileNotFoundError(f"No raw JSON files found matching {raw_glob}")

    id2idx = champ_id_to_idx_map()
    num_champions = get_num_champions()
    pad_idx = int(id2idx.get("PAD", num_champions))

    # First pass: collect unique matches
    seen: set[str] = set()
    rows: List[Tuple] = []
    patch_counter: Counter[str] = Counter()
    skipped_bad_roles = 0
    skipped_unknown_champ = 0
    skipped_dup = 0
    skipped_short = 0

    for fp in files:
        base = os.path.basename(fp)
        m = re.match(r"^([A-Z]+)_([a-z]+)_picks_bans_", base)
        if not m:
            continue
        reg_str, tier_str = m.group(1), m.group(2)
        if reg_str not in REGION_TO_IDX or tier_str not in TIER_TO_IDX:
            continue
        reg_idx = REGION_TO_IDX[reg_str]
        tier_idx = TIER_TO_IDX[tier_str]

        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = list(data.values())

        for d in data:
            mid = str(d.get("match_id") or "")
            if not mid:
                continue
            if mid in seen:
                skipped_dup += 1
                continue
            seen.add(mid)

            dur = float(d.get("game_duration") or 0.0)
            if dur < 10.0:
                # Filter early remakes/surrenders under 10 min for cleaner winrate signal
                skipped_short += 1
                continue

            picks = d.get("picks", [])
            if len(picks) != 10:
                skipped_bad_roles += 1
                continue

            blue_by_role = [-1] * 5
            red_by_role = [-1] * 5
            ok = True
            for p in picks:
                pos = str(p.get("position") or "").upper()
                r_idx = ROLE_TO_IDX.get(pos)
                if r_idx is None:
                    ok = False
                    break
                cid = str(p.get("championId"))
                c_idx = id2idx.get(cid)
                if c_idx is None or c_idx >= num_champions:
                    ok = False
                    skipped_unknown_champ += 1
                    break
                side = str(p.get("side") or "").lower()
                if side == "blue":
                    if blue_by_role[r_idx] != -1:
                        ok = False
                        break
                    blue_by_role[r_idx] = int(c_idx)
                elif side == "red":
                    if red_by_role[r_idx] != -1:
                        ok = False
                        break
                    red_by_role[r_idx] = int(c_idx)
                else:
                    ok = False
                    break

            if not ok or -1 in blue_by_role or -1 in red_by_role:
                skipped_bad_roles += 1
                continue

            # Parse bans (keep exact order per side, pad missing/unknown with pad_idx)
            bans = d.get("bans", [])
            blue_bans: List[int] = []
            red_bans: List[int] = []
            for b in bans:
                cid = str(b.get("championId"))
                c_idx = id2idx.get(cid, pad_idx)
                if c_idx < 0 or c_idx >= num_champions:
                    c_idx = pad_idx
                side = str(b.get("side") or "").lower()
                if side == "blue" and len(blue_bans) < 5:
                    blue_bans.append(int(c_idx))
                elif side == "red" and len(red_bans) < 5:
                    red_bans.append(int(c_idx))
            while len(blue_bans) < 5:
                blue_bans.append(pad_idx)
            while len(red_bans) < 5:
                red_bans.append(pad_idx)

            gv = str(d.get("game_version") or "unk")
            parts = gv.split(".")
            patch_str = ".".join(parts[:2]) if len(parts) >= 2 else gv
            patch_counter[patch_str] += 1

            missing_ban = 1 if d.get("missing_ban") else 0
            blue_win = 1 if d.get("blue_side_win") else 0
            created_ts = _parse_creation_ts(d.get("game_creation"))

            rows.append(
                (
                    mid,
                    blue_by_role,
                    red_by_role,
                    blue_bans,
                    red_bans,
                    reg_idx,
                    tier_idx,
                    patch_str,
                    missing_ban,
                    blue_win,
                    dur,
                    created_ts,
                )
            )

    if not rows:
        raise RuntimeError("No valid matches extracted from raw JSON files.")

    # Stable sorted patch vocabulary
    patches = sorted(patch_counter.keys())
    patch_to_idx = {p: i for i, p in enumerate(patches)}

    n = len(rows)
    match_ids: List[str] = []
    blue_picks = np.zeros((n, 5), dtype=np.int16)
    red_picks = np.zeros((n, 5), dtype=np.int16)
    blue_bans = np.zeros((n, 5), dtype=np.int16)
    red_bans = np.zeros((n, 5), dtype=np.int16)
    region = np.zeros(n, dtype=np.uint8)
    tier = np.zeros(n, dtype=np.uint8)
    patch = np.zeros(n, dtype=np.uint8)
    missing_ban = np.zeros(n, dtype=np.uint8)
    blue_win = np.zeros(n, dtype=np.uint8)
    duration = np.zeros(n, dtype=np.float32)
    creation_ts = np.zeros(n, dtype=np.int64)

    for i, r in enumerate(rows):
        mid, bp, rp, bb, rb, reg_i, tier_i, p_str, mb, bw, dur, cts = r
        match_ids.append(mid)
        blue_picks[i] = bp
        red_picks[i] = rp
        blue_bans[i] = bb
        red_bans[i] = rb
        region[i] = reg_i
        tier[i] = tier_i
        patch[i] = patch_to_idx[p_str]
        missing_ban[i] = mb
        blue_win[i] = bw
        duration[i] = dur
        creation_ts[i] = cts

    # Stratified split across (region, tier, patch, missing_ban)
    rng = np.random.default_rng(seed)
    is_val = np.zeros(n, dtype=bool)
    strata = (
        region.astype(np.int64) * 1000
        + tier.astype(np.int64) * 100
        + patch.astype(np.int64) * 2
        + missing_ban.astype(np.int64)
    )
    for s in np.unique(strata):
        idxs = np.where(strata == s)[0]
        rng.shuffle(idxs)
        n_val = max(1, int(round(len(idxs) * val_frac))) if len(idxs) >= 10 else 0
        is_val[idxs[:n_val]] = True

    legacy_val_ids = _load_legacy_val_ids()
    is_legacy_val = np.array([mid in legacy_val_ids for mid in match_ids], dtype=bool)

    payload = {
        "match_ids": match_ids,
        "blue_picks": torch.from_numpy(blue_picks),
        "red_picks": torch.from_numpy(red_picks),
        "blue_bans": torch.from_numpy(blue_bans),
        "red_bans": torch.from_numpy(red_bans),
        "region": torch.from_numpy(region),
        "tier": torch.from_numpy(tier),
        "patch": torch.from_numpy(patch),
        "missing_ban": torch.from_numpy(missing_ban),
        "blue_win": torch.from_numpy(blue_win),
        "duration": torch.from_numpy(duration),
        "creation_ts": torch.from_numpy(creation_ts),
        "is_val": torch.from_numpy(is_val),
        "is_legacy_val": torch.from_numpy(is_legacy_val),
        "patches": patches,
        "num_champions": num_champions,
        "pad_idx": pad_idx,
        "regions": IDX_TO_REGION,
        "tiers": IDX_TO_TIER,
        "roles": IDX_TO_ROLE,
        "stats": {
            "total_matches": n,
            "train_matches": int((~is_val).sum()),
            "val_matches": int(is_val.sum()),
            "clean_ban_matches": int((missing_ban == 0).sum()),
            "clean_ban_val_matches": int((is_val & (missing_ban == 0)).sum()),
            "legacy_val_matches": int(is_legacy_val.sum()),
            "blue_winrate": float(blue_win.mean()),
            "skipped_dup": skipped_dup,
            "skipped_short_under_10m": skipped_short,
            "skipped_bad_roles": skipped_bad_roles,
            "skipped_unknown_champ": skipped_unknown_champ,
            "patch_counts": dict(patch_counter),
        },
    }

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    return payload


if __name__ == "__main__":
    out = build_v3_dataset()
    print("Built data/v3/matches_v3.pt")
    print(json.dumps(out["stats"], indent=2))
    print("Patches:", out["patches"])
