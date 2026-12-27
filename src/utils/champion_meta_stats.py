"""
Fast Challenger dataset meta aggregator for the Champions Codex page.

Scans `data/datasets/*/*_picks_bans_*.json` and computes per-champion:
- games picked, wins, winrate (overall, blue side, red side)
- ban count, pickrate, banrate, draft presence
- 5-role play distribution [TOP, JUNGLE, MID, BOT, SUP] & primary role
- top synergies (best winrate allies) and toughest counters (lowest winrate vs enemies)

Results are memoized in-process keyed by `(region, file_count, max_mtime_ns)` so
subsequent requests take <0.1 ms while automatically refreshing when new scrape batches land.
"""

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

DATASETS_ROOT = Path("./data/datasets")
SNAPSHOT_PATH = Path("./app/backend/champions_meta_snapshot.json")

ROLE_MAP: dict[str, int] = {
    "TOP": 0,
    "JUNGLE": 1,
    "MIDDLE": 2,
    "MID": 2,
    "BOTTOM": 3,
    "BOT": 3,
    "SUPPORT": 4,
    "UTILITY": 4,
}

_CACHE_SIGNATURE: tuple[int, int] | None = None
_CACHE_DATA: dict[str, dict[str, Any]] = {}


def _discover_batch_files() -> tuple[list[tuple[str, Path]], tuple[int, int]]:
    if not DATASETS_ROOT.is_dir():
        return [], (0, 0)

    entries: list[tuple[str, Path]] = []
    max_mtime = 0
    for region_dir in sorted(DATASETS_ROOT.iterdir()):
        if not region_dir.is_dir():
            continue
        region = region_dir.name.upper()
        for fp in sorted(region_dir.glob("*_picks_bans_*.json")):
            try:
                st = fp.stat()
                if st.st_mtime_ns > max_mtime:
                    max_mtime = st.st_mtime_ns
                entries.append((region, fp))
            except OSError:
                continue

    return entries, (len(entries), max_mtime)


def _new_bucket() -> dict[str, Any]:
    return {
        "matches": 0,
        "picks": defaultdict(int),
        "wins": defaultdict(int),
        "blue_picks": defaultdict(int),
        "blue_wins": defaultdict(int),
        "red_picks": defaultdict(int),
        "red_wins": defaultdict(int),
        "bans": defaultdict(int),
        "roles": defaultdict(lambda: [0, 0, 0, 0, 0]),
        "ally_games": defaultdict(lambda: defaultdict(int)),
        "ally_wins": defaultdict(lambda: defaultdict(int)),
        "enemy_games": defaultdict(lambda: defaultdict(int)),
        "enemy_wins": defaultdict(lambda: defaultdict(int)),
    }


def _record_match(bucket: dict[str, Any], match: dict[str, Any]) -> None:
    bucket["matches"] += 1
    b_win = bool(match.get("blue_side_win"))
    b_team: list[int] = []
    r_team: list[int] = []

    for p in match.get("picks", []):
        cid = int(p.get("championId", 0))
        if cid <= 0:
            continue
        side = p.get("side")
        r_idx = ROLE_MAP.get(str(p.get("position", "")).upper(), -1)
        bucket["picks"][cid] += 1
        if r_idx >= 0:
            bucket["roles"][cid][r_idx] += 1
        if side == "blue":
            b_team.append(cid)
            bucket["blue_picks"][cid] += 1
            if b_win:
                bucket["wins"][cid] += 1
                bucket["blue_wins"][cid] += 1
        else:
            r_team.append(cid)
            bucket["red_picks"][cid] += 1
            if not b_win:
                bucket["wins"][cid] += 1
                bucket["red_wins"][cid] += 1

    banned_in_match: set[int] = set()
    for b in match.get("bans", []):
        bcid = int(b.get("championId", 0))
        if bcid > 0 and bcid not in banned_in_match:
            banned_in_match.add(bcid)
            bucket["bans"][bcid] += 1

    for team, team_won in ((b_team, b_win), (r_team, not b_win)):
        n = len(team)
        for i in range(n):
            c1 = team[i]
            ag1 = bucket["ally_games"][c1]
            aw1 = bucket["ally_wins"][c1]
            for j in range(i + 1, n):
                c2 = team[j]
                ag1[c2] += 1
                bucket["ally_games"][c2][c1] += 1
                if team_won:
                    aw1[c2] += 1
                    bucket["ally_wins"][c2][c1] += 1

    for bc in b_team:
        eg_b = bucket["enemy_games"][bc]
        ew_b = bucket["enemy_wins"][bc]
        for rc in r_team:
            eg_b[rc] += 1
            bucket["enemy_games"][rc][bc] += 1
            if b_win:
                ew_b[rc] += 1
            else:
                bucket["enemy_wins"][rc][bc] += 1


def _compute_tier(presence: float, winrate: float, games: int) -> str:
    if games < 15:
        return "C"
    # Composite Challenger strength score combining presence and winrate above 50%
    score = presence * 0.55 + max(0.0, (winrate - 0.46) * 2.4)
    if score >= 0.34 or (presence >= 0.42 and winrate >= 0.505):
        return "S+"
    if score >= 0.23 or (presence >= 0.26 and winrate >= 0.50):
        return "S"
    if score >= 0.14:
        return "A"
    if score >= 0.08:
        return "B"
    return "C"


def _finalize_bucket(
    bucket: dict[str, Any], region_key: str, available_regions: list[str]
) -> dict[str, Any]:
    total = bucket["matches"]
    if total == 0:
        return {
            "region": region_key,
            "available_regions": available_regions,
            "total_matches": 0,
            "champions": {},
        }

    min_pair_games = max(8, min(35, total // 450))
    all_cids = set(bucket["picks"].keys()) | set(bucket["bans"].keys())
    champions_out: dict[str, Any] = {}

    for cid in all_cids:
        g = bucket["picks"][cid]
        w = bucket["wins"][cid]
        bn = bucket["bans"][cid]
        bp = bucket["blue_picks"][cid]
        bw = bucket["blue_wins"][cid]
        rp = bucket["red_picks"][cid]
        rw = bucket["red_wins"][cid]
        role_counts = bucket["roles"][cid]

        wr = (w / g) if g > 0 else 0.5
        pr = g / total
        br = bn / total
        presence = min(1.0, (g + bn) / total)
        role_total = sum(role_counts)
        role_dist = (
            [round(c / role_total, 4) for c in role_counts]
            if role_total > 0
            else [0.0, 0.0, 0.0, 0.0, 0.0]
        )
        primary_role = (
            int(max(range(5), key=lambda idx: role_counts[idx]))
            if role_total > 0
            else None
        )

        # Best synergies (highest winrate with ally, smoothed with Bayesian prior)
        synergies = []
        for ally_id, pair_g in bucket["ally_games"][cid].items():
            if pair_g < min_pair_games:
                continue
            pair_w = bucket["ally_wins"][cid][ally_id]
            raw_wr = pair_w / pair_g
            smoothed = (pair_w + 4.0 * wr) / (pair_g + 4.0)
            synergies.append((smoothed, raw_wr, pair_g, ally_id))
        synergies.sort(key=lambda x: (x[0], x[2]), reverse=True)

        # Toughest counters (enemies against whom this champion has the LOWEST winrate)
        counters = []
        for enemy_id, pair_g in bucket["enemy_games"][cid].items():
            if pair_g < min_pair_games:
                continue
            pair_w = bucket["enemy_wins"][cid][enemy_id]
            raw_wr = pair_w / pair_g
            smoothed = (pair_w + 4.0 * wr) / (pair_g + 4.0)
            counters.append((smoothed, raw_wr, pair_g, enemy_id))
        counters.sort(key=lambda x: (x[0], -x[2]))

        champions_out[str(cid)] = {
            "games": g,
            "wins": w,
            "bans": bn,
            "winrate": round(wr, 4),
            "pickrate": round(pr, 4),
            "banrate": round(br, 4),
            "presence": round(presence, 4),
            "blue_games": bp,
            "blue_winrate": round(bw / bp, 4) if bp > 0 else None,
            "red_games": rp,
            "red_winrate": round(rw / rp, 4) if rp > 0 else None,
            "role_distribution": role_dist,
            "primary_role": primary_role,
            "tier": _compute_tier(presence, wr, g),
            "synergies": [
                {"champion_id": aid, "winrate": round(rwr, 4), "games": pg}
                for _, rwr, pg, aid in synergies[:4]
            ],
            "counters": [
                {"champion_id": eid, "winrate": round(rwr, 4), "games": pg}
                for _, rwr, pg, eid in counters[:4]
            ],
        }

    return {
        "region": region_key,
        "available_regions": available_regions,
        "total_matches": total,
        "champions": champions_out,
    }


def get_champions_meta_stats(region: str = "ALL") -> dict[str, Any]:
    """Return cached Challenger meta stats for ``region`` ('ALL', 'EU', 'KR', 'US', ...)."""
    global _CACHE_SIGNATURE, _CACHE_DATA

    files, sig = _discover_batch_files()
    req_region = region.upper().strip() or "ALL"

    if sig != _CACHE_SIGNATURE or not _CACHE_DATA:
        if not files and SNAPSHOT_PATH.is_file():
            try:
                snap = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
                if isinstance(snap, dict) and snap.get("champions"):
                    _CACHE_DATA = {"ALL": snap}
                    _CACHE_SIGNATURE = sig
                    return _CACHE_DATA["ALL"] if req_region == "ALL" else {
                        "region": req_region,
                        "available_regions": snap.get("available_regions", []),
                        "total_matches": 0,
                        "champions": {},
                    }
            except (OSError, ValueError):
                pass
        buckets: dict[str, dict[str, Any]] = {"ALL": _new_bucket()}
        seen_global: set[str] = set()
        seen_by_region: dict[str, set[str]] = defaultdict(set)
        regions_found: set[str] = set()

        for reg, fp in files:
            regions_found.add(reg)
            if reg not in buckets:
                buckets[reg] = _new_bucket()
            try:
                raw = json.loads(fp.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(raw, list):
                continue
            for match in raw:
                if not isinstance(match, dict):
                    continue
                mid = str(match.get("match_id") or "")
                if not mid:
                    continue
                if mid not in seen_by_region[reg]:
                    seen_by_region[reg].add(mid)
                    _record_match(buckets[reg], match)
                if mid not in seen_global:
                    seen_global.add(mid)
                    _record_match(buckets["ALL"], match)

        avail_regions = sorted(regions_found)
        _CACHE_DATA = {
            r_key: _finalize_bucket(b_val, r_key, avail_regions)
            for r_key, b_val in buckets.items()
        }
        _CACHE_SIGNATURE = sig

    if req_region in _CACHE_DATA:
        return _CACHE_DATA[req_region]
    avail = _CACHE_DATA.get("ALL", {}).get("available_regions", [])
    return {
        "region": req_region,
        "available_regions": avail,
        "total_matches": 0,
        "champions": {},
    }


def write_champions_meta_snapshot(out_path: Path | None = None) -> Path:
    """Write a compact production snapshot of ``ALL`` champion meta stats."""
    target = out_path or SNAPSHOT_PATH
    data = get_champions_meta_stats(region="ALL")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    return target
