from collections import deque
import json
import os
import threading
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse
import uuid
import requests
import time
from datetime import datetime
import random
import pandas as pd

from src.utils.api_key_helper import (
    get_api_key,
    invalidate_api_key_cache,
    wait_for_new_key,
)
from src.utils.logger_config import get_logger
from src.utils.champions_helper import get_champions_id_name_map

# Riot Dev Key limits: 20 req / 1s and 100 req / 120s (keep a small safety margin)
SHORT_WINDOW_SEC = 1.0
SHORT_LIMIT = 18
LONG_WINDOW_SEC = 120.0
LONG_LIMIT = 95

logger = get_logger("DataHelper", "data_helper.log")

_thread_local = threading.local()


class _SlidingWindowRateLimiter:
    """Thread-safe sliding-window rate limiter respecting Riot's 1s and 120s limits."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._short_calls: deque[float] = deque()
        self._long_calls: deque[float] = deque()

    def acquire(self, stop_event: Optional[threading.Event] = None) -> bool:
        while True:
            if stop_event is not None and stop_event.is_set():
                return False

            wait_for = 0.0
            with self._lock:
                now = time.monotonic()
                while (
                    self._short_calls and now - self._short_calls[0] >= SHORT_WINDOW_SEC
                ):
                    self._short_calls.popleft()
                while self._long_calls and now - self._long_calls[0] >= LONG_WINDOW_SEC:
                    self._long_calls.popleft()

                if (
                    len(self._short_calls) < SHORT_LIMIT
                    and len(self._long_calls) < LONG_LIMIT
                ):
                    self._short_calls.append(now)
                    self._long_calls.append(now)
                    return True

                if len(self._short_calls) >= SHORT_LIMIT:
                    wait_for = max(
                        wait_for, SHORT_WINDOW_SEC - (now - self._short_calls[0])
                    )
                if len(self._long_calls) >= LONG_LIMIT:
                    wait_for = max(
                        wait_for, LONG_WINDOW_SEC - (now - self._long_calls[0])
                    )

            sleep_sec = min(max(wait_for, 0.05), 5.0)
            if stop_event is not None:
                if stop_event.wait(timeout=sleep_sec):
                    return False
            else:
                time.sleep(sleep_sec)


_limiters_lock = threading.Lock()
_rate_limiters: Dict[str, _SlidingWindowRateLimiter] = {}


def _get_rate_limiter(url: str) -> _SlidingWindowRateLimiter:
    """Return a dedicated sliding-window rate limiter per Riot API host/region."""
    host = urlparse(url).netloc or "default"
    with _limiters_lock:
        limiter = _rate_limiters.get(host)
        if limiter is None:
            limiter = _SlidingWindowRateLimiter()
            _rate_limiters[host] = limiter
        return limiter


def _get_session() -> requests.Session:
    session = getattr(_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        _thread_local.session = session
    return session


def get_existing_match_ids(save_dir: str) -> Set[str]:
    """Scan already-scraped JSON files in ``save_dir`` and return known match IDs."""
    known: Set[str] = set()
    if not os.path.isdir(save_dir):
        return known
    for fname in os.listdir(save_dir):
        if not fname.endswith(".json"):
            continue
        fpath = os.path.join(save_dir, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                records = json.load(f)
            if isinstance(records, list):
                for rec in records:
                    mid = rec.get("match_id")
                    if mid:
                        known.add(str(mid))
        except Exception:
            continue
    return known


def _sleep_or_stop(seconds: float, stop_event: Optional[threading.Event]) -> bool:
    """Sleep for ``seconds``, returning True immediately if ``stop_event`` is set."""
    if stop_event is not None:
        return stop_event.wait(timeout=seconds)
    time.sleep(seconds)
    return False


def _is_stopped(stop_event: Optional[threading.Event]) -> bool:
    return stop_event is not None and stop_event.is_set()


def _handle_non_ok_response(
    resp: requests.Response,
    attempt: int,
    stop_event: Optional[threading.Event],
) -> bool:
    """Handle non-200 HTTP responses. Return True to retry, False to stop."""
    if resp.status_code == 404:
        return False

    if resp.status_code == 429:
        delay = float(resp.headers.get("Retry-After", 5)) + random.uniform(0.2, 0.8)
        logger.warning(f"Rate limited (429). Sleeping for {delay:.1f}s...")
        return not _sleep_or_stop(delay, stop_event)

    if resp.status_code in (401, 403):
        logger.error("API key expired or invalid. Waiting for update...")
        invalidate_api_key_cache()
        new_key = wait_for_new_key(stop_event=stop_event)
        return not (new_key is None and _is_stopped(stop_event))

    logger.error(f"Error {resp.status_code} : {resp.text[:200]}")
    return not _sleep_or_stop(min(2 * (attempt + 1), 10), stop_event)


def riot_request(
    url,
    max_retries=5,
    stop_event: Optional[threading.Event] = None,
):
    """Make a Riot API request with rate limiting, session pooling, and key reload."""
    session = _get_session()
    for attempt in range(max_retries):
        if _is_stopped(stop_event):
            return None

        api_key = get_api_key(stop_event=stop_event)
        if not api_key:
            if not _is_stopped(stop_event):
                logger.error("No key available.")
            return None

        if not _get_rate_limiter(url).acquire(stop_event=stop_event):
            return None
        try:
            resp = session.get(url=url, headers={"X-Riot-Token": api_key}, timeout=15)
        except requests.RequestException as e:
            if _is_stopped(stop_event):
                return None
            logger.error(f"Network error: {e}. Retrying in 3s...")
            if _sleep_or_stop(3, stop_event):
                return None
            continue

        if resp.status_code == 200:
            return resp.json()

        if not _handle_non_ok_response(resp, attempt, stop_event):
            return None

    logger.critical("Max retries reached. Giving up.")
    return None


def save_json_to_dir(
    data: Any, dir: str, region: str, idx: int, elo: str
) -> Optional[str]:
    """Save a json scrapped into a directory proper to elo and region"""
    tmp_filename: Optional[str] = None
    try:
        region_dir = os.path.join(dir, region)
        os.makedirs(region_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        suffix = uuid.uuid4().hex[:4]
        filename = os.path.join(
            region_dir, f"{region}_{elo}_picks_bans_{timestamp}_{suffix}.json"
        )
        tmp_filename = f"{filename}.tmp"

        with open(tmp_filename, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_filename, filename)
        logger.info(f"Saved {len(data)} matches to {filename} (total={idx})")
        return filename
    except IOError as e:
        logger.error(f"Failed to write in file : {e}")
        if tmp_filename and os.path.exists(tmp_filename):
            try:
                os.remove(tmp_filename)
            except OSError:
                pass
        return None

    except Exception as e:
        logger.error(f"Unexpected error when saving : {e}")
        if tmp_filename and os.path.exists(tmp_filename):
            try:
                os.remove(tmp_filename)
            except OSError:
                pass
        return None


def shuffle_picks_order_with_weights(picks, weights=[0.5, 0.7, 0.6, 0.2, 0.2]):
    """Shuffle picks order to make data more realistic since
    there is no way to get pick order from api"""
    blue_side_picks = []
    red_side_picks = []

    # Create teams from each side
    for p in picks:
        entry = {"order": p["order"], "position": p["position"]}

        (
            blue_side_picks.append(entry)
            if p["side"] == "blue"
            else red_side_picks.append(entry)
        )

    # Internal functions to shuffle sides
    def shuffle_side(side_picks):
        n = len(side_picks)

        shuffled_indices = sorted(
            range(n), key=lambda i: random.random() ** (weights[i])
        )

        new_side_picks = [
            {
                "order": new_order + 1,
                "position": side_picks[position]["position"],
            }
            for new_order, position in enumerate(shuffled_indices)
        ]

        return new_side_picks

    new_blue_side_picks = shuffle_side(blue_side_picks)
    new_red_side_picks = shuffle_side(red_side_picks)

    new_blue_side = []
    new_red_side = []
    for p in picks:
        for obj in new_blue_side_picks:
            if obj["position"] == p["position"] and p["side"] == "blue":
                new_blue_side.append(
                    {
                        "side": p["side"],
                        "championId": p["championId"],
                        "position": p["position"],
                        "order": obj["order"],
                    }
                )
                new_blue_side.sort(key=lambda x: x["order"])
        for obj in new_red_side_picks:
            if obj["position"] == p["position"] and p["side"] == "red":
                new_red_side.append(
                    {
                        "side": p["side"],
                        "championId": p["championId"],
                        "position": p["position"],
                        "order": obj["order"],
                    }
                )
                new_red_side.sort(key=lambda x: x["order"])

    return new_blue_side + new_red_side


def load_scrapped_data(save_path, regionId, elo) -> Tuple[pd.DataFrame, bool]:
    """Load and concatenate all valid batch JSON files for ``(regionId, elo)``."""
    if not os.path.exists(save_path):
        logger.warning("The directory doesn't exist")
        return pd.DataFrame(), False

    data_files = sorted(
        f
        for f in os.listdir(save_path)
        if f.endswith(".json") and f.startswith(f"{regionId}_{elo}")
    )
    if not data_files:
        logger.warning("No file found in the directory")
        return pd.DataFrame(), False

    all_matches: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    loaded_files = 0

    for f in data_files:
        full_path = os.path.join(save_path, f)
        try:
            with open(full_path, "r", encoding="utf-8") as file:
                records = json.load(file)
        except Exception as e:
            logger.error(f"Error while trying to read file {f} : {e}")
            continue

        if not isinstance(records, list):
            logger.warning(f"Skipping {f}: expected a JSON list of matches.")
            continue

        loaded_files += 1
        for rec in records:
            if not isinstance(rec, dict):
                continue
            mid = rec.get("match_id")
            if mid is not None:
                mid_str = str(mid)
                if mid_str in seen_ids:
                    continue
                seen_ids.add(mid_str)
            all_matches.append(rec)

    if not all_matches:
        logger.info("Did not find a proper file")
        return pd.DataFrame(), False

    logger.info(
        f"Loaded {len(all_matches)} unique matches across {loaded_files} file(s) "
        f"for {regionId}_{elo}"
    )
    return pd.DataFrame(all_matches), True


def replace_wrong_position(dataset: pd.DataFrame):
    """
    Replace positions that would be corrupted in the dataset
    Doing it after data are scrapped
    """

    every_pos = set(["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "SUPPORT"])

    def fix_positions(picks):
        for side in ["blue", "red"]:
            # teams pick
            team_picks = [p for p in picks if p.get("side") == side]
            team_positions = set(
                [p.get("position") for p in team_picks if p.get("position")]
            )
            missing_roles = list(every_pos - team_positions)

            # fill empty positions
            for p in team_picks:
                if not p.get("position") and missing_roles:
                    p["position"] = missing_roles.pop(
                        0
                    )  # withdraw from list to avoid duplicates
        return picks

    dataset["picks"] = dataset["picks"].apply(fix_positions)
    return dataset


def replace_wrong_ban(picks: List[dict[Any, Any]], bans: List[dict[Any, Any]]):
    """
    Helps fixing errors in the dataset, fixing duplicate bans
    in case both teams ban the same champion and also if a ban is missing
    """

    champions_id_and_name = get_champions_id_name_map()
    all_ids = set(champions_id_and_name.keys())

    used = {p["championId"] for p in picks}

    seen_bans = set()
    available = list(all_ids - used)

    for b in bans.copy():
        bid = b["championId"]

        # if missing ban OR duplicate ban OR ban that points to an already-picked champ
        if bid == -1 or bid in seen_bans or bid in used:
            if not available:
                logger.warning("No more available champions to replace bans.")
                break

            # Pick a new random champ from available pool
            new_champ = random.choice(available)
            b["championId"] = new_champ

            # Update used and remove champ from available
            used.add(new_champ)
            available.remove(new_champ)
        else:
            # Available tracking changes as well here
            seen_bans.add(bid)
            available.remove(bid)
