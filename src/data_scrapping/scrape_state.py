import json
import os
import threading
from typing import Any, Dict, Iterable, List, Optional, Set


def make_params_fingerprint(
    patches: Optional[List[str]],
    start_time: Optional[int],
    game_count: int,
) -> Dict[str, Any]:
    """Build a canonical fingerprint dict for scrape parameters."""
    normalized_patches = sorted(set(patches)) if patches else None
    return {
        "patches": normalized_patches,
        "start_time": start_time,
        "game_count": game_count,
    }


class ScrapeState:
    """Thread-safe, atomically persisted scrape progress state."""

    def __init__(
        self,
        state_path: str,
        params_fingerprint: Dict[str, Any],
        fresh: bool = False,
    ) -> None:
        self.state_path = state_path
        self.params_fingerprint = params_fingerprint
        self._lock = threading.Lock()
        self.filtered_match_ids: Set[str] = set()
        self.completed_elos: Set[str] = set()
        self.discovered_ids: Dict[str, List[str]] = {}

        if not fresh:
            self._load()

    def _load(self) -> None:
        if not os.path.exists(self.state_path):
            return
        try:
            with open(self.state_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                return
            if data.get("params_fingerprint") != self.params_fingerprint:
                return

            filtered = data.get("filtered_match_ids", [])
            completed = data.get("completed_elos", [])
            discovered = data.get("discovered_ids", {})

            if isinstance(filtered, list):
                self.filtered_match_ids = set(str(x) for x in filtered)
            if isinstance(completed, list):
                self.completed_elos = set(str(x) for x in completed)
            if isinstance(discovered, dict):
                self.discovered_ids = {
                    str(k): [str(mid) for mid in v]
                    for k, v in discovered.items()
                    if isinstance(v, list)
                }
        except Exception:
            self.filtered_match_ids = set()
            self.completed_elos = set()
            self.discovered_ids = {}

    def get_discovered_ids(self, elo: str) -> Optional[Set[str]]:
        with self._lock:
            ids = self.discovered_ids.get(elo)
            if ids is None:
                return None
            return set(ids)

    def set_discovered_ids(self, elo: str, match_ids: Iterable[str]) -> None:
        with self._lock:
            self.discovered_ids[elo] = list(dict.fromkeys(str(m) for m in match_ids))

    def add_filtered_ids(self, match_ids: Iterable[str]) -> None:
        with self._lock:
            self.filtered_match_ids.update(str(m) for m in match_ids)

    def mark_elo_completed(self, elo: str) -> None:
        with self._lock:
            self.completed_elos.add(elo)

    def is_elo_completed(self, elo: str) -> bool:
        with self._lock:
            return elo in self.completed_elos

    def save(self) -> None:
        with self._lock:
            parent = os.path.dirname(self.state_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            payload = {
                "params_fingerprint": self.params_fingerprint,
                "filtered_match_ids": sorted(self.filtered_match_ids),
                "completed_elos": sorted(self.completed_elos),
                "discovered_ids": {
                    k: list(v) for k, v in self.discovered_ids.items()
                },
            }
            tmp_path = f"{self.state_path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.state_path)
