from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from time import perf_counter
from typing import Any, Dict, List, Optional, Set
from tqdm import tqdm

from src.data_scrapping.scrape_state import ScrapeState
from src.utils.constants import DATASETS_FOLDER
from src.utils.data_helper import (
    get_existing_match_ids,
    replace_wrong_ban,
    riot_request,
    save_json_to_dir,
    shuffle_picks_order_with_weights,
)
from src.utils.general_helper import convert_unix_timestamp_to_date
from src.utils.logger_config import get_logger


_SKIPPED_ON_STOP = object()


class Dataset:
    """
    Enables creation of dataset according of the region wanted
    and other params
    """

    def __init__(
        self,
        region,
        queue,
        game_count,
        player_count,
        elo,
        save_after_iteration,
        patches: Optional[List[str]] = None,
        min_duration_minutes: float = 5.0,
        start_time: Optional[int] = None,
        match_workers: int = 4,
        stop_event: Optional[threading.Event] = None,
        scrape_state: Optional[ScrapeState] = None,
        fresh: bool = False,
    ) -> None:
        self.region = region
        self.queue = queue
        self.game_count = game_count
        self.player_count = player_count
        self.elo = elo
        self.save_after_iteration = save_after_iteration
        self.patches = set(patches) if patches else None
        self.min_duration_minutes = min_duration_minutes
        self.start_time = start_time
        self.match_workers = max(1, match_workers)
        self.stop_event = stop_event
        self.scrape_state = scrape_state
        self.fresh = fresh
        self.logger = get_logger(
            f"Dataset.{self.region}.{self.elo}",
            f"data_scrapping_{self.region.lower()}.log",
        )

        # API's urls
        self.player_list_url = ("/lol/league/v4/{elo}leagues/by-queue/").format(
            elo=self.elo
        )
        self.matches_url = "/lol/match/v5/matches/by-puuid/"
        self.match_data_url = "/lol/match/v5/matches/"

        # Hosts
        match region.upper():
            case "EUROPE":
                self.host = "euw1.api.riotgames.com"
                self.match_host = "europe.api.riotgames.com"
            case "AMERICA":
                self.host = "na1.api.riotgames.com"
                self.match_host = "americas.api.riotgames.com"
            case "KOREA":
                self.host = "kr.api.riotgames.com"
                self.match_host = "asia.api.riotgames.com"
            case _:
                self.host = "euw1.api.riotgames.com"
                self.match_host = "europe.api.riotgames.com"

        # Caching challenger player list to avoid requesting too many times
        self._challenger_players = None

        self.logger.info(f"Dataset created for {self.region} - Queue {self.queue}")
        self.logger.info(f"Host: {self.host} | Match host: {self.match_host}")

    def get_challenger_player_list(self) -> list:
        """Get challenger players on the server"""
        if self._challenger_players is not None:
            return self._challenger_players

        request_url = f"https://{self.host}{self.player_list_url}{self.queue}"
        self.logger.info(f"Getting the {self.elo} player list...")
        data = riot_request(url=request_url, stop_event=self.stop_event)
        if not data:
            self.logger.error("Failed to get the challenger player list")
            return []

        entries = data["entries"]
        summoners_puuid = [e["puuid"] for e in entries]

        self.logger.info(f"Number of {self.elo} players found : {len(summoners_puuid)}")

        self._challenger_players = summoners_puuid[: self.player_count]
        return self._challenger_players

    def _should_stop(self) -> bool:
        return self.stop_event is not None and self.stop_event.is_set()

    def get_match_ids(self):
        """Get unique match ids for every player"""
        if self.scrape_state is not None and not self.fresh:
            cached_ids = self.scrape_state.get_discovered_ids(self.elo)
            if cached_ids is not None:
                self.logger.info(
                    f"Using {len(cached_ids)} cached match IDs for "
                    f"{self.region}/{self.elo}"
                )
                return cached_ids

        match_ids = set()
        if self._should_stop():
            return match_ids

        players = self.get_challenger_player_list()

        self.logger.info(f"Getting matches for {len(players)} players...")

        time_param = f"&startTime={self.start_time}" if self.start_time else ""
        for player_puuid in tqdm(players, desc="Player count"):
            if self._should_stop():
                self.logger.info(
                    f"[{self.region}/{self.elo}] Stop requested during "
                    "match ID discovery."
                )
                break

            request_url = (
                f"https://{self.match_host}{self.matches_url}{player_puuid}"
                f"/ids?queue=420&count={self.game_count}{time_param}"
            )
            data = riot_request(url=request_url, stop_event=self.stop_event)

            if data and isinstance(data, list):
                match_ids.update(data)
            else:
                self.logger.warning(f"No match found for player {player_puuid[:8]}...")

        if self.scrape_state is not None and not self._should_stop():
            self.scrape_state.set_discovered_ids(self.elo, match_ids)
            self.scrape_state.save()

        self.logger.info(f"Total of unique ranked match IDs found: {len(match_ids)}")
        return match_ids

    def get_winner(self, match_data):
        """Get winner from a single match"""
        teams = match_data.get("info", {}).get("teams", [])
        for team in teams:
            if team.get("win"):
                return team.get("teamId")
        return None

    def _fetch_and_parse_match(self, game_id: str) -> Any:
        """Fetch and parse a single match from Riot Match-v5 API."""
        request_url = f"https://{self.match_host}{self.match_data_url}{game_id}"
        data = riot_request(url=request_url, stop_event=self.stop_event)
        if not data:
            return _SKIPPED_ON_STOP if self._should_stop() else None

        try:
            game_info = data.get("info", {})
            teams = game_info.get("teams", [])
            participants = game_info.get("participants", [])

            if game_info.get("queueId") != 420:
                return None

            raw_version = str(game_info.get("gameVersion", ""))
            version_parts = raw_version.split(".")
            game_version = (
                f"{version_parts[0]}.{version_parts[1]}"
                if len(version_parts) >= 2
                else raw_version[:5]
            )
            if self.patches and game_version not in self.patches:
                return None

            game_duration_min = round(game_info.get("gameDuration", 0) / 60, 2)
            if game_duration_min < self.min_duration_minutes:
                return None

            picks = []
            bans = []
            missing_ban = False

            for team in teams:
                team_id = "blue" if team.get("teamId") == 100 else "red"
                bans.extend(
                    [
                        {
                            "side": team_id,
                            "championId": champ["championId"],
                            "order": order + 1,
                        }
                        for order, champ in enumerate(team.get("bans", []))
                    ]
                )
            for b in bans:
                if b["championId"] == -1:
                    missing_ban = True
                    break

            for order, p in enumerate(participants):
                team_id = "blue" if p.get("teamId") == 100 else "red"
                position = (
                    p.get("teamPosition")
                    if p.get("teamPosition") != "UTILITY"
                    else "SUPPORT"
                )
                champ = p.get("championId")

                picks.append(
                    {
                        "side": team_id,
                        "championId": champ,
                        "position": position,
                        "order": (order + 1 if team_id == "blue" else order - 4),
                    }
                )

            replace_wrong_ban(picks, bans)

            return {
                "match_id": game_id,
                "game_version": game_version,
                "game_duration": game_duration_min,
                "game_creation": convert_unix_timestamp_to_date(
                    game_info.get("gameCreation", 0) / 1000
                ),
                "picks": shuffle_picks_order_with_weights(picks),
                "bans": bans,
                "blue_side_win": self.get_winner(data) == 100,
                "missing_ban": missing_ban,
            }
        except Exception as e:
            self.logger.error(f"Error when dealing with match {game_id}: {e}")
            return None

    def _flush_pending(
        self,
        pending_batch: List[Dict[str, Any]],
        regionId: str,
        total_saved: int,
        newly_filtered_ids: List[str],
    ) -> None:
        if pending_batch:
            saved_path = save_json_to_dir(
                pending_batch,
                DATASETS_FOLDER,
                regionId,
                total_saved,
                elo=self.elo,
            )
            if saved_path is not None:
                pending_batch.clear()
            else:
                self.logger.error(
                    f"[{self.region}/{self.elo}] Failed to flush {len(pending_batch)} "
                    "matches; keeping batch in memory."
                )
        if self.scrape_state is not None and newly_filtered_ids:
            self.scrape_state.add_filtered_ids(newly_filtered_ids)
            self.scrape_state.save()
            newly_filtered_ids.clear()

    def _cancel_remaining_futures(
        self, futures: Dict[Any, str], cancelled: bool
    ) -> bool:
        if self._should_stop() and not cancelled:
            self.logger.info(
                f"[{self.region}/{self.elo}] Stop requested; "
                "cancelling remaining tasks."
            )
            for f in futures:
                f.cancel()
            return True
        return cancelled

    def _collect_pending_match_ids(
        self, regionId: str, shared_seen_ids: Optional[Set[str]]
    ) -> Optional[List[str]]:
        match_ids = self.get_match_ids()
        if self._should_stop():
            return None

        existing_ids = get_existing_match_ids(f"{DATASETS_FOLDER}/{regionId}")
        if shared_seen_ids:
            existing_ids |= shared_seen_ids
        if self.scrape_state is not None and not self.fresh:
            existing_ids |= self.scrape_state.filtered_match_ids

        if existing_ids:
            before = len(match_ids)
            match_ids = match_ids - existing_ids
            self.logger.info(
                f"Skipped {before - len(match_ids)} already-scraped/seen matches."
            )

        if not match_ids:
            if self.scrape_state is not None and not self._should_stop():
                self.scrape_state.mark_elo_completed(self.elo)
                self.scrape_state.save()
            return []

        if shared_seen_ids is not None:
            shared_seen_ids.update(match_ids)
        return sorted(match_ids, reverse=True)

    def extract_match_data(
        self, regionId, shared_seen_ids: Optional[Set[str]] = None
    ) -> List[Dict[str, Any]]:
        """Extract detailed match data concurrently with incremental batch saves."""
        ordered_match_ids = self._collect_pending_match_ids(regionId, shared_seen_ids)
        if not ordered_match_ids:
            return []

        game_data: List[Dict[str, Any]] = []
        pending_batch: List[Dict[str, Any]] = []
        t_start = perf_counter()
        game_missing_ban_count = 0
        filtered_out = 0
        newly_filtered_ids: List[str] = []
        patches_label = sorted(self.patches) if self.patches else "all"
        self.logger.info(
            f"[{self.region}/{self.elo}] Extracting {len(ordered_match_ids)} matches "
            f"(workers={self.match_workers}, patches={patches_label})"
        )

        def _fetch_one(gid: str) -> Any:
            if self._should_stop():
                return _SKIPPED_ON_STOP
            return self._fetch_and_parse_match(gid)

        try:
            with ThreadPoolExecutor(max_workers=self.match_workers) as executor:
                futures = {
                    executor.submit(_fetch_one, gid): gid for gid in ordered_match_ids
                }
                cancelled = False
                for future in tqdm(
                    as_completed(futures), total=len(futures), desc="Game count"
                ):
                    cancelled = self._cancel_remaining_futures(futures, cancelled)
                    if future.cancelled():
                        continue
                    gid = futures[future]
                    parsed = future.result()
                    if parsed is _SKIPPED_ON_STOP:
                        continue
                    if not parsed:
                        filtered_out += 1
                        newly_filtered_ids.append(gid)
                        if len(newly_filtered_ids) >= self.save_after_iteration:
                            self._flush_pending(
                                pending_batch,
                                regionId,
                                len(game_data),
                                newly_filtered_ids,
                            )
                    else:
                        if parsed["missing_ban"]:
                            game_missing_ban_count += 1
                        game_data.append(parsed)
                        pending_batch.append(parsed)

                        if len(pending_batch) >= self.save_after_iteration:
                            self._flush_pending(
                                pending_batch,
                                regionId,
                                len(game_data),
                                newly_filtered_ids,
                            )

                    cancelled = self._cancel_remaining_futures(futures, cancelled)
        finally:
            self._flush_pending(
                pending_batch, regionId, len(game_data), newly_filtered_ids
            )

        if self.scrape_state is not None and not self._should_stop():
            self.scrape_state.mark_elo_completed(self.elo)
            self.scrape_state.save()

        elapsed = perf_counter() - t_start
        rate = len(ordered_match_ids) / max(elapsed, 1e-6)
        self.logger.info(
            f"[{self.region}/{self.elo}] Done in {elapsed:.1f}s ({rate:.1f} match/s) "
            f"| kept={len(game_data)} | filtered={filtered_out} "
            f"| missing_ban={game_missing_ban_count}"
        )
        return game_data
