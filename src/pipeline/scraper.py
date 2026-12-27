from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import threading
from typing import Dict, List, Optional

import pandas as pd

from src.data_scrapping.dataset import Dataset
from src.data_scrapping.scrape_state import ScrapeState, make_params_fingerprint
from src.utils.data_helper import load_scrapped_data
from src.utils.logger_config import get_logger
from src.utils.constants import DATASETS_FOLDER, ELOS, SAVE_AFTER_ITERATION, REGIONS

logger = get_logger("scraper", "data_scraping.log")


def get_regional_data_from_api_threaded(
    region: str,
    short_name: str,
    no_scrape: bool = False,
    patches: Optional[List[str]] = None,
    game_count: int = 100,
    start_time: Optional[int] = None,
    match_workers: int = 4,
    stop_event: Optional[threading.Event] = None,
    fresh: bool = False,
) -> pd.DataFrame:
    """Return regional data as a DataFrame.

    If `no_scrape` is True, the function will only use already-saved files and
    will skip API calls for missing cached files.
    """
    region_logger = get_logger(region, f"data_scrapping_{region.lower()}.log")
    region_logger.info(f"Starting region {region}")

    region_save_dir = os.path.join(DATASETS_FOLDER, short_name)
    os.makedirs(region_save_dir, exist_ok=True)
    state_path = os.path.join(region_save_dir, ".scrape_state.json")
    scrape_state = ScrapeState(
        state_path,
        make_params_fingerprint(patches, start_time, game_count),
        fresh=fresh,
    )
    if fresh and not no_scrape:
        scrape_state.save()

    regional_dataframes: List[pd.DataFrame] = []
    shared_seen_ids = set()

    for elo, player_count in ELOS.items():
        if stop_event is not None and stop_event.is_set():
            region_logger.info(f"Stop requested; skipping remaining ELOs for {region}")
            break

        region_logger.info(f"Started scrapping {region}-{elo}")

        if no_scrape:
            region_logger.info(
                f"--no-scrape set; will only load existing data for {region}-{elo}"
            )

            df_region, data_scrapped = load_scrapped_data(
                region_save_dir, short_name, elo
            )
            if not data_scrapped:
                region_logger.warning(
                    f"No cached data for {region}-{elo} and --no-scrape set; skipping."
                )
                continue
        elif not fresh and scrape_state.is_elo_completed(elo):
            region_logger.info(
                f"ELO {region}-{elo} already completed in scrape state; "
                "loading cached data."
            )
            df_region, data_scrapped = load_scrapped_data(
                region_save_dir, short_name, elo
            )
            if not data_scrapped:
                region_logger.warning(
                    f"Completed ELO {region}-{elo} has no cached JSON files; skipping."
                )
                continue
        else:
            dataset = Dataset(
                region=region,
                queue="RANKED_SOLO_5x5",
                game_count=game_count,
                player_count=player_count,
                elo=elo,
                save_after_iteration=SAVE_AFTER_ITERATION,
                patches=patches,
                start_time=start_time,
                match_workers=match_workers,
                stop_event=stop_event,
                scrape_state=scrape_state,
                fresh=fresh,
            )

            matches = dataset.extract_match_data(
                short_name, shared_seen_ids=shared_seen_ids
            )
            if stop_event is None or not stop_event.is_set():
                df_loaded, loaded_ok = load_scrapped_data(
                    region_save_dir, short_name, elo
                )
                df_region = (
                    df_loaded
                    if loaded_ok and not df_loaded.empty
                    else pd.DataFrame(matches)
                )
            else:
                df_region = pd.DataFrame(matches)

        if df_region is not None and not df_region.empty:
            regional_dataframes.append(df_region)

        region_logger.info(f"Finished scrapping {region}-{elo}")

    region_logger.info(f"Finished scrapping {region}")
    if not regional_dataframes:
        region_logger.warning(f"No data available for region {region}")
        return pd.DataFrame()

    return pd.concat(regional_dataframes, ignore_index=True)


def scrape_world_data(
    regions: Optional[Dict[str, str]] = None,
    max_workers: Optional[int] = None,
    no_scrape: bool = False,
    patches: Optional[List[str]] = None,
    game_count: int = 100,
    start_time: Optional[int] = None,
    match_workers: int = 4,
    stop_event: Optional[threading.Event] = None,
    fresh: bool = False,
) -> pd.DataFrame:
    """Scrape or load datasets for all regions and return a DataFrame.

    The `no_scrape` flag is propagated to per-region loader so that no API
    calls are made when set.
    """
    if regions is None:
        regions = REGIONS

    if max_workers is None:
        max_workers = min(len(regions), max(1, (os.cpu_count() or 1)))

    logger.info(f"Starting data loading/scraping for regions: {list(regions.keys())}")

    df_world_list: List[pd.DataFrame] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                get_regional_data_from_api_threaded,
                region,
                short_name,
                no_scrape,
                patches,
                game_count,
                start_time,
                match_workers,
                stop_event,
                fresh,
            ): region
            for region, short_name in regions.items()
        }

        for future in as_completed(futures):
            region = futures[future]
            try:
                df_regional = future.result()
                if df_regional is None or df_regional.empty:
                    logger.warning(f"No data returned for region {region}; skipping.")
                    continue

                df_world_list.append(df_regional)
                logger.info(f"Region {region} successfully completed")
            except Exception:
                logger.exception(f"Region {region} failed during scraping/loading")

    if not df_world_list:
        if stop_event is not None and stop_event.is_set():
            logger.warning("Scraping interrupted before any data was collected.")
            return pd.DataFrame()
        raise RuntimeError("No data was successfully loaded or scraped.")

    df_world = pd.concat(df_world_list, ignore_index=True)
    if "game_version" in df_world.columns:
        patch_counts = df_world["game_version"].value_counts().head(5).to_dict()
        logger.info(
            f"World dataset ready: {len(df_world)} rows | top patches={patch_counts}"
        )
    else:
        logger.info(f"World dataset ready: {len(df_world)} rows")
    if not no_scrape:
        try:
            from src.utils.champion_meta_stats import write_champions_meta_snapshot

            snap_path = write_champions_meta_snapshot()
            logger.info(f"Updated champions meta snapshot: {snap_path}")
        except Exception:
            logger.warning("Failed to refresh champions meta snapshot", exc_info=True)
    return df_world
