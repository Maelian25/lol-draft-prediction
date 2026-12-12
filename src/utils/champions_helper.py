from functools import lru_cache
import json
import os
from pathlib import Path
from typing import Any, Dict, List

import requests

from src.utils.logger_config import get_logger

DDRAGON_VERSIONS_URL = "https://ddragon.leagueoflegends.com/api/versions.json"
FALLBACK_DDRAGON_VERSION = "16.24.1"

logger = get_logger("ChampionsHelper", "champions_helper.log")


@lru_cache(maxsize=1)
def get_latest_ddragon_version() -> str:
    """Fetch the latest Data Dragon version (with env override and offline fallback)."""
    env_ver = os.getenv("DDRAGON_VERSION", "").strip()
    if env_ver:
        return env_ver
    try:
        resp = requests.get(DDRAGON_VERSIONS_URL, timeout=10)
        resp.raise_for_status()
        versions = resp.json()
        if isinstance(versions, list) and versions:
            return str(versions[0])
    except Exception as err:
        logger.warning("Could not fetch Data Dragon versions, using fallback %s: %s", FALLBACK_DDRAGON_VERSION, err)
    return FALLBACK_DDRAGON_VERSION


DDRAGONVERSION = get_latest_ddragon_version()

CHAMPION_FILE_URL = (
    f"https://ddragon.leagueoflegends.com/cdn/"
    f"{DDRAGONVERSION}/data/en_US/champion.json"
)
CHAMPION_ICON_BASE_URL = (
    f"https://ddragon.leagueoflegends.com/cdn/{DDRAGONVERSION}/img/champion"
)
CHAMPION_SPLASH_BASE_URL = (
    "https://ddragon.leagueoflegends.com/cdn/img/champion/loading"
)
LOCAL_CACHE_PATH = Path("./data/representation/ddragon_champions_cache.json")


@lru_cache(maxsize=1)
def _fetch_raw_ddragon_champions() -> Dict[str, Any]:
    """Fetch and cache raw Data Dragon champion JSON (with local disk fallback)."""
    try:
        response = requests.get(CHAMPION_FILE_URL, timeout=15)
        response.raise_for_status()
        data = response.json().get("data", {})
        if data:
            try:
                LOCAL_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
                LOCAL_CACHE_PATH.write_text(json.dumps(data), encoding="utf-8")
            except OSError as cache_err:
                logger.debug("Could not write champion cache: %s", cache_err)
            return data
    except Exception as err:
        logger.warning("Failed to fetch Data Dragon champions: %s", err)
        if LOCAL_CACHE_PATH.exists():
            logger.info("Using cached Data Dragon champions from %s", LOCAL_CACHE_PATH)
            return json.loads(LOCAL_CACHE_PATH.read_text(encoding="utf-8"))
        raise
    return {}


def get_champions_id_name_map() -> Dict[int, str]:
    """Provide mapping id to name for champions in the dataset"""
    data = _fetch_raw_ddragon_champions()

    champions_id_and_name = {
        int(champ_info["key"]): champ_info["name"]
        for champ_info in data.values()
    }

    return champions_id_and_name


def get_champions_data() -> dict:
    data = _fetch_raw_ddragon_champions()

    champ_data: dict[int, Any] = {int(v["key"]): v for _, v in data.items()}

    return champ_data


def get_champions_list() -> List[Dict[str, Any]]:
    """Return sorted list of champions with metadata and Data Dragon image URLs."""
    data = _fetch_raw_ddragon_champions()
    champions = []
    for champ_slug, info in data.items():
        champ_id = int(info["key"])
        image_file = info.get("image", {}).get("full", f"{champ_slug}.png")
        champions.append(
            {
                "id": champ_id,
                "key": champ_slug,
                "name": info["name"],
                "title": info.get("title", ""),
                "tags": info.get("tags", []),
                "image_url": f"{CHAMPION_ICON_BASE_URL}/{image_file}",
                "loading_url": f"{CHAMPION_SPLASH_BASE_URL}/{champ_slug}_0.jpg",
            }
        )
    champions.sort(key=lambda c: c["name"])
    return champions


def get_num_champions() -> int:
    """Return the current number of champions in Data Dragon."""
    return len(get_champions_id_name_map())


def champ_id_to_idx_map():
    """Provide mapping btw champ id and idx"""
    champ_id_to_idx_map = {
        str(champ): idx for idx, champ in enumerate(get_champions_id_name_map().keys())
    }

    pad_idx = len(champ_id_to_idx_map)
    champ_id_to_idx_map["PAD"] = pad_idx

    return champ_id_to_idx_map


def champName_to_champId(champName: str):
    """Provide corresponding id for a given name"""
    champions_name_and_id = {
        k.lower(): v for v, k in get_champions_id_name_map().items()
    }
    champ_id = champions_name_and_id.get(champName.lower())

    if not champ_id:
        return -1

    return champ_id


def unique_tags():
    unique_tags = set()

    for _, data in get_champions_data().items():
        current_champ_tags: List[str] = data["tags"]
        unique_tags.update(current_champ_tags)

    return list(unique_tags)


def tags_one_hot_encoder(unique_tags: List[str]):
    champ_tags_dict: Dict[int, Dict[str, int]] = {}

    for champ_id, data in get_champions_data().items():
        current_champ_tags = data["tags"]
        champ_tags_dict[champ_id] = {}

        for tag in unique_tags:
            if tag in current_champ_tags:
                champ_tags_dict[champ_id][f"tag_{tag}"] = 1
            else:
                champ_tags_dict[champ_id][f"tag_{tag}"] = 0

    return champ_tags_dict
