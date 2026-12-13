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
CHAMPION_FULL_SPLASH_BASE_URL = (
    "https://ddragon.leagueoflegends.com/cdn/img/champion/splash"
)
CACHE_DIR = Path("./data/representation")
SUPPORTED_LOCALES = {"en_US", "fr_FR"}


def _cache_path_for_locale(locale: str) -> Path:
    if locale == "en_US":
        return CACHE_DIR / "ddragon_champions_cache.json"
    return CACHE_DIR / f"ddragon_champions_cache_{locale}.json"


@lru_cache(maxsize=4)
def _fetch_raw_ddragon_champions(locale: str = "en_US") -> Dict[str, Any]:
    """Fetch and cache raw Data Dragon champion JSON (with local disk fallback)."""
    safe_locale = locale if locale in SUPPORTED_LOCALES else "en_US"
    url = (
        f"https://ddragon.leagueoflegends.com/cdn/"
        f"{DDRAGONVERSION}/data/{safe_locale}/champion.json"
    )
    cache_path = _cache_path_for_locale(safe_locale)
    try:
        response = requests.get(url, timeout=15)
        response.raise_for_status()
        data = response.json().get("data", {})
        if data:
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(data), encoding="utf-8")
            except OSError as cache_err:
                logger.debug("Could not write champion cache: %s", cache_err)
            return data
    except Exception as err:
        logger.warning("Failed to fetch Data Dragon champions (%s): %s", safe_locale, err)
        if cache_path.exists():
            logger.info("Using cached Data Dragon champions from %s", cache_path)
            return json.loads(cache_path.read_text(encoding="utf-8"))
        if safe_locale != "en_US":
            return _fetch_raw_ddragon_champions("en_US")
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


def get_champions_list(locale: str = "en_US") -> List[Dict[str, Any]]:
    """Return sorted list of champions with metadata and Data Dragon image URLs."""
    data = _fetch_raw_ddragon_champions(locale)
    champions = []
    for champ_slug, info in data.items():
        champ_id = int(info["key"])
        image_file = info.get("image", {}).get("full", f"{champ_slug}.png")
        raw_info = info.get("info") or {}
        raw_stats = info.get("stats") or {}
        champions.append(
            {
                "id": champ_id,
                "key": champ_slug,
                "name": info["name"],
                "title": info.get("title", ""),
                "blurb": info.get("blurb", ""),
                "partype": info.get("partype", ""),
                "tags": info.get("tags", []),
                "info": {
                    "attack": int(raw_info.get("attack", 0)),
                    "defense": int(raw_info.get("defense", 0)),
                    "magic": int(raw_info.get("magic", 0)),
                    "difficulty": int(raw_info.get("difficulty", 0)),
                },
                "stats": {
                    "hp": float(raw_stats.get("hp", 0)),
                    "hpperlevel": float(raw_stats.get("hpperlevel", 0)),
                    "mp": float(raw_stats.get("mp", 0)),
                    "mpperlevel": float(raw_stats.get("mpperlevel", 0)),
                    "movespeed": float(raw_stats.get("movespeed", 0)),
                    "armor": float(raw_stats.get("armor", 0)),
                    "armorperlevel": float(raw_stats.get("armorperlevel", 0)),
                    "spellblock": float(raw_stats.get("spellblock", 0)),
                    "spellblockperlevel": float(raw_stats.get("spellblockperlevel", 0)),
                    "attackrange": float(raw_stats.get("attackrange", 0)),
                    "hpregen": float(raw_stats.get("hpregen", 0)),
                    "hpregenperlevel": float(raw_stats.get("hpregenperlevel", 0)),
                    "mpregen": float(raw_stats.get("mpregen", 0)),
                    "mpregenperlevel": float(raw_stats.get("mpregenperlevel", 0)),
                    "attackdamage": float(raw_stats.get("attackdamage", 0)),
                    "attackdamageperlevel": float(raw_stats.get("attackdamageperlevel", 0)),
                    "attackspeed": float(raw_stats.get("attackspeed", 0)),
                    "attackspeedperlevel": float(raw_stats.get("attackspeedperlevel", 0)),
                },
                "image_url": f"{CHAMPION_ICON_BASE_URL}/{image_file}",
                "loading_url": f"{CHAMPION_SPLASH_BASE_URL}/{champ_slug}_0.jpg",
                "splash_url": f"{CHAMPION_FULL_SPLASH_BASE_URL}/{champ_slug}_0.jpg",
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
