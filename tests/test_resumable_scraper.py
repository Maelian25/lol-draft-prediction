import json
import threading
import time
from pathlib import Path
from unittest.mock import patch
from src.data_scrapping.dataset import Dataset
from src.data_scrapping.scrape_state import ScrapeState, make_params_fingerprint
from src.pipeline.scraper import get_regional_data_from_api_threaded, scrape_world_data
from src.utils.data_helper import (
    LONG_LIMIT,
    SHORT_LIMIT,
    _SlidingWindowRateLimiter,
    riot_request,
)


def test_interrupt_flushes_pending_batch_and_saves_filtered_ids(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr("src.data_scrapping.dataset.DATASETS_FOLDER", str(tmp_path))
    stop_event = threading.Event()
    state = ScrapeState(
        str(tmp_path / "EU" / ".scrape_state.json"),
        make_params_fingerprint(["16.24"], None, 10),
    )
    ds = Dataset(
        "EUROPE",
        "RANKED_SOLO_5x5",
        10,
        1,
        "challenger",
        save_after_iteration=100,
        patches=["16.24"],
        match_workers=1,
        stop_event=stop_event,
        scrape_state=state,
    )
    monkeypatch.setattr(ds, "get_match_ids", lambda: {"EUW1_1", "EUW1_2", "EUW1_3"})

    def fake_fetch(gid):
        if gid == "EUW1_2":
            stop_event.set()
            return None
        return {"match_id": gid, "game_version": "16.24", "missing_ban": False}

    monkeypatch.setattr(ds, "_fetch_and_parse_match", fake_fetch)
    result = ds.extract_match_data("EU")

    assert len(result) >= 1
    saved_jsons = list((tmp_path / "EU").glob("*.json"))
    assert len(saved_jsons) >= 1
    assert "EUW1_2" in state.filtered_match_ids
    assert state.is_elo_completed("challenger") is False


def test_interrupted_discovery_does_not_cache_partial_ids(tmp_path: Path, monkeypatch):
    stop_event = threading.Event()
    state = ScrapeState(
        str(tmp_path / ".scrape_state.json"), make_params_fingerprint(None, None, 10)
    )
    ds = Dataset(
        "EUROPE",
        "RANKED_SOLO_5x5",
        10,
        2,
        "challenger",
        save_after_iteration=100,
        stop_event=stop_event,
        scrape_state=state,
    )
    monkeypatch.setattr(ds, "get_challenger_player_list", lambda: ["p1", "p2"])

    def fake_req(url, **_kwargs):
        stop_event.set()
        return ["EUW1_10"]

    monkeypatch.setattr("src.data_scrapping.dataset.riot_request", fake_req)
    ids = ds.get_match_ids()
    assert ids == {"EUW1_10"}
    assert state.get_discovered_ids("challenger") is None


def test_resume_skips_completed_elo_and_filtered_ids(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("src.pipeline.scraper.DATASETS_FOLDER", str(tmp_path))
    monkeypatch.setattr("src.data_scrapping.dataset.DATASETS_FOLDER", str(tmp_path))
    monkeypatch.setattr(
        "src.pipeline.scraper.ELOS", {"challenger": 1, "grandmaster": 1}
    )

    eu_dir = tmp_path / "EU"
    eu_dir.mkdir(parents=True)
    (eu_dir / "EU_challenger_picks_bans_20261213_000000.json").write_text(
        '[{"match_id": "EUW1_OLD", "game_version": "16.24"}]'
    )
    fp = make_params_fingerprint(["16.24"], None, 10)
    state = ScrapeState(str(eu_dir / ".scrape_state.json"), fp)
    state.mark_elo_completed("challenger")
    state.set_discovered_ids("grandmaster", ["EUW1_FILT", "EUW1_NEW"])
    state.add_filtered_ids(["EUW1_FILT"])
    state.save()

    fetched = []

    def fake_fetch(self, gid):
        fetched.append(gid)
        return {"match_id": gid, "game_version": "16.24", "missing_ban": False}

    with patch.object(Dataset, "_fetch_and_parse_match", fake_fetch):
        df = get_regional_data_from_api_threaded(
            "EUROPE", "EU", patches=["16.24"], game_count=10, match_workers=1
        )

    assert fetched == ["EUW1_NEW"]
    assert set(df["match_id"].tolist()) == {"EUW1_OLD", "EUW1_NEW"}
    reloaded = ScrapeState(str(eu_dir / ".scrape_state.json"), fp)
    assert reloaded.is_elo_completed("grandmaster") is True


def test_partial_elo_resume_combines_prior_batches_and_new_matches(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr("src.pipeline.scraper.DATASETS_FOLDER", str(tmp_path))
    monkeypatch.setattr("src.data_scrapping.dataset.DATASETS_FOLDER", str(tmp_path))
    monkeypatch.setattr("src.pipeline.scraper.ELOS", {"challenger": 1})

    eu_dir = tmp_path / "EU"
    eu_dir.mkdir(parents=True)
    (eu_dir / "EU_challenger_picks_bans_20261213_000001.json").write_text(
        json.dumps([{"match_id": "EUW1_BATCH1", "game_version": "16.24"}]),
        encoding="utf-8",
    )
    fp = make_params_fingerprint(["16.24"], None, 10)
    state = ScrapeState(str(eu_dir / ".scrape_state.json"), fp)
    state.set_discovered_ids("challenger", ["EUW1_BATCH1", "EUW1_BATCH2"])
    state.save()

    fetched = []

    def fake_fetch(self, gid):
        fetched.append(gid)
        return {"match_id": gid, "game_version": "16.24", "missing_ban": False}

    with patch.object(Dataset, "_fetch_and_parse_match", fake_fetch):
        df = get_regional_data_from_api_threaded(
            "EUROPE", "EU", patches=["16.24"], game_count=10, match_workers=1
        )

    assert fetched == ["EUW1_BATCH2"]
    assert set(df["match_id"].tolist()) == {"EUW1_BATCH1", "EUW1_BATCH2"}


def test_scrape_world_data_returns_empty_df_when_stopped_early(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr("src.pipeline.scraper.DATASETS_FOLDER", str(tmp_path))
    monkeypatch.setattr("src.pipeline.scraper.ELOS", {"challenger": 1})

    stop_event = threading.Event()
    stop_event.set()
    df = scrape_world_data(
        regions={"EUROPE": "EU"},
        max_workers=1,
        stop_event=stop_event,
    )
    assert df.empty


def test_rate_limiter_and_riot_request_abort_immediately_on_stop_event(monkeypatch):
    limiter = _SlidingWindowRateLimiter()
    now = time.monotonic()
    for _ in range(max(SHORT_LIMIT, LONG_LIMIT)):
        limiter._short_calls.append(now)
        limiter._long_calls.append(now)

    stop_event = threading.Event()
    stop_event.set()

    t0 = time.monotonic()
    assert limiter.acquire(stop_event=stop_event) is False
    assert time.monotonic() - t0 < 0.5

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("get_api_key should not be called when stop_event is set")

    monkeypatch.setattr("src.utils.data_helper.get_api_key", fail_if_called)
    assert (
        riot_request("https://europe.api.riotgames.com/test", stop_event=stop_event)
        is None
    )


def test_aborted_request_is_not_added_to_filtered_ids(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("src.data_scrapping.dataset.DATASETS_FOLDER", str(tmp_path))
    stop_event = threading.Event()
    state = ScrapeState(
        str(tmp_path / "EU" / ".scrape_state.json"),
        make_params_fingerprint(["16.24"], None, 10),
    )
    ds = Dataset(
        "EUROPE",
        "RANKED_SOLO_5x5",
        10,
        1,
        "challenger",
        save_after_iteration=100,
        patches=["16.24"],
        match_workers=1,
        stop_event=stop_event,
        scrape_state=state,
    )
    monkeypatch.setattr(ds, "get_match_ids", lambda: {"EUW1_ABORT"})

    def fake_riot_request(url, **_kwargs):
        stop_event.set()
        return None

    monkeypatch.setattr("src.data_scrapping.dataset.riot_request", fake_riot_request)
    ds.extract_match_data("EU")
    assert "EUW1_ABORT" not in state.filtered_match_ids


def test_fresh_flag_overwrites_stale_state_even_when_interrupted_early(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr("src.pipeline.scraper.DATASETS_FOLDER", str(tmp_path))
    monkeypatch.setattr("src.pipeline.scraper.ELOS", {"challenger": 1})

    eu_dir = tmp_path / "EU"
    eu_dir.mkdir(parents=True)
    fp = make_params_fingerprint(["16.24"], None, 10)
    stale_state = ScrapeState(str(eu_dir / ".scrape_state.json"), fp)
    stale_state.mark_elo_completed("challenger")
    stale_state.add_filtered_ids(["EUW1_STALE"])
    stale_state.save()

    stop_event = threading.Event()
    stop_event.set()
    get_regional_data_from_api_threaded(
        "EUROPE",
        "EU",
        patches=["16.24"],
        game_count=10,
        stop_event=stop_event,
        fresh=True,
    )

    reloaded = ScrapeState(str(eu_dir / ".scrape_state.json"), fp)
    assert reloaded.is_elo_completed("challenger") is False
    assert reloaded.filtered_match_ids == set()
