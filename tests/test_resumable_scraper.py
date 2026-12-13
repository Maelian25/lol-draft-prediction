import threading
from pathlib import Path
from unittest.mock import patch
from src.data_scrapping.dataset import Dataset
from src.data_scrapping.scrape_state import ScrapeState, make_params_fingerprint
from src.pipeline.scraper import get_regional_data_from_api_threaded


def test_interrupt_flushes_pending_batch_and_saves_filtered_ids(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("src.data_scrapping.dataset.DATASETS_FOLDER", str(tmp_path))
    stop_event = threading.Event()
    state = ScrapeState(str(tmp_path / "EU" / ".scrape_state.json"), make_params_fingerprint(["16.24"], None, 10))
    ds = Dataset("EUROPE", "RANKED_SOLO_5x5", 10, 1, "challenger", save_after_iteration=100, patches=["16.24"], match_workers=1, stop_event=stop_event, scrape_state=state)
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
    state = ScrapeState(str(tmp_path / ".scrape_state.json"), make_params_fingerprint(None, None, 10))
    ds = Dataset("EUROPE", "RANKED_SOLO_5x5", 10, 2, "challenger", save_after_iteration=100, stop_event=stop_event, scrape_state=state)
    monkeypatch.setattr(ds, "get_challenger_player_list", lambda: ["p1", "p2"])

    def fake_req(url):
        stop_event.set()
        return ["EUW1_10"]

    monkeypatch.setattr("src.data_scrapping.dataset.riot_request", fake_req)
    ids = ds.get_match_ids()
    assert ids == {"EUW1_10"}
    assert state.get_discovered_ids("challenger") is None


def test_resume_skips_completed_elo_and_filtered_ids(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("src.pipeline.scraper.DATASETS_FOLDER", str(tmp_path))
    monkeypatch.setattr("src.data_scrapping.dataset.DATASETS_FOLDER", str(tmp_path))
    monkeypatch.setattr("src.pipeline.scraper.ELOS", {"challenger": 1, "grandmaster": 1})

    eu_dir = tmp_path / "EU"
    eu_dir.mkdir(parents=True)
    (eu_dir / "EU_challenger_picks_bans_20261213_000000.json").write_text('[{"match_id": "EUW1_OLD", "game_version": "16.24"}]')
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
        df = get_regional_data_from_api_threaded("EUROPE", "EU", patches=["16.24"], game_count=10, match_workers=1)

    assert fetched == ["EUW1_NEW"]
    assert set(df["match_id"].tolist()) == {"EUW1_OLD", "EUW1_NEW"}
    reloaded = ScrapeState(str(eu_dir / ".scrape_state.json"), fp)
    assert reloaded.is_elo_completed("grandmaster") is True
