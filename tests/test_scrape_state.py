import json
from pathlib import Path
from src.data_scrapping.scrape_state import ScrapeState, make_params_fingerprint
from src.utils.data_helper import load_scrapped_data, save_json_to_dir
from src.utils.constants import SAVE_AFTER_ITERATION


def test_save_after_iteration_is_100():
    assert SAVE_AFTER_ITERATION == 100


def test_state_persists_and_reloads(tmp_path: Path):
    state_file = tmp_path / ".scrape_state.json"
    fp = make_params_fingerprint(["16.24", "16.23"], 1700000000, 100)
    state = ScrapeState(str(state_file), fp)
    state.set_discovered_ids("challenger", ["EUW1_1", "EUW1_2"])
    state.add_filtered_ids(["EUW1_2"])
    state.mark_elo_completed("challenger")
    state.save()

    reloaded = ScrapeState(
        str(state_file), make_params_fingerprint(["16.23", "16.24"], 1700000000, 100)
    )
    assert reloaded.get_discovered_ids("challenger") == {"EUW1_1", "EUW1_2"}
    assert reloaded.filtered_match_ids == {"EUW1_2"}
    assert reloaded.is_elo_completed("challenger") is True


def test_params_change_invalidates_state(tmp_path: Path):
    state_file = tmp_path / ".scrape_state.json"
    state = ScrapeState(str(state_file), make_params_fingerprint(["16.23"], None, 100))
    state.set_discovered_ids("challenger", ["EUW1_1"])
    state.add_filtered_ids(["EUW1_9"])
    state.mark_elo_completed("challenger")
    state.save()

    changed = ScrapeState(
        str(state_file), make_params_fingerprint(["16.24"], None, 100)
    )
    assert changed.get_discovered_ids("challenger") is None
    assert changed.filtered_match_ids == set()
    assert changed.is_elo_completed("challenger") is False


def test_fresh_flag_ignores_cached_state(tmp_path: Path):
    state_file = tmp_path / ".scrape_state.json"
    fp = make_params_fingerprint(["16.24"], None, 100)
    state = ScrapeState(str(state_file), fp)
    state.mark_elo_completed("challenger")
    state.save()

    fresh_state = ScrapeState(str(state_file), fp, fresh=True)
    assert fresh_state.is_elo_completed("challenger") is False
    assert fresh_state.get_discovered_ids("challenger") is None


def test_corrupt_state_file_falls_back_to_empty(tmp_path: Path):
    state_file = tmp_path / ".scrape_state.json"
    state_file.write_text("{corrupt json...", encoding="utf-8")
    state = ScrapeState(str(state_file), make_params_fingerprint(None, None, 100))
    assert state.filtered_match_ids == set()
    assert state.completed_elos == set()


def test_save_json_to_dir_no_same_second_collision(tmp_path: Path):
    p1 = save_json_to_dir([{"match_id": "M1"}], str(tmp_path), "EU", 1, "challenger")
    p2 = save_json_to_dir([{"match_id": "M2"}], str(tmp_path), "EU", 2, "challenger")
    assert p1 is not None and p2 is not None
    assert p1 != p2
    assert json.loads(Path(p1).read_text()) == [{"match_id": "M1"}]
    assert json.loads(Path(p2).read_text()) == [{"match_id": "M2"}]


def test_load_scrapped_data_concatenates_batches_dedupes_and_ignores_corrupt(
    tmp_path: Path,
):
    eu_dir = tmp_path / "EU"
    eu_dir.mkdir(parents=True)
    (eu_dir / "EU_challenger_picks_bans_20261213_000001.json").write_text(
        json.dumps(
            [
                {"match_id": "EUW1_1", "game_version": "16.24"},
                {"match_id": "EUW1_2", "game_version": "16.24"},
            ]
        ),
        encoding="utf-8",
    )
    (eu_dir / "EU_challenger_picks_bans_20261213_000002.json").write_text(
        "{not valid json", encoding="utf-8"
    )
    (eu_dir / "EU_challenger_picks_bans_20261213_000003.json").write_text(
        json.dumps(
            [
                {"match_id": "EUW1_2", "game_version": "16.24"},
                {"match_id": "EUW1_3", "game_version": "16.24"},
                {"game_version": "16.24"},
            ]
        ),
        encoding="utf-8",
    )
    (eu_dir / "EU_grandmaster_picks_bans_20261213_000001.json").write_text(
        json.dumps([{"match_id": "EUW1_GM", "game_version": "16.24"}]),
        encoding="utf-8",
    )

    df, ok = load_scrapped_data(str(eu_dir), "EU", "challenger")
    assert ok is True
    assert len(df) == 4
    ids = [m for m in df["match_id"].tolist() if isinstance(m, str)]
    assert ids == ["EUW1_1", "EUW1_2", "EUW1_3"]
