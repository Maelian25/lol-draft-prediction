from pathlib import Path
import subprocess
from unittest.mock import MagicMock, patch
from src.lol_draft_prediction import cli


def test_clean_requires_confirmation_and_respects_no(tmp_path: Path, monkeypatch):
    target = tmp_path / "data" / "matrices" / "counter_matrix.parquet"
    target.parent.mkdir(parents=True)
    target.write_text("dummy")
    monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("builtins.input", lambda _: "n")

    cli.clean_cmd([])
    assert target.exists()


def test_clean_with_yes_deletes_targets(tmp_path: Path, monkeypatch):
    ds_file = tmp_path / "data" / "datasets" / "EU" / "match.json"
    state_file = tmp_path / "data" / "datasets" / "EU" / ".scrape_state.json"
    ds_file.parent.mkdir(parents=True)
    ds_file.write_text("[]")
    state_file.write_text("{}")
    monkeypatch.setattr(cli, "PROJECT_ROOT", tmp_path)

    cli.clean_cmd(["--yes"])
    assert not ds_file.exists()
    assert not state_file.exists()


def test_scrap_cmd_forwards_args_to_scrape_world_data():
    with patch("src.pipeline.scraper.scrape_world_data") as mock_scrape:
        cli.scrap_cmd(["--patches", "16.23", "16.24", "--game-count", "50", "--fresh"])
        mock_scrape.assert_called_once()
        kwargs = mock_scrape.call_args.kwargs
        assert kwargs["patches"] == ["16.23", "16.24"]
        assert kwargs["game_count"] == 50
        assert kwargs["fresh"] is True
        assert kwargs["no_scrape"] is False


def test_dev_terminates_both_subprocesses_on_interrupt(monkeypatch):
    proc1 = MagicMock()
    proc2 = MagicMock()
    proc1.poll.return_value = None
    proc2.poll.return_value = None
    proc1.wait.side_effect = KeyboardInterrupt()

    procs = iter([proc1, proc2])
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **kw: next(procs))

    cli.dev_cmd([])
    proc1.terminate.assert_called_once()
    proc2.terminate.assert_called_once()


def test_dev_escalates_to_kill_on_timeout_during_cleanup(monkeypatch):
    proc1 = MagicMock()
    proc2 = MagicMock()
    proc1.poll.return_value = None
    proc2.poll.return_value = None
    proc1.wait.side_effect = [
        KeyboardInterrupt(),
        subprocess.TimeoutExpired(cmd="backend", timeout=5),
        None,
    ]
    proc2.wait.side_effect = [
        subprocess.TimeoutExpired(cmd="frontend", timeout=5),
        None,
    ]

    popen_kwargs = []
    procs = iter([proc1, proc2])

    def fake_popen(*args, **kwargs):
        popen_kwargs.append(kwargs)
        return next(procs)

    monkeypatch.setattr(cli.subprocess, "Popen", fake_popen)

    cli.dev_cmd([])
    assert all(kw.get("start_new_session") is True for kw in popen_kwargs)
    proc1.terminate.assert_called_once()
    proc1.kill.assert_called_once()
    proc2.terminate.assert_called_once()
    proc2.kill.assert_called_once()
