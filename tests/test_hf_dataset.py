import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.utils import hf_dataset


def _sample_match(mid: str, version: str) -> dict:
    return {
        "match_id": mid,
        "game_version": version,
        "game_duration": 28.5,
        "game_creation": "2026-12-10 12:00:00",
        "picks": [
            {"side": "blue", "championId": 1, "position": "TOP", "order": 1},
            {"side": "red", "championId": 2, "position": "TOP", "order": 1},
        ],
        "bans": [
            {"side": "blue", "championId": 10, "order": 1},
            {"side": "red", "championId": 11, "order": 1},
        ],
        "blue_side_win": True,
        "missing_ban": False,
    }


def test_export_and_load_parquet_roundtrip_dedupes_and_restores_lists(tmp_path: Path):
    eu_dir = tmp_path / "datasets" / "EU"
    kr_dir = tmp_path / "datasets" / "KR"
    eu_dir.mkdir(parents=True)
    kr_dir.mkdir(parents=True)

    (eu_dir / "EU_challenger_1.json").write_text(
        json.dumps([_sample_match("M1", "16.23"), _sample_match("M2", "16.24")]),
        encoding="utf-8",
    )
    (eu_dir / "EU_challenger_2.json").write_text(
        json.dumps([_sample_match("M2", "16.24"), _sample_match("M3", "16.22")]),
        encoding="utf-8",
    )
    (eu_dir / ".scrape_state.json").write_text(
        json.dumps({"completed_elos": ["challenger"]}), encoding="utf-8"
    )
    (kr_dir / "KR_challenger_1.json").write_text(
        json.dumps([_sample_match("M4", "16.24")]), encoding="utf-8"
    )

    out_path = tmp_path / "processed" / "matches_16.23_16.24.parquet"
    exported = hf_dataset.export_dataset_parquet(
        output_path=out_path,
        datasets_dir=str(tmp_path / "datasets"),
        patches=["16.23", "16.24"],
    )
    assert exported == out_path
    assert out_path.exists()

    df = hf_dataset.load_dataset_parquet(out_path)
    assert set(df["match_id"].tolist()) == {"M1", "M2", "M4"}
    assert isinstance(df.iloc[0]["picks"], list)
    assert isinstance(df.iloc[0]["picks"][0], dict)
    assert isinstance(df.iloc[0]["bans"], list)
    assert isinstance(df.iloc[0]["bans"][0], dict)

    df_only_24 = hf_dataset.load_dataset_parquet(out_path, patches=["16.24"])
    assert set(df_only_24["match_id"].tolist()) == {"M2", "M4"}


def test_upload_and_download_dataset_hf(tmp_path: Path, monkeypatch):
    eu_dir = tmp_path / "datasets" / "EU"
    eu_dir.mkdir(parents=True)
    (eu_dir / "EU_challenger_1.json").write_text(
        json.dumps([_sample_match("M1", "16.24")]), encoding="utf-8"
    )
    monkeypatch.setattr(
        hf_dataset, "DEFAULT_PROCESSED_DIR", str(tmp_path / "processed")
    )

    mock_api_instance = MagicMock()
    mock_hf_api_cls = MagicMock(return_value=mock_api_instance)
    downloaded_file = tmp_path / "processed" / "matches_16.24.parquet"
    mock_download = MagicMock(return_value=str(downloaded_file))

    with patch.object(
        hf_dataset, "_import_hf_hub", return_value=(mock_hf_api_cls, mock_download)
    ):
        local_pq = hf_dataset.upload_dataset_hf(
            repo_id="user/lol-dataset",
            datasets_dir=str(tmp_path / "datasets"),
            patches=["16.24"],
            private=True,
            token="hf_test",
        )
        assert local_pq.exists()
        mock_api_instance.create_repo.assert_called_once_with(
            repo_id="user/lol-dataset",
            repo_type="dataset",
            private=True,
            exist_ok=True,
        )
        assert mock_api_instance.upload_file.call_count == 2
        uploaded_paths = [
            call.kwargs["path_in_repo"]
            for call in mock_api_instance.upload_file.call_args_list
        ]
        assert uploaded_paths == ["matches_16.24.parquet", "latest.parquet"]

        df = hf_dataset.load_world_dataset(
            hf_repo="user/lol-dataset", hf_file="matches_16.24.parquet"
        )
        mock_download.assert_called_once()
        assert df["match_id"].tolist() == ["M1"]


def test_cli_analyze_and_train_with_hf_and_local_parquet(tmp_path: Path):
    import pandas as pd
    from src.lol_draft_prediction import cli

    fake_df = pd.DataFrame([_sample_match("M1", "16.24")])

    with (
        patch(
            "src.utils.hf_dataset.load_world_dataset", return_value=fake_df
        ) as m_load,
        patch("src.pipeline.scraper.scrape_world_data") as m_scrape,
        patch("src.pipeline.analysis.run_analysis", return_value=fake_df) as m_analysis,
        patch("src.pipeline.training.run_training") as m_train,
    ):
        cli.analyze_cmd(
            ["--from-hf", "user/lol-ds", "--patches", "16.24", "--no-plots"]
        )
        m_scrape.assert_not_called()
        m_load.assert_called_once_with(
            hf_repo="user/lol-ds",
            hf_file="latest.parquet",
            dataset_file=None,
            patches=["16.24"],
        )
        m_analysis.assert_called_once()

        m_load.reset_mock()
        cli.train_cmd(
            [
                "--dataset-file",
                str(tmp_path / "m.parquet"),
                "--model",
                "mlp",
                "--rebuild",
            ]
        )
        m_scrape.assert_not_called()
        m_load.assert_called_once_with(
            hf_repo=None,
            hf_file="latest.parquet",
            dataset_file=str(tmp_path / "m.parquet"),
            patches=None,
        )
        m_train.assert_called_once()


def test_upload_dataset_reuses_existing_parquet_unless_rebuild(
    tmp_path: Path, monkeypatch
):
    monkeypatch.setattr(
        hf_dataset, "DEFAULT_PROCESSED_DIR", str(tmp_path / "processed")
    )
    existing = tmp_path / "processed" / "matches_16.24.parquet"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"PAR1_EXISTING")

    mock_api_instance = MagicMock()
    mock_hf_api_cls = MagicMock(return_value=mock_api_instance)

    with (
        patch.object(
            hf_dataset, "_import_hf_hub", return_value=(mock_hf_api_cls, MagicMock())
        ),
        patch.object(hf_dataset, "export_dataset_parquet") as mock_export,
    ):
        res = hf_dataset.upload_dataset_hf(
            repo_id="user/lol-dataset",
            patches=["16.24"],
            token="hf_test",
        )
        assert res == existing
        mock_export.assert_not_called()
        assert mock_api_instance.upload_file.call_count == 2

        hf_dataset.upload_dataset_hf(
            repo_id="user/lol-dataset",
            patches=["16.24"],
            token="hf_test",
            rebuild=True,
        )
        mock_export.assert_called_once()
