"""Consolidate LoL match JSONs to Parquet and sync with Hugging Face Datasets."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import pandas as pd

from src.utils.constants import DATASETS_FOLDER
from src.utils.logger_config import get_logger

logger = get_logger("HFDataset", "data_helper.log")

DEFAULT_PROCESSED_DIR = "./data/processed"


def _normalize_nested_list(value: Any) -> Any:
    """Convert pyarrow/numpy array columns back into plain Python lists of dicts."""
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, list):
        return [dict(item) if isinstance(item, dict) else item for item in value]
    return value


def _default_filename(patches: Optional[List[str]] = None) -> str:
    if patches:
        slug = "_".join(sorted(set(str(p) for p in patches)))
        return f"matches_{slug}.parquet"
    return "matches_all.parquet"


def consolidate_local_datasets(
    datasets_dir: str = DATASETS_FOLDER,
    patches: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Read all scraped JSONs under ``datasets_dir`` and dedupe by ``match_id``."""
    base = Path(datasets_dir)
    if not base.exists():
        raise FileNotFoundError(f"Datasets folder not found: {datasets_dir}")

    allowed_patches = set(str(p) for p in patches) if patches else None
    all_matches: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    file_count = 0

    for json_path in sorted(base.rglob("*.json")):
        if json_path.name.startswith("."):
            continue
        try:
            with open(json_path, "r", encoding="utf-8") as fh:
                records = json.load(fh)
        except Exception as exc:
            logger.warning(f"Skipping unreadable JSON {json_path}: {exc}")
            continue

        if not isinstance(records, list):
            continue

        file_count += 1
        region_hint = json_path.parent.name if json_path.parent != base else ""
        for rec in records:
            if not isinstance(rec, dict):
                continue
            if allowed_patches is not None:
                version = str(rec.get("game_version", ""))
                if version not in allowed_patches:
                    continue
            mid = rec.get("match_id")
            if mid is not None:
                mid_str = str(mid)
                if mid_str in seen_ids:
                    continue
                seen_ids.add(mid_str)
            row = dict(rec)
            if region_hint and "region" not in row:
                row["region"] = region_hint
            all_matches.append(row)

    if not all_matches:
        raise RuntimeError(
            f"No matching records found under {datasets_dir}"
            + (f" for patches={sorted(allowed_patches)}" if allowed_patches else "")
        )

    logger.info(
        f"Consolidated {len(all_matches)} unique matches "
        f"from {file_count} JSON file(s)."
    )
    return pd.DataFrame(all_matches)


def export_dataset_parquet(
    output_path: Optional[str | Path] = None,
    datasets_dir: str = DATASETS_FOLDER,
    patches: Optional[List[str]] = None,
) -> Path:
    """Consolidate local JSON batches into a single atomic Parquet file."""
    df = consolidate_local_datasets(datasets_dir=datasets_dir, patches=patches)

    if output_path is None:
        target = Path(DEFAULT_PROCESSED_DIR) / _default_filename(patches)
    else:
        target = Path(output_path)

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")
    try:
        df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    logger.info(f"Exported {len(df)} matches to {target}")
    return target


def load_dataset_parquet(
    path: str | Path,
    patches: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Load a Parquet dataset and restore Python lists for picks/bans."""
    parquet_path = Path(path)
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parquet dataset not found: {parquet_path}")

    df = pd.read_parquet(parquet_path)
    for col in ("picks", "bans"):
        if col in df.columns:
            df[col] = df[col].map(_normalize_nested_list)

    if patches and "game_version" in df.columns:
        allowed = set(str(p) for p in patches)
        df = df[df["game_version"].astype(str).isin(allowed)].reset_index(drop=True)

    logger.info(f"Loaded {len(df)} matches from {parquet_path}")
    return df


def _import_hf_hub():
    try:
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is required : "
            "install it using `uv pip install huggingface_hub`"
        ) from exc
    return HfApi, hf_hub_download


def upload_dataset_hf(
    repo_id: str,
    filename: Optional[str] = None,
    datasets_dir: str = DATASETS_FOLDER,
    patches: Optional[List[str]] = None,
    private: bool = True,
    token: Optional[str] = None,
    update_latest: bool = True,
    dataset_file: Optional[str | Path] = None,
    rebuild: bool = False,
) -> Path:
    """Upload an existing Parquet dataset or export local JSONs to Parquet first."""
    HfApi, _ = _import_hf_hub()

    if dataset_file is not None:
        local_parquet = Path(dataset_file)
        if not local_parquet.exists():
            raise FileNotFoundError(f"Parquet dataset not found: {local_parquet}")
        target_name = filename or local_parquet.name
    else:
        target_name = filename or _default_filename(patches)
        candidate = Path(DEFAULT_PROCESSED_DIR) / target_name
        if candidate.exists() and not rebuild:
            logger.info(f"Reusing existing Parquet dataset: {candidate}")
            local_parquet = candidate
        else:
            local_parquet = export_dataset_parquet(
                output_path=candidate,
                datasets_dir=datasets_dir,
                patches=patches,
            )

    api = HfApi(token=token or os.getenv("HF_TOKEN"))
    api.create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        private=private,
        exist_ok=True,
    )
    api.upload_file(
        path_or_fileobj=str(local_parquet),
        path_in_repo=target_name,
        repo_id=repo_id,
        repo_type="dataset",
    )
    logger.info(f"Uploaded {local_parquet} -> hf://datasets/{repo_id}/{target_name}")

    if update_latest and target_name != "latest.parquet":
        api.upload_file(
            path_or_fileobj=str(local_parquet),
            path_in_repo="latest.parquet",
            repo_id=repo_id,
            repo_type="dataset",
        )
        logger.info(f"Updated hf://datasets/{repo_id}/latest.parquet")

    return local_parquet


def download_dataset_hf(
    repo_id: str,
    filename: str = "latest.parquet",
    output_dir: str | Path = DEFAULT_PROCESSED_DIR,
    token: Optional[str] = None,
) -> Path:
    """Download a Parquet dataset from Hugging Face Datasets into ``output_dir``."""
    _, hf_hub_download = _import_hf_hub()

    dest_dir = Path(output_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        local_dir=str(dest_dir),
        token=token or os.getenv("HF_TOKEN"),
    )
    logger.info(f"Downloaded hf://datasets/{repo_id}/{filename} -> {downloaded}")
    return Path(downloaded)


def load_world_dataset(
    hf_repo: Optional[str] = None,
    hf_file: str = "latest.parquet",
    dataset_file: Optional[str] = None,
    patches: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Load ``df_world`` from either a local Parquet file or Hugging Face Datasets."""
    if dataset_file:
        return load_dataset_parquet(dataset_file, patches=patches)
    if hf_repo:
        local_path = download_dataset_hf(repo_id=hf_repo, filename=hf_file)
        return load_dataset_parquet(local_path, patches=patches)
    raise ValueError("Either dataset_file or hf_repo must be provided.")
