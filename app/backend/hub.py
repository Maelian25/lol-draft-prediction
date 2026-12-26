"""Remote artifact downloader (Hugging Face Hub or direct HTTP mirror)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import requests

from app.backend.config import MODEL_SPECS, MODELS_DIR, load_backend_env
from src.utils.logger_config import get_logger

logger = get_logger("ModelHub", "draft_api.log", consolidated_file=None)


def resolve_artifact_url(filename: str) -> Optional[str]:
    load_backend_env()
    base_url = os.getenv("MODEL_BASE_URL", "").strip().rstrip("/")
    if base_url:
        return f"{base_url}/{filename}"

    hf_repo = os.getenv("HF_MODEL_REPO", "").strip().strip("/")
    if hf_repo:
        revision = os.getenv("HF_MODEL_REVISION", "main").strip() or "main"
        return f"https://huggingface.co/{hf_repo}/resolve/{revision}/{filename}"
    return None


def download_artifact_from_hub(
    filename: str,
    target_path: str | Path,
    timeout: int = 120,
) -> Optional[str]:
    url = resolve_artifact_url(filename)
    if not url:
        logger.info("No remote URL configured for '%s' (set HF_MODEL_REPO or MODEL_BASE_URL).", filename)
        return None

    dest = Path(target_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp")

    headers = {}
    hf_token = os.getenv("HF_TOKEN", "").strip()
    if hf_token and "huggingface.co" in url:
        headers["Authorization"] = f"Bearer {hf_token}"

    try:
        logger.info("Downloading '%s' from %s...", filename, url)
        with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        tmp.replace(dest)
        logger.info("Downloaded '%s' to %s", filename, dest)
        return str(dest)
    except Exception as exc:
        tmp.unlink(missing_ok=True)
        logger.warning("Could not download '%s' from %s: %s", filename, url, exc)
        return None


def download_model_from_hub(
    model_type: str,
    download_dir: str | Path = MODELS_DIR,
    timeout: int = 120,
) -> Optional[str]:
    filename = f"{model_type}_model.pth"
    return download_artifact_from_hub(filename, Path(download_dir) / filename, timeout=timeout)


def download_models(
    model_types: list[str] | None = None,
    download_dir: str | Path = MODELS_DIR,
) -> dict[str, Optional[str]]:
    keys = model_types if model_types is not None else [s.key for s in MODEL_SPECS]
    return {k: download_model_from_hub(k, download_dir=download_dir) for k in keys}
