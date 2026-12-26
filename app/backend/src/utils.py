import os
from pathlib import Path
from typing import Optional

import requests
from dotenv import load_dotenv

from src.utils.logger_config import get_logger

logger = get_logger("ModelHub", "draft_api.log", consolidated_file=None)

DEFAULT_MODELS_DIR = "./app/backend/models"
ALL_MODEL_TYPES = ["v3", "graphnet", "transformer", "mlp"]


def _load_env() -> None:
    load_dotenv("./app/backend/.env")
    load_dotenv("./.env")


def _resolve_artifact_url(filename: str) -> Optional[str]:
    """Resolve the remote download URL for a model or artifact file.

    Supports:
    - ``MODEL_BASE_URL``: direct base URL (e.g. GitHub Releases download URL)
    - ``HF_MODEL_REPO``: Hugging Face Hub repo ID (e.g. ``username/lol-draft-models``)
    """
    _load_env()

    base_url = os.getenv("MODEL_BASE_URL", "").strip().rstrip("/")
    if base_url:
        return f"{base_url}/{filename}"

    hf_repo = os.getenv("HF_MODEL_REPO", "").strip().strip("/")
    if hf_repo:
        hf_revision = os.getenv("HF_MODEL_REVISION", "main").strip() or "main"
        return f"https://huggingface.co/{hf_repo}/resolve/{hf_revision}/{filename}"

    return None


def download_artifact_from_hub(
    filename: str,
    target_path: str,
    timeout: int = 120,
) -> Optional[str]:
    """Download an artifact (checkpoint or v3 calibration file) from HF Hub or HTTP URL."""
    url = _resolve_artifact_url(filename)
    if not url:
        logger.info(
            "No remote URL configured for '%s' (set HF_MODEL_REPO or MODEL_BASE_URL).",
            filename,
        )
        return None

    dest = Path(target_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f".{dest.name}.tmp")

    headers = {}
    hf_token = os.getenv("HF_TOKEN", "").strip()
    if hf_token and "huggingface.co" in url:
        headers["Authorization"] = f"Bearer {hf_token}"

    try:
        logger.info("Downloading '%s' from %s...", filename, url)
        with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            with open(tmp_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        tmp_path.replace(dest)
        logger.info("Downloaded '%s' to %s", filename, dest)
        return str(dest)
    except Exception as e:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        logger.warning("Could not download '%s' from %s: %s", filename, url, e)
        return None


def download_model_from_hub(
    model_type: str,
    download_dir: str = DEFAULT_MODELS_DIR,
    timeout: int = 120,
) -> Optional[str]:
    """Download a model checkpoint from Hugging Face Hub or a direct HTTP URL."""
    filename = f"{model_type}_model.pth"
    target = str(Path(download_dir) / filename)
    return download_artifact_from_hub(filename, target, timeout=timeout)


def download_models(
    model_types: list[str] | None = None,
    download_dir: str = DEFAULT_MODELS_DIR,
) -> dict[str, Optional[str]]:
    """Download multiple model checkpoints using the configured free hosting."""
    if model_types is None:
        model_types = list(ALL_MODEL_TYPES)
    return {
        model_type: download_model_from_hub(model_type, download_dir=download_dir)
        for model_type in model_types
    }
