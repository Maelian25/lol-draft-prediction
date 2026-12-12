import os
from pathlib import Path
from typing import Optional

import requests
from dotenv import load_dotenv

from src.utils.logger_config import get_logger

logger = get_logger("ModelHub", "draft_api.log", consolidated_file=None)

DEFAULT_MODELS_DIR = "./app/backend/models"


def _resolve_model_url(model_type: str) -> Optional[str]:
    """Resolve the remote download URL for a model without requiring AWS.

    Supports:
    - ``MODEL_BASE_URL``: direct base URL (e.g. GitHub Releases download URL)
    - ``HF_MODEL_REPO``: Hugging Face Hub repo ID (e.g. ``username/lol-draft-prediction``)
    """
    load_dotenv("./app/backend/.env")
    model_filename = f"{model_type}_model.pth"

    base_url = os.getenv("MODEL_BASE_URL", "").strip().rstrip("/")
    if base_url:
        return f"{base_url}/{model_filename}"

    hf_repo = os.getenv("HF_MODEL_REPO", "").strip().strip("/")
    if hf_repo:
        hf_revision = os.getenv("HF_MODEL_REVISION", "main").strip() or "main"
        return f"https://huggingface.co/{hf_repo}/resolve/{hf_revision}/{model_filename}"

    return None


def download_model_from_hub(
    model_type: str,
    download_dir: str = DEFAULT_MODELS_DIR,
    timeout: int = 120,
) -> Optional[str]:
    """Download a model checkpoint from Hugging Face Hub or a direct HTTP URL.

    Returns the local file path if downloaded, or ``None`` if no remote source
    is configured or the download fails.
    """
    url = _resolve_model_url(model_type)
    if not url:
        logger.info(
            "No remote model URL configured for '%s' (set HF_MODEL_REPO or MODEL_BASE_URL).",
            model_type,
        )
        return None

    os.makedirs(download_dir, exist_ok=True)
    local_path = Path(download_dir) / f"{model_type}_model.pth"
    tmp_path = Path(download_dir) / f".{model_type}_model.pth.tmp"

    headers = {}
    hf_token = os.getenv("HF_TOKEN", "").strip()
    if hf_token and "huggingface.co" in url:
        headers["Authorization"] = f"Bearer {hf_token}"

    try:
        logger.info("Downloading model '%s' from %s...", model_type, url)
        with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            with open(tmp_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        tmp_path.replace(local_path)
        logger.info("Downloaded model '%s' to %s", model_type, local_path)
        return str(local_path)
    except Exception as e:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        logger.warning(
            "Could not download model '%s' from %s: %s", model_type, url, e
        )
        return None


def download_models(
    model_types: list[str] | None = None,
    download_dir: str = DEFAULT_MODELS_DIR,
) -> dict[str, Optional[str]]:
    """Download multiple model checkpoints using the configured free hosting."""
    if model_types is None:
        model_types = ["transformer", "mlp"]
    return {
        model_type: download_model_from_hub(model_type, download_dir=download_dir)
        for model_type in model_types
    }
