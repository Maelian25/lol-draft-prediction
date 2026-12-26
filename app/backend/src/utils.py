"""Compatibility shim re-exporting from `app.backend.hub`."""

from app.backend.hub import (
    download_artifact_from_hub,
    download_model_from_hub,
    download_models,
)

__all__ = [
    "download_artifact_from_hub",
    "download_model_from_hub",
    "download_models",
]
