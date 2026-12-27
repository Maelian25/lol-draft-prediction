"""Unified, plug-and-play training & benchmarking framework for LoL draft models.

Quickstart:
    .venv/bin/python -m src.training --list-models
    .venv/bin/python -m src.training --model v3 --epochs 12 --export-backend
    .venv/bin/python -m src.training --model mlp --epochs 14 --train-wr --export-backend
    .venv/bin/python -m src.training --benchmark
"""

from src.ML_models.base import BaseDraftModel, LegacyTupleDraftModel
from src.training.common import (
    MultiTaskLossWrapper,
    expand_mask,
    mask_used_champs,
    masked_label_smoothed_ce,
    select_device,
)
from src.training.data import DraftV3Data
from src.training.registry import (
    ModelContext,
    ModelSpec,
    build_model,
    get_model_spec,
    list_api_specs,
    list_models,
    register_model,
)


def __getattr__(name: str):
    if name in ("UnifiedTrainer", "benchmark_models", "evaluate_model"):
        from src.training import trainer

        return getattr(trainer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "BaseDraftModel",
    "DraftV3Data",
    "LegacyTupleDraftModel",
    "ModelContext",
    "ModelSpec",
    "MultiTaskLossWrapper",
    "UnifiedTrainer",
    "benchmark_models",
    "build_model",
    "evaluate_model",
    "expand_mask",
    "get_model_spec",
    "list_api_specs",
    "list_models",
    "mask_used_champs",
    "masked_label_smoothed_ce",
    "register_model",
    "select_device",
]
