"""Unified, plug-and-play training & benchmarking framework for LoL draft models.

Quickstart:
    .venv/bin/python -m src.training.trainer --list-models
    .venv/bin/python -m src.training.trainer --model v3 --epochs 12 --export-backend
    .venv/bin/python -m src.training.trainer --model mlp --epochs 12 --train-wr --export-backend
    .venv/bin/python -m src.training.trainer --benchmark
"""

from src.training.adapters import DictModelAdapter, LegacyModelAdapter, UnifiedModelAdapter
from src.training.data import DraftV3Data
from src.training.registry import (
    ModelContext,
    ModelSpec,
    build_model,
    get_model_spec,
    list_models,
    register_model,
)
from src.training.trainer import UnifiedTrainer, benchmark_models

__all__ = [
    "DictModelAdapter",
    "DraftV3Data",
    "LegacyModelAdapter",
    "ModelContext",
    "ModelSpec",
    "UnifiedModelAdapter",
    "UnifiedTrainer",
    "benchmark_models",
    "build_model",
    "get_model_spec",
    "list_models",
    "register_model",
]
