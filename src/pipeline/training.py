"""Unified training pipeline entrypoint routing all models through `UnifiedTrainer`."""

from __future__ import annotations

import os
from typing import Any

from src.training.registry import list_models
from src.training.trainer import UnifiedTrainer
from src.utils.logger_config import get_logger

logger = get_logger("training", "training.log")

MATCHES_V3_PATH = "data/v3/matches_v3.pt"
PRIORS_V3_PATH = "data/v3/priors_v3.pt"


def ensure_v3_artifacts(rebuild: bool = False) -> None:
    """Build clean role-slotted dataset & leak-free priors when missing or `--rebuild`."""
    if rebuild or not os.path.exists(MATCHES_V3_PATH):
        from src.training.dataset import build_v3_dataset

        logger.info("Building clean role-slotted dataset -> %s", MATCHES_V3_PATH)
        build_v3_dataset(out_path=MATCHES_V3_PATH)

    if rebuild or not os.path.exists(PRIORS_V3_PATH):
        from src.training.features import build_v3_priors

        logger.info("Building leak-free domain priors -> %s", PRIORS_V3_PATH)
        build_v3_priors(matches_path=MATCHES_V3_PATH, out_path=PRIORS_V3_PATH)


def run_training(
    matches_states: Any = None,
    rebuild: bool = False,
    model_choice: str = "v3",
    load_from_checkpoint: bool = False,
) -> dict[str, Any]:
    """Train any registered architecture (`v3`, `graphnet`, `transformer`, `mlp`, ...) via `UnifiedTrainer`."""
    del matches_states, load_from_checkpoint  # kept in signature for CLI backward compatibility
    key = model_choice.lower().strip()
    if key not in list_models():
        raise ValueError(f"Unknown model '{model_choice}'. Available: {list_models()}")

    ensure_v3_artifacts(rebuild=rebuild)
    logger.info("Training '%s' via UnifiedTrainer", key)
    trainer = UnifiedTrainer(
        key,
        matches_path=MATCHES_V3_PATH,
        priors_path=PRIORS_V3_PATH,
        export_backend=True,
    )
    return trainer.train()
