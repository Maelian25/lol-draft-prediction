"""Compatibility shim re-exporting from `app.backend.service`."""

from app.backend.config import TRAINING_CHECKPOINT_DIRS
from app.backend.service import (
    compute_draft_scores,
    find_best_checkpoint as get_best_checkpoint,
    load_models,
    load_state_dict as _load_state_dict,
    postprocess_output,
    predict_with_model,
    preprocess_input,
    resolve_checkpoint as get_checkpoint,
)

__all__ = [
    "TRAINING_CHECKPOINT_DIRS",
    "_load_state_dict",
    "compute_draft_scores",
    "get_best_checkpoint",
    "get_checkpoint",
    "load_models",
    "postprocess_output",
    "predict_with_model",
    "preprocess_input",
]
