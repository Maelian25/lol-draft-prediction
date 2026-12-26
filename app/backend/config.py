"""Single source of truth for backend paths, settings, and model specs."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Tuple

from dotenv import load_dotenv
import torch

BACKEND_DIR = Path("./app/backend")
MODELS_DIR = BACKEND_DIR / "models"
RUNS_DIR = Path("./runs")
PROCESSED_DIR = Path("./data/processed")
GAME_STATES_PATH = Path("./data/representation/game_states.parquet")
SYNERGY_MATRIX_PATH = Path("./data/matrices/synergy_matrix.parquet")
COUNTER_MATRIX_PATH = Path("./data/matrices/counter_matrix.parquet")
CHAMPION_EMBEDDINGS_PATH = Path("./data/representation/champion_embeddings.parquet")
V3_WR_ENSEMBLE_PATH = Path("./data/v3/wr_ensemble.pt")
V3_WR_METRICS_PATH = Path("./data/v3/wr_ensemble_metrics.json")

DEFAULT_CORS_ORIGINS: Tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
)


@dataclass(frozen=True)
class BackendModelSpec:
    id: int
    key: str
    name: str
    label: str
    ckpt_dir: str
    ckpt_prefix: str

    @property
    def filename(self) -> str:
        return f"{self.key}_model.pth"


MODEL_SPECS: Tuple[BackendModelSpec, ...] = (
    BackendModelSpec(1, "mlp", "DraftMLPModel", "MLP (Residual)", "data/MLP_checkpoints", "mlp"),
    BackendModelSpec(2, "transformer", "DraftTransformer", "Draft Transformer", "data/TRANSFORMER_checkpoints", "transformer"),
    BackendModelSpec(3, "graphnet", "DraftGraphNet", "Draft GraphNet", "data/GRAPHNET_checkpoints", "best_model"),
    BackendModelSpec(4, "v3", "DraftV3Net", "Draft V3 (Zero-Scratch)", "data/V3_checkpoints", "best_v3"),
)

MODEL_SPECS_BY_KEY = {s.key: s for s in MODEL_SPECS}
MODEL_SPECS_BY_ID = {s.id: s for s in MODEL_SPECS}
TRAINING_CHECKPOINT_DIRS = {s.key: (s.ckpt_dir, s.ckpt_prefix) for s in MODEL_SPECS}

EXTRA_HF_ARTIFACTS: Tuple[Tuple[Path, str], ...] = (
    (V3_WR_ENSEMBLE_PATH, "wr_ensemble.pt"),
)


def load_backend_env() -> None:
    load_dotenv(BACKEND_DIR / ".env")
    load_dotenv("./.env")


def get_inference_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_cors_origins() -> list[str]:
    load_backend_env()
    extra = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
    return list(DEFAULT_CORS_ORIGINS) + extra
