"""
FastAPI application for League of Legends draft prediction.

This module provides REST API endpoints for:
- Health check & model status
- Listing available prediction models
- Listing League of Legends champions (metadata & Data Dragon icons)
- Making draft predictions using loaded models

Models are loaded at startup and cached for efficient prediction requests.
"""

from contextlib import asynccontextmanager
import os
from time import perf_counter
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import torch

from app.backend.src import predictor
from app.backend.src.model_telemetry import get_models_overview
from src.utils.champion_meta_stats import get_champions_meta_stats
from src.utils.champions_helper import DDRAGONVERSION, get_champions_list
from src.utils.logger_config import get_logger

# Initialize logger for the application (kept separate from training pipeline.log)
logger = get_logger("DraftAPI", "draft_api.log", consolidated_file=None)

# Model instances cache (populated at startup and reused for all predictions)
model_instances: dict[int, torch.nn.Module] = {}
model_metadata: dict[int, dict[str, Any]] = {}


class DraftInput(BaseModel):
    """Input model for draft prediction requests.

    Attributes:
        model_id: ID of the model to use for prediction (1=MLP, 2=Transformer)
        current_blue_picks: List of champion IDs picked by blue team
        current_blue_bans: List of champion IDs banned by blue team
        current_red_picks: List of champion IDs picked by red team
        current_red_bans: List of champion IDs banned by red team
        blue_roles_available: List of 5 flags (1=available, 0=taken) for [TOP, JUNGLE, MID, BOT, SUP]
        red_roles_available: List of 5 flags (1=available, 0=taken) for [TOP, JUNGLE, MID, BOT, SUP]
        step: Current step in the draft (0-19)
        next_phase: Next phase happening (1=pick, 0=ban)
        next_side: Next side taking action (1=blue, 0=red)
    """

    model_id: int = Field(default=4, ge=1)
    current_blue_picks: list[str] = Field(default_factory=list)
    current_blue_bans: list[str] = Field(default_factory=list)
    current_red_picks: list[str] = Field(default_factory=list)
    current_red_bans: list[str] = Field(default_factory=list)
    blue_roles_available: list[int] = Field(
        default_factory=lambda: [1, 1, 1, 1, 1], min_length=5, max_length=5
    )
    red_roles_available: list[int] = Field(
        default_factory=lambda: [1, 1, 1, 1, 1], min_length=5, max_length=5
    )
    blue_pick_roles: list[int | None] | None = None
    red_pick_roles: list[int | None] | None = None
    target_role: int | None = Field(default=None, ge=0, le=4)
    otp_penalty: float = Field(default=0.18, ge=0.0, le=1.0)
    wr_boost: float = Field(default=0.12, ge=0.0, le=1.0)
    step: int = Field(default=0, ge=0, le=19)
    next_phase: int = Field(default=0, ge=0, le=1)
    next_side: int = Field(default=1, ge=0, le=1)


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    """Manage the application lifecycle: load models and warm champion cache at startup."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    models = predictor.load_models(device=device, metadata_out=model_metadata)
    model_instances.update(models)
    logger.info(f"Successfully loaded {len(model_instances)} model(s) into cache")

    try:
        champions = get_champions_list()
        logger.info(f"Cached {len(champions)} champions from Data Dragon {DDRAGONVERSION}")
    except Exception as e:
        logger.warning(f"Could not pre-warm champion cache at startup: {e}")

    yield

    logger.info("Server shutdown initiated. Releasing resources.")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    logger.info("Resources released. Shutdown complete.")


fastapi_app = FastAPI(title="Draft predictor API", version="1.1.0", lifespan=lifespan)

default_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
extra_origins = [
    o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()
]

fastapi_app.add_middleware(
    CORSMiddleware,
    allow_origins=default_origins + extra_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@fastapi_app.get("/health")
def health_check():
    """Return server health and model loading status."""
    return {
        "status": "ok",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "models": list(model_metadata.values()),
    }


@fastapi_app.get("/models")
def model_list():
    """Retrieve the list of available models with their metadata."""
    logger.debug(f"Models list requested. Available models: {list(model_metadata.values())}")
    return list(model_metadata.values())


@fastapi_app.get("/models/overview")
def models_overview():
    """Retrieve detailed model telemetry, TensorBoard run curves, and dataset stats."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return get_models_overview(model_instances, model_metadata, device)


@fastapi_app.get("/champions")
def champions_list(locale: str = "en_US"):
    """Retrieve League of Legends champions metadata and Data Dragon icon URLs."""
    try:
        champions = get_champions_list(locale=locale)
        return {
            "version": DDRAGONVERSION,
            "locale": locale,
            "count": len(champions),
            "champions": champions,
        }
    except Exception as e:
        logger.error(f"Failed to load champions list: {e}", exc_info=True)
        raise HTTPException(status_code=503, detail="Unable to load champions data")


@fastapi_app.get("/champions/meta")
def champions_meta(region: str = "ALL"):
    """Retrieve aggregated Challenger draft & winrate telemetry per champion."""
    try:
        return get_champions_meta_stats(region=region)
    except Exception as e:
        logger.error(f"Failed to compute champions meta stats: {e}", exc_info=True)
        raise HTTPException(status_code=503, detail="Unable to compute meta stats")


@fastapi_app.post("/predict")
async def predict_draft(data: DraftInput):
    """Generate draft predictions based on the current game state."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = model_instances.get(data.model_id)
    if model is None:
        logger.warning(
            f"Prediction requested with non-existent model ID: {data.model_id}"
        )
        raise HTTPException(status_code=404, detail=f"Model {data.model_id} not found")

    meta = model_metadata.get(data.model_id, {})
    weights_loaded = bool(meta.get("weights_loaded", False))

    used_champ_ids: set[int] = set()
    for lst in (
        data.current_blue_picks,
        data.current_blue_bans,
        data.current_red_picks,
        data.current_red_bans,
    ):
        for cid in lst:
            if str(cid).isdigit():
                used_champ_ids.add(int(cid))

    t0 = perf_counter()
    with torch.no_grad():
        tensors, id2idx = predictor.preprocess_input(data, device=device)
        draft_scores = predictor.compute_draft_scores(
            data.current_blue_picks, data.current_red_picks
        )

        try:
            champ_logits, role_logits, wr_logits = predictor.predict_with_model(
                model,
                tensors,
                otp_penalty=data.otp_penalty,
                wr_boost=data.wr_boost,
                target_role=data.target_role,
                blue_pick_roles=data.blue_pick_roles,
                red_pick_roles=data.red_pick_roles,
            )
        except Exception as e:
            logger.error(f"Model prediction failed: {str(e)}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Model prediction failed: {e}")

        result = predictor.postprocess_output(
            champ_logits,
            role_logits,
            wr_logits,
            id2idx,
            used_champ_ids=used_champ_ids,
            weights_loaded=weights_loaded,
            next_side=data.next_side,
            draft_scores=draft_scores,
        )
        elapsed_ms = (perf_counter() - t0) * 1000.0
        top1 = result["top_champions"][0] if result["top_champions"] else None
        logger.info(
            f"POST /predict ({elapsed_ms:.1f}ms) | model={meta.get('key', data.model_id)} | "
            f"step={data.step} side={'BLUE' if data.next_side == 1 else 'RED'} "
            f"phase={'PICK' if data.next_phase == 1 else 'BAN'} | "
            f"top1={top1} blue_wr={result['blue_winrate']:.1%}"
        )
        return result
