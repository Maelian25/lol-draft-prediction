"""FastAPI REST API for League of Legends draft prediction."""

from __future__ import annotations

from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
import torch

from app.backend.config import get_cors_origins, get_inference_device
from app.backend.schemas import DraftInput
from app.backend.service import DraftEngine
from app.backend.telemetry import get_models_overview
from src.utils.champion_meta_stats import get_champions_meta_stats
from src.utils.champions_helper import DDRAGONVERSION, get_champions_list
from src.utils.logger_config import get_logger

logger = get_logger("DraftAPI", "draft_api.log", consolidated_file=None)


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine = DraftEngine(device=get_inference_device())
    engine.load()
    app.state.engine = engine
    logger.info("Loaded %d model(s) on %s", len(engine.models), engine.device)

    try:
        champs = get_champions_list()
        logger.info("Cached %d champions from Data Dragon %s", len(champs), DDRAGONVERSION)
    except Exception as exc:
        logger.warning("Could not pre-warm champion cache: %s", exc)

    yield

    logger.info("Shutting down Draft API.")
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _get_engine(request: Request) -> DraftEngine:
    return request.app.state.engine


fastapi_app = FastAPI(title="Draft predictor API", version="2.0.0", lifespan=lifespan)
fastapi_app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@fastapi_app.get("/health")
def health_check(request: Request):
    engine = _get_engine(request)
    return {"status": "ok", "device": engine.device, "models": engine.list_models()}


@fastapi_app.get("/models")
def model_list(request: Request):
    return _get_engine(request).list_models()


@fastapi_app.get("/models/overview")
def models_overview(request: Request):
    engine = _get_engine(request)
    return get_models_overview(engine.models, engine.metadata, engine.device)


@fastapi_app.get("/champions")
def champions_list(locale: str = "en_US"):
    try:
        champions = get_champions_list(locale=locale)
        return {"version": DDRAGONVERSION, "locale": locale, "count": len(champions), "champions": champions}
    except Exception as exc:
        logger.error("Failed to load champions list: %s", exc, exc_info=True)
        raise HTTPException(status_code=503, detail="Unable to load champions data")


@fastapi_app.get("/champions/meta")
def champions_meta(region: str = "ALL"):
    try:
        return get_champions_meta_stats(region=region)
    except Exception as exc:
        logger.error("Failed to compute champions meta stats: %s", exc, exc_info=True)
        raise HTTPException(status_code=503, detail="Unable to compute meta stats")


@fastapi_app.post("/predict")
async def predict_draft(data: DraftInput, request: Request):
    engine = _get_engine(request)
    t0 = perf_counter()
    try:
        result = engine.predict(data)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Model {data.model_id} not found")
    except Exception as exc:
        logger.error("Model prediction failed: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Model prediction failed: {exc}")

    elapsed_ms = (perf_counter() - t0) * 1000.0
    meta = engine.metadata.get(data.model_id, {})
    top1 = result["top_champions"][0] if result["top_champions"] else None
    logger.info(
        "POST /predict (%.1fms) | model=%s | step=%d side=%s phase=%s | top1=%s blue_wr=%.1f%%",
        elapsed_ms,
        meta.get("key", data.model_id),
        data.step,
        "BLUE" if data.next_side == 1 else "RED",
        "PICK" if data.next_phase == 1 else "BAN",
        top1,
        result["blue_winrate"] * 100.0,
    )
    return result
