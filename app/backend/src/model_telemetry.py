"""Backend telemetry aggregator for models, TensorBoard runs, and dataset stats."""

from datetime import datetime, timezone
from functools import lru_cache
import os
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import torch

from app.backend.src.predictor import TRAINING_CHECKPOINT_DIRS, get_best_checkpoint
from src.utils.champions_helper import get_num_champions
from src.utils.logger_config import get_logger

logger = get_logger("ModelTelemetry", "draft_api.log", consolidated_file=None)

BACKEND_MODELS_DIR = Path("./app/backend/models")
RUNS_DIR = Path("./runs")
PROCESSED_DIR = Path("./data/processed")
GAME_STATES_PATH = Path("./data/representation/game_states.parquet")
SYNERGY_MATRIX_PATH = Path("./data/matrices/synergy_matrix.parquet")
COUNTER_MATRIX_PATH = Path("./data/matrices/counter_matrix.parquet")
CHAMPION_EMBEDDINGS_PATH = Path("./data/representation/champion_embeddings.parquet")

MIN_RUN_EPOCHS = 5
MAX_RUNS_RETURNED = 12

_SCALAR_TAG_MAP: dict[str, str] = {
    "Train/loss": "train_loss",
    "Val/loss": "val_loss",
    "Train/acc_champ_top1": "train_top1",
    "Train/acc_champ_top5": "train_top5",
    "Train/acc_champ_top10": "train_top10",
    "Val/acc_champ_top1": "val_top1",
    "Val/acc_champ_top5": "val_top5",
    "Val/acc_champ_top10": "val_top10",
    "Val/acc_role": "val_role_acc",
    "Val/wr_mae": "val_wr_mae",
    "Val/wr_mae_late": "val_wr_mae_late",
    "Val/wr_acc_late": "val_wr_acc_late",
    "Val/acc_pick_top10": "val_pick_top10",
    "Val/acc_ban_top10": "val_ban_top10",
}

_CURVE_FIELDS = (
    "train_loss",
    "val_loss",
    "train_top1",
    "train_top5",
    "train_top10",
    "val_top1",
    "val_top5",
    "val_top10",
    "val_role_acc",
    "val_wr_mae",
    "val_wr_mae_late",
    "val_wr_acc_late",
    "val_pick_top10",
    "val_ban_top10",
)


def _round_opt(value: Any, decimals: int = 4) -> Optional[float]:
    if value is None:
        return None
    try:
        return round(float(value), decimals)
    except (TypeError, ValueError):
        return None


def _resolve_local_checkpoint(model_key: str) -> Optional[str]:
    """Locate a local checkpoint file without triggering any network download."""
    local_path = BACKEND_MODELS_DIR / f"{model_key}_model.pth"
    if local_path.is_file():
        return str(local_path)

    if model_key in TRAINING_CHECKPOINT_DIRS:
        ckpt_dir, prefix = TRAINING_CHECKPOINT_DIRS[model_key]
        best_local = get_best_checkpoint(ckpt_dir, prefix)
        if best_local and os.path.isfile(best_local):
            return best_local

    return None


@lru_cache(maxsize=8)
def _read_checkpoint_info(ckpt_path: str) -> dict[str, Any]:
    """Safely extract checkpoint metadata without keeping state dicts in memory."""
    info: dict[str, Any] = {
        "checkpoint_file": os.path.basename(ckpt_path),
        "checkpoint_size_mb": None,
        "best_epoch": None,
        "best_val_metric": None,
        "mtl_loss_log_vars": None,
        "architecture": None,
        "hyperparameters": None,
        "best_metrics": None,
        "run_name": None,
    }
    try:
        info["checkpoint_size_mb"] = round(os.path.getsize(ckpt_path) / 1_000_000, 2)
    except OSError:
        pass

    try:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(ck, dict):
            if "epoch" in ck and ck["epoch"] is not None:
                info["best_epoch"] = int(ck["epoch"]) + 1
            if "best_val_metric" in ck and ck["best_val_metric"] is not None:
                info["best_val_metric"] = _round_opt(ck["best_val_metric"], 4)
            if isinstance(ck.get("architecture"), dict):
                info["architecture"] = ck["architecture"]
            if isinstance(ck.get("hyperparameters"), dict):
                info["hyperparameters"] = ck["hyperparameters"]
            if isinstance(ck.get("best_metrics"), dict):
                info["best_metrics"] = ck["best_metrics"]
            if isinstance(ck.get("run_name"), str):
                info["run_name"] = ck["run_name"]
            log_vars = ck.get("mtl_loss_log_vars")
            if log_vars is not None:
                if hasattr(log_vars, "tolist"):
                    log_vars = log_vars.tolist()
                info["mtl_loss_log_vars"] = [
                    round(float(v), 4) for v in log_vars
                ]
    except Exception as exc:
        logger.warning("Failed to inspect checkpoint %s: %s", ckpt_path, exc)

    return info


def _infer_run_family(run_name: str) -> str:
    lower = run_name.lower()
    if "graphnet" in lower or "graph" in lower:
        return "graphnet"
    if "transformer" in lower:
        return "transformer"
    if "mlp" in lower:
        return "mlp"
    return "other"


@lru_cache(maxsize=1)
def _parse_tensorboard_runs() -> list[dict[str, Any]]:
    """Parse TensorBoard event directories under runs/ (cached once)."""
    if not RUNS_DIR.is_dir():
        return []

    try:
        from tensorboard.backend.event_processing.event_accumulator import (
            EventAccumulator,
        )
    except Exception as exc:
        logger.warning("TensorBoard EventAccumulator unavailable: %s", exc)
        return []

    parsed: list[dict[str, Any]] = []
    for run_dir in sorted(RUNS_DIR.iterdir()):
        if not run_dir.is_dir():
            continue
        try:
            ea = EventAccumulator(str(run_dir))
            ea.Reload()
            available_tags = set(ea.Tags().get("scalars", []))
            if not available_tags:
                continue

            by_step: dict[int, dict[str, float]] = {}
            for tb_tag, field_name in _SCALAR_TAG_MAP.items():
                if tb_tag not in available_tags:
                    continue
                for event in ea.Scalars(tb_tag):
                    step_map = by_step.setdefault(int(event.step), {})
                    step_map[field_name] = round(float(event.value), 4)

            if len(by_step) < MIN_RUN_EPOCHS:
                continue

            steps = sorted(by_step.keys())
            curve: list[dict[str, Any]] = []
            for step in steps:
                metrics = by_step[step]
                point: dict[str, Any] = {"epoch": step + 1}
                for field in _CURVE_FIELDS:
                    point[field] = metrics.get(field)
                curve.append(point)

            val_top10_pts = [p for p in curve if p["val_top10"] is not None]
            best_pt = (
                max(val_top10_pts, key=lambda p: p["val_top10"])
                if val_top10_pts
                else None
            )

            val_losses = [p["val_loss"] for p in curve if p["val_loss"] is not None]
            val_roles = [p["val_role_acc"] for p in curve if p["val_role_acc"] is not None]
            val_wr_accs = [p["val_wr_acc_late"] for p in curve if p["val_wr_acc_late"] is not None]
            val_wr_maes = [p["val_wr_mae_late"] for p in curve if p["val_wr_mae_late"] is not None]

            try:
                mtime = run_dir.stat().st_mtime
            except OSError:
                mtime = 0.0

            parsed.append(
                {
                    "run_name": run_dir.name,
                    "family": _infer_run_family(run_dir.name),
                    "epochs": len(curve),
                    "best_epoch": best_pt["epoch"] if best_pt else None,
                    "best_val_top10": best_pt["val_top10"] if best_pt else None,
                    "best_val_top5": best_pt["val_top5"] if best_pt else None,
                    "best_val_top1": best_pt["val_top1"] if best_pt else None,
                    "best_val_loss": min(val_losses) if val_losses else None,
                    "best_val_role_acc": max(val_roles) if val_roles else None,
                    "best_val_wr_acc_late": max(val_wr_accs) if val_wr_accs else None,
                    "best_val_wr_mae_late": min(val_wr_maes) if val_wr_maes else None,
                    "curve": curve,
                    "_mtime": mtime,
                }
            )
        except Exception as exc:
            logger.warning("Skipping TensorBoard run %s: %s", run_dir, exc)

    parsed.sort(
        key=lambda r: (
            r["best_val_top10"] if r["best_val_top10"] is not None else -1.0,
            r["_mtime"],
        ),
        reverse=True,
    )
    return parsed[:MAX_RUNS_RETURNED]


@lru_cache(maxsize=1)
def _load_dataset_overview() -> dict[str, Any]:
    """Read dataset statistics from parquet files (cached once)."""
    matches_file: Optional[str] = None
    total_matches = 0
    regions: dict[str, int] = {}
    patches: dict[str, int] = {}
    blue_winrate: Optional[float] = None
    red_winrate: Optional[float] = None
    avg_duration_min: Optional[float] = None
    missing_bans_count = 0
    matches_ok = False

    try:
        if PROCESSED_DIR.is_dir():
            candidates = sorted(
                PROCESSED_DIR.glob("matches_*.parquet"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if candidates:
                matches_path = candidates[0]
                matches_file = matches_path.name
                df = pd.read_parquet(matches_path)
                total_matches = int(len(df))
                cols = set(df.columns)

                if "region" in cols:
                    regions = {
                        str(k): int(v)
                        for k, v in df["region"].value_counts().to_dict().items()
                    }
                patch_col = (
                    "game_version"
                    if "game_version" in cols
                    else ("patch" if "patch" in cols else None)
                )
                if patch_col:
                    patches = {
                        str(k): int(v)
                        for k, v in df[patch_col].value_counts().to_dict().items()
                    }
                if "blue_side_win" in cols and total_matches > 0:
                    blue_winrate = round(
                        float(df["blue_side_win"].astype(bool).mean()), 4
                    )
                    red_winrate = round(1.0 - blue_winrate, 4)
                if "game_duration" in cols and total_matches > 0:
                    avg_duration_min = round(float(df["game_duration"].mean()), 1)
                if "missing_ban" in cols:
                    missing_bans_count = int(df["missing_ban"].astype(bool).sum())
                matches_ok = True
    except Exception as exc:
        logger.warning("Failed to read matches parquet for overview: %s", exc)

    game_states_total = 0
    train_states = 0
    val_states = 0
    states_ok = False
    try:
        if GAME_STATES_PATH.is_file():
            gs_df = pd.read_parquet(GAME_STATES_PATH, columns=["is_val"])
            game_states_total = int(len(gs_df))
            val_states = int(gs_df["is_val"].astype(bool).sum())
            train_states = int(game_states_total - val_states)
            states_ok = True
    except Exception as exc:
        logger.warning("Failed to read game_states parquet for overview: %s", exc)

    try:
        num_champions = int(get_num_champions())
    except Exception:
        num_champions = 0

    return {
        "available": matches_ok or states_ok,
        "matches_file": matches_file,
        "total_matches": total_matches,
        "regions": regions,
        "patches": patches,
        "blue_winrate": blue_winrate,
        "red_winrate": red_winrate,
        "avg_duration_min": avg_duration_min,
        "missing_bans_count": missing_bans_count,
        "game_states_total": game_states_total,
        "train_states": train_states,
        "val_states": val_states,
        "num_champions": num_champions,
        "synergy_matrix_ready": SYNERGY_MATRIX_PATH.is_file(),
        "counter_matrix_ready": COUNTER_MATRIX_PATH.is_file(),
        "champion_embeddings_ready": CHAMPION_EMBEDDINGS_PATH.is_file(),
    }


def _extract_architecture(
    model_key: str, model: Optional[torch.nn.Module], num_champions: int
) -> dict[str, Any]:
    if model_key == "mlp":
        return {
            "embed_size": int(getattr(model, "embed_size", 128)),
            "hidden_dim": int(
                model.blocks[0].linear1.in_features
                if model is not None and hasattr(model, "blocks") and len(model.blocks) > 0
                else 512
            ),
            "num_res_blocks": int(
                len(model.blocks) if model is not None and hasattr(model, "blocks") else 4
            ),
            "dropout": float(getattr(model, "dropout", 0.4)),
            "num_champions": int(getattr(model, "num_champions", num_champions)),
            "pooling": "sum+mean + diff/prod",
        }

    if model_key == "transformer":
        layers = (
            model.transformer.layers
            if model is not None
            and hasattr(model, "transformer")
            and hasattr(model.transformer, "layers")
            else []
        )
        first_layer = layers[0] if len(layers) > 0 else None
        return {
            "d_model": int(getattr(model, "d_model", 256)),
            "nhead": int(
                first_layer.self_attn.num_heads if first_layer is not None else 8
            ),
            "num_layers": int(len(layers) if layers else 4),
            "dim_feedforward": int(
                first_layer.linear1.out_features if first_layer is not None else 768
            ),
            "dropout": float(
                model.head_dropout.p
                if model is not None and hasattr(model, "head_dropout")
                else 0.25
            ),
            "num_champions": int(getattr(model, "pad_idx", num_champions)),
            "conditioning": "CLS + step/side/phase/roles",
        }

    if model_key == "graphnet":
        return {
            "d_model": int(getattr(model, "d_model", 192)),
            "n_heads": int(getattr(model, "n_heads", 6)),
            "num_layers": int(getattr(model, "num_layers", 3)),
            "dropout": float(getattr(model, "dropout_rate", 0.25)),
            "static_dim": int(getattr(model, "static_dim", 49)),
            "edge_types": 7,
            "winrate_head": "end-to-end antisymmetric",
            "pick_head": "role-gated prototype + pairwise syn/cnt",
        }

    return {"num_champions": num_champions}


def _extract_hyperparameters(model_key: str) -> dict[str, Any]:
    if model_key == "mlp":
        return {
            "batch_size": 512,
            "optimizer": "AdamW",
            "lr": "3e-4",
            "warmup_steps": 1000,
            "weight_decay": "2.5e-2",
            "scheduler": "CosineAnnealingLR",
            "label_smoothing": 0.05,
        }
    if model_key == "transformer":
        return {
            "batch_size": 512,
            "optimizer": "AdamW",
            "lr": "3e-4",
            "warmup_steps": 1000,
            "weight_decay": "1.5e-2",
            "scheduler": "CosineAnnealingLR",
            "label_smoothing": 0.05,
        }
    if model_key == "graphnet":
        return {
            "batch_size": 1024,
            "optimizer": "AdamW",
            "lr": "1e-3",
            "weight_decay": "2e-2",
            "scheduler": "Warmup + Cosine",
            "label_smoothing": 0.05,
            "noisy_ban_weight": 0.15,
            "augmentation": "slot-shuffle + side-swap",
        }
    return {}


def _match_active_run(
    model_key: str,
    best_val_metric: Optional[float],
    runs: list[dict[str, Any]],
) -> Optional[dict[str, Any]]:
    family_runs = [r for r in runs if r["family"] == model_key]
    if not family_runs:
        return None

    if best_val_metric is not None:
        close = [
            r
            for r in family_runs
            if r["best_val_top10"] is not None
            and abs(r["best_val_top10"] - best_val_metric) <= 1e-3
        ]
        if close:
            close.sort(
                key=lambda r: (
                    abs(r["best_val_top10"] - best_val_metric),
                    -r["_mtime"],
                )
            )
            return close[0]

    return max(family_runs, key=lambda r: r["_mtime"])


def _extract_best_metrics(
    matched_run: Optional[dict[str, Any]], ckpt_best_epoch: Optional[int]
) -> dict[str, Optional[float]]:
    empty: dict[str, Optional[float]] = {
        "val_loss": None,
        "val_top1": None,
        "val_top5": None,
        "val_top10": None,
        "val_role_acc": None,
        "val_wr_mae": None,
        "val_wr_mae_late": None,
        "val_wr_acc_late": None,
    }
    if matched_run is None or not matched_run.get("curve"):
        return empty

    target_epoch = ckpt_best_epoch or matched_run.get("best_epoch")
    point = None
    if target_epoch is not None:
        point = next(
            (p for p in matched_run["curve"] if p["epoch"] == target_epoch),
            None,
        )
    if point is None and matched_run.get("best_epoch") is not None:
        point = next(
            (p for p in matched_run["curve"] if p["epoch"] == matched_run["best_epoch"]),
            None,
        )
    if point is None:
        return empty

    return {k: point.get(k) for k in empty}


def get_models_overview(
    model_instances: dict[int, torch.nn.Module],
    model_metadata: dict[int, dict[str, Any]],
    device: str,
) -> dict[str, Any]:
    """Build full telemetry overview for loaded models, TensorBoard runs, and dataset."""
    dataset = _load_dataset_overview()
    num_champions = dataset["num_champions"] or 0
    raw_runs = _parse_tensorboard_runs()

    models_out: list[dict[str, Any]] = []
    for model_id in sorted(model_metadata.keys()):
        meta = model_metadata[model_id]
        model_key = str(meta.get("key", ""))
        model = model_instances.get(model_id)

        trainable_params = (
            sum(p.numel() for p in model.parameters() if p.requires_grad)
            if model is not None
            else 0
        )
        total_tensors_elements = (
            sum(t.numel() for t in model.state_dict().values())
            if model is not None
            else 0
        )

        ckpt_info: dict[str, Any] = {
            "checkpoint_file": None,
            "checkpoint_size_mb": None,
            "best_epoch": None,
            "best_val_metric": None,
            "mtl_loss_log_vars": None,
        }
        if meta.get("weights_loaded"):
            ckpt_path = _resolve_local_checkpoint(model_key)
            if ckpt_path:
                ckpt_info = _read_checkpoint_info(ckpt_path)

        matched_run = _match_active_run(
            model_key, ckpt_info["best_val_metric"], raw_runs
        )
        run_metrics = _extract_best_metrics(matched_run, ckpt_info["best_epoch"])
        if isinstance(ckpt_info.get("best_metrics"), dict):
            bm = ckpt_info["best_metrics"]
            for k in run_metrics:
                if run_metrics[k] is None and k in bm:
                    run_metrics[k] = bm[k]
            # Map DraftV3Net checkpoint keys into the shared telemetry schema
            v3_alias = {
                "val_top1": "role_pick_top1",
                "val_top5": "role_pick_top5",
                "val_top10": "role_pick_top10",
                "val_loss": "role_pick_ce",
                "val_role_acc": "role_acc",
                "val_wr_acc_late": "wr_late_acc",
            }
            for dst, src in v3_alias.items():
                if run_metrics[dst] is None and src in bm:
                    run_metrics[dst] = _round_opt(bm[src], 4)
        if model_key == "v3":
            wr_path = Path("./data/v3/wr_ensemble_metrics.json")
            if wr_path.is_file():
                try:
                    import json

                    with open(wr_path, "r", encoding="utf-8") as f:
                        wr_m = json.load(f)
                    late_acc = wr_m.get("late_8", {}).get("blend", {}).get("acc")
                    if late_acc is not None:
                        run_metrics["val_wr_acc_late"] = _round_opt(late_acc, 4)
                except Exception:
                    pass

        models_out.append(
            {
                "id": model_id,
                "key": model_key,
                "name": meta.get("name", ""),
                "label": meta.get("label", ""),
                "weights_loaded": bool(meta.get("weights_loaded", False)),
                "weights_source": meta.get("weights_source", "untrained_fallback"),
                "checkpoint_file": ckpt_info["checkpoint_file"],
                "checkpoint_size_mb": ckpt_info["checkpoint_size_mb"],
                "best_epoch": ckpt_info["best_epoch"],
                "best_val_metric": ckpt_info["best_val_metric"],
                "trainable_params": int(trainable_params),
                "total_tensors_elements": int(total_tensors_elements),
                "mtl_loss_log_vars": ckpt_info["mtl_loss_log_vars"],
                "architecture": ckpt_info.get("architecture")
                or _extract_architecture(model_key, model, num_champions),
                "hyperparameters": ckpt_info.get("hyperparameters")
                or _extract_hyperparameters(model_key),
                "best_metrics": run_metrics,
                "active_run": (
                    matched_run["run_name"]
                    if matched_run
                    else ckpt_info.get("run_name")
                ),
            }
        )

    runs_out = [
        {k: v for k, v in run.items() if k != "_mtime"} for run in raw_runs
    ]

    return {
        "device": device,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "models": models_out,
        "runs": runs_out,
        "dataset": dataset,
    }
