"""Modular telemetry collector for /models/overview driven by `src.training.registry`."""

from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
import json
import os
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import torch

from app.backend.service import (
    COUNTER_MATRIX_PATH,
    MODELS_DIR,
    SYNERGY_MATRIX_PATH,
    find_best_checkpoint,
)
from src.training.registry import get_model_spec
from src.utils.champions_helper import get_num_champions
from src.utils.logger_config import get_logger

logger = get_logger("ModelTelemetry", "draft_api.log", consolidated_file=None)

RUNS_DIR = Path("./runs")
PROCESSED_DIR = Path("./data/processed")
GAME_STATES_PATH = Path("./data/representation/game_states.parquet")
CHAMPION_EMBEDDINGS_PATH = Path("./data/representation/champion_embeddings.parquet")
V3_WR_METRICS_PATH = Path("./data/v3/wr_ensemble_metrics.json")

MIN_RUN_EPOCHS = 5
MAX_RUNS_RETURNED = 12

SCALAR_TAG_MAP: dict[str, str] = {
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
CURVE_FIELDS = tuple(SCALAR_TAG_MAP.values())
V3_METRIC_ALIASES = {
    "val_top1": "role_pick_top1",
    "val_top5": "role_pick_top5",
    "val_top10": "role_pick_top10",
    "val_loss": "role_pick_ce",
    "val_role_acc": "role_acc",
    "val_wr_acc_late": "wr_late_acc",
}


def _round_opt(val: Any, digits: int = 4) -> Optional[float]:
    try:
        return round(float(val), digits) if val is not None else None
    except (TypeError, ValueError):
        return None


def _infer_run_family(run_name: str) -> str:
    lower = run_name.lower()
    if "oracle" in lower:
        return "oracle"
    for token, family in (
        ("graphnet", "graphnet"),
        ("graph", "graphnet"),
        ("transformer", "transformer"),
        ("mlp", "mlp"),
        ("draft_v3", "v3"),
        ("unified_v3", "v3"),
    ):
        if token in lower:
            return family
    return "other"


@lru_cache(maxsize=8)
def _read_checkpoint_info(ckpt_path: str) -> dict[str, Any]:
    info: dict[str, Any] = {
        "checkpoint_file": os.path.basename(ckpt_path),
        "checkpoint_size_mb": round(os.path.getsize(ckpt_path) / 1_000_000, 2) if os.path.isfile(ckpt_path) else None,
        "best_epoch": None,
        "best_val_metric": None,
        "mtl_loss_log_vars": None,
        "architecture": None,
        "hyperparameters": None,
        "best_metrics": None,
        "run_name": None,
    }
    try:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if not isinstance(ck, dict):
            return info
        if ck.get("epoch") is not None:
            info["best_epoch"] = int(ck["epoch"]) + 1
        info["best_val_metric"] = _round_opt(ck.get("best_val_metric"), 4)
        for field in ("architecture", "hyperparameters", "best_metrics"):
            if isinstance(ck.get(field), dict):
                info[field] = ck[field]
        if isinstance(ck.get("run_name"), str):
            info["run_name"] = ck["run_name"]
        lv = ck.get("mtl_loss_log_vars")
        if lv is not None:
            vals = lv.tolist() if hasattr(lv, "tolist") else lv
            info["mtl_loss_log_vars"] = [round(float(v), 4) for v in vals]
    except Exception as exc:
        logger.warning("Failed inspecting checkpoint %s: %s", ckpt_path, exc)
    return info


class TelemetryCollector:
    """Extensible overview builder; subclass & override hooks to add new metric sources."""

    def collect_dataset(self) -> dict[str, Any]:
        return _cached_dataset_overview()

    def collect_runs(self) -> list[dict[str, Any]]:
        return _cached_tensorboard_runs()

    def resolve_checkpoint(self, model_key: str) -> Optional[str]:
        direct = MODELS_DIR / f"{model_key}_model.pth"
        if direct.is_file():
            return str(direct)
        try:
            spec = get_model_spec(model_key)
        except ValueError:
            return None
        if spec.ckpt_dir and spec.ckpt_prefix:
            best = find_best_checkpoint(spec.ckpt_dir, spec.ckpt_prefix)
            if best and os.path.isfile(best):
                return best
        return None

    def extract_metrics(
        self, model_key: str, matched_run: Optional[dict[str, Any]], ckpt_info: dict[str, Any]
    ) -> dict[str, Optional[float]]:
        out: dict[str, Optional[float]] = {
            "val_loss": None, "val_top1": None, "val_top5": None, "val_top10": None,
            "val_role_acc": None, "val_wr_mae": None, "val_wr_mae_late": None, "val_wr_acc_late": None,
        }
        if matched_run and matched_run.get("curve"):
            ep = ckpt_info["best_epoch"] or matched_run.get("best_epoch")
            pt = next((p for p in matched_run["curve"] if p["epoch"] == ep), None)
            if pt is None:
                pt = next((p for p in matched_run["curve"] if p["epoch"] == matched_run.get("best_epoch")), None)
            if pt:
                for k in out:
                    out[k] = pt.get(k)

        bm = ckpt_info.get("best_metrics")
        if isinstance(bm, dict):
            for k in out:
                if out[k] is None and k in bm:
                    out[k] = _round_opt(bm[k], 4)
            for dst, src in V3_METRIC_ALIASES.items():
                if out[dst] is None and src in bm:
                    out[dst] = _round_opt(bm[src], 4)

        if model_key == "v3" and V3_WR_METRICS_PATH.is_file():
            try:
                with open(V3_WR_METRICS_PATH, "r", encoding="utf-8") as f:
                    late_acc = _round_opt(json.load(f).get("late_8", {}).get("blend", {}).get("acc"), 4)
                if late_acc is not None:
                    out["val_wr_acc_late"] = late_acc
            except Exception:
                pass
        return out

    def build_overview(
        self,
        models: dict[int, torch.nn.Module],
        metadata: dict[int, dict[str, Any]],
        device: str,
    ) -> dict[str, Any]:
        dataset = self.collect_dataset()
        runs = self.collect_runs()
        models_out = []

        for model_id in sorted(metadata):
            meta = metadata[model_id]
            key = str(meta.get("key", ""))
            model = models.get(model_id)
            ckpt_path = self.resolve_checkpoint(key) if meta.get("weights_loaded") else None
            ckpt_info = _read_checkpoint_info(ckpt_path) if ckpt_path else {
                "checkpoint_file": None, "checkpoint_size_mb": None, "best_epoch": None,
                "best_val_metric": None, "mtl_loss_log_vars": None, "architecture": None,
                "hyperparameters": None, "best_metrics": None, "run_name": None,
            }
            fam = [r for r in runs if r["family"] == key]
            matched = None
            if fam:
                bv = ckpt_info["best_val_metric"]
                close = [r for r in fam if bv is not None and r["best_val_top10"] is not None and abs(r["best_val_top10"] - bv) <= 1e-3]
                matched = min(close, key=lambda r: (abs(r["best_val_top10"] - bv), -r["_mtime"])) if close else max(fam, key=lambda r: r["_mtime"])

            models_out.append({
                "id": model_id,
                "key": key,
                "name": meta.get("name", ""),
                "label": meta.get("label", ""),
                "weights_loaded": bool(meta.get("weights_loaded", False)),
                "weights_source": meta.get("weights_source", "untrained_fallback"),
                "checkpoint_file": ckpt_info["checkpoint_file"],
                "checkpoint_size_mb": ckpt_info["checkpoint_size_mb"],
                "best_epoch": ckpt_info["best_epoch"],
                "best_val_metric": ckpt_info["best_val_metric"],
                "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad) if model else 0,
                "total_tensors_elements": sum(t.numel() for t in model.state_dict().values()) if model else 0,
                "mtl_loss_log_vars": ckpt_info["mtl_loss_log_vars"],
                "architecture": ckpt_info.get("architecture") or {"num_champions": dataset["num_champions"]},
                "hyperparameters": ckpt_info.get("hyperparameters") or {},
                "best_metrics": self.extract_metrics(key, matched, ckpt_info),
                "active_run": matched["run_name"] if matched else ckpt_info.get("run_name"),
            })

        return {
            "device": device,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "models": models_out,
            "runs": [{k: v for k, v in r.items() if k != "_mtime"} for r in runs],
            "dataset": dataset,
        }


@lru_cache(maxsize=1)
def _cached_tensorboard_runs() -> list[dict[str, Any]]:
    if not RUNS_DIR.is_dir():
        return []
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except Exception:
        return []

    parsed: list[dict[str, Any]] = []
    for run_dir in sorted(RUNS_DIR.iterdir()):
        if not run_dir.is_dir():
            continue
        try:
            ea = EventAccumulator(str(run_dir))
            ea.Reload()
            tags = set(ea.Tags().get("scalars", []))
            if not tags:
                continue
            by_step: dict[int, dict[str, float]] = {}
            for tb_tag, field in SCALAR_TAG_MAP.items():
                if tb_tag in tags:
                    for ev in ea.Scalars(tb_tag):
                        by_step.setdefault(int(ev.step), {})[field] = round(float(ev.value), 4)
            if len(by_step) < MIN_RUN_EPOCHS:
                continue
            curve = [{"epoch": s + 1, **{f: by_step[s].get(f) for f in CURVE_FIELDS}} for s in sorted(by_step)]
            t10 = [p for p in curve if p["val_top10"] is not None]
            best = max(t10, key=lambda p: p["val_top10"]) if t10 else None
            parsed.append({
                "run_name": run_dir.name,
                "family": _infer_run_family(run_dir.name),
                "epochs": len(curve),
                "best_epoch": best["epoch"] if best else None,
                "best_val_top10": best["val_top10"] if best else None,
                "best_val_top5": best["val_top5"] if best else None,
                "best_val_top1": best["val_top1"] if best else None,
                "best_val_loss": min((p["val_loss"] for p in curve if p["val_loss"] is not None), default=None),
                "best_val_role_acc": max((p["val_role_acc"] for p in curve if p["val_role_acc"] is not None), default=None),
                "best_val_wr_acc_late": max((p["val_wr_acc_late"] for p in curve if p["val_wr_acc_late"] is not None), default=None),
                "best_val_wr_mae_late": min((p["val_wr_mae_late"] for p in curve if p["val_wr_mae_late"] is not None), default=None),
                "curve": curve,
                "_mtime": run_dir.stat().st_mtime,
            })
        except Exception as exc:
            logger.warning("Skipping TensorBoard run %s: %s", run_dir, exc)

    parsed.sort(key=lambda r: (r["best_val_top10"] or -1.0, r["_mtime"]), reverse=True)
    return parsed[:MAX_RUNS_RETURNED]


@lru_cache(maxsize=1)
def _cached_dataset_overview() -> dict[str, Any]:
    out: dict[str, Any] = {
        "available": False, "matches_file": None, "total_matches": 0,
        "regions": {}, "patches": {}, "blue_winrate": None, "red_winrate": None,
        "avg_duration_min": None, "missing_bans_count": 0, "game_states_total": 0,
        "train_states": 0, "val_states": 0, "num_champions": 0,
        "synergy_matrix_ready": SYNERGY_MATRIX_PATH.is_file(),
        "counter_matrix_ready": COUNTER_MATRIX_PATH.is_file(),
        "champion_embeddings_ready": CHAMPION_EMBEDDINGS_PATH.is_file(),
    }
    try:
        out["num_champions"] = int(get_num_champions())
    except Exception:
        pass
    if PROCESSED_DIR.is_dir():
        candidates = sorted(PROCESSED_DIR.glob("matches_*.parquet"), key=lambda p: p.stat().st_mtime, reverse=True)
        if candidates:
            try:
                df = pd.read_parquet(candidates[0])
                n = len(df)
                out.update({"available": True, "matches_file": candidates[0].name, "total_matches": n})
                if "region" in df.columns:
                    out["regions"] = {str(k): int(v) for k, v in df["region"].value_counts().items()}
                pcol = "game_version" if "game_version" in df.columns else ("patch" if "patch" in df.columns else None)
                if pcol:
                    out["patches"] = {str(k): int(v) for k, v in df[pcol].value_counts().items()}
                if "blue_side_win" in df.columns and n > 0:
                    bw = round(float(df["blue_side_win"].astype(bool).mean()), 4)
                    out["blue_winrate"], out["red_winrate"] = bw, round(1.0 - bw, 4)
                if "game_duration" in df.columns and n > 0:
                    out["avg_duration_min"] = round(float(df["game_duration"].mean()), 1)
                if "missing_ban" in df.columns:
                    out["missing_bans_count"] = int(df["missing_ban"].astype(bool).sum())
            except Exception as exc:
                logger.warning("Failed reading matches parquet: %s", exc)
    if GAME_STATES_PATH.is_file():
        try:
            gs = pd.read_parquet(GAME_STATES_PATH, columns=["is_val"])
            out["available"] = True
            out["game_states_total"] = int(len(gs))
            out["val_states"] = int(gs["is_val"].astype(bool).sum())
            out["train_states"] = out["game_states_total"] - out["val_states"]
        except Exception as exc:
            logger.warning("Failed reading game_states parquet: %s", exc)
    return out


_default_collector = TelemetryCollector()


def get_models_overview(
    models: dict[int, torch.nn.Module],
    metadata: dict[int, dict[str, Any]],
    device: str,
) -> dict[str, Any]:
    return _default_collector.build_overview(models, metadata, device)
