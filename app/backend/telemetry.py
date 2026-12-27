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
from src.training.registry import get_model_spec, list_api_specs
from src.utils.champions_helper import get_num_champions
from src.utils.logger_config import get_logger

logger = get_logger("ModelTelemetry", "draft_api.log", consolidated_file=None)

RUNS_DIR = Path("./runs")
PROCESSED_DIR = Path("./data/processed")
GAME_STATES_PATH = Path("./data/representation/game_states.parquet")
CHAMPION_EMBEDDINGS_PATH = Path("./data/representation/champion_embeddings.parquet")
V3_WR_METRICS_PATH = Path("./data/v3/wr_ensemble_metrics.json")
V3_HISTORY_PATH = Path("./data/V3_checkpoints/draft_v3_clean_history.json")
TELEMETRY_SNAPSHOT_PATH = Path("./app/backend/telemetry_snapshot.json")

MIN_RUN_EPOCHS = 5
MAX_RUNS_PER_FAMILY = 2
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


def _infer_architecture(
    model_key: str,
    model: Optional[torch.nn.Module],
    ckpt_arch: Optional[dict[str, Any]],
    num_champions: int,
) -> dict[str, Any]:
    """Return complete architecture dict, combining live model introspection with checkpoint metadata."""
    out: dict[str, Any] = {"num_champions": num_champions}
    if model is not None:
        if model_key == "mlp":
            if hasattr(model, "mode"):
                out["mode"] = str(model.mode)
            if hasattr(model, "embed_size"):
                out["embed_size"] = int(model.embed_size)
            blocks = getattr(model, "blocks", None)
            if blocks is not None and len(blocks) > 0:
                out["num_res_blocks"] = int(len(blocks))
                lin1 = getattr(blocks[0], "linear1", None)
                if lin1 is not None and hasattr(lin1, "in_features"):
                    out["hidden_dim"] = int(lin1.in_features)
            if hasattr(model, "step_embed_size"):
                out["step_embed_size"] = int(model.step_embed_size)
            if hasattr(model, "dropout"):
                out["dropout"] = float(model.dropout)
            out["pick_head"] = "dual pick/ban MLP"
            out["winrate_head"] = "stats + side emb MLP"
        elif model_key == "transformer":
            if hasattr(model, "d_model"):
                out["d_model"] = int(model.d_model)
            tr = getattr(model, "transformer", None)
            layers = getattr(tr, "layers", None) if tr is not None else None
            if layers is not None and len(layers) > 0:
                out["num_layers"] = int(len(layers))
                attn = getattr(layers[0], "self_attn", None)
                if attn is not None and hasattr(attn, "num_heads"):
                    out["n_heads"] = int(attn.num_heads)
                lin1 = getattr(layers[0], "linear1", None)
                if lin1 is not None and hasattr(lin1, "out_features"):
                    out["ffn_dim"] = int(lin1.out_features)
            hd = getattr(model, "head_dropout", None)
            if hd is not None and hasattr(hd, "p"):
                out["dropout"] = float(hd.p)
            out["pick_head"] = "dual pick/ban MLP"
            out["winrate_head"] = "stats + side emb MLP"
        elif model_key == "graphnet":
            if hasattr(model, "d_model"):
                out["d_model"] = int(model.d_model)
            if hasattr(model, "n_heads"):
                out["n_heads"] = int(model.n_heads)
            if hasattr(model, "num_layers"):
                out["num_layers"] = int(model.num_layers)
            if hasattr(model, "dropout"):
                out["dropout"] = float(model.dropout)
            if hasattr(model, "static_dim"):
                out["static_dim"] = int(model.static_dim)
            out["pick_head"] = "role-gated prototype + pairwise syn/cnt"
            out["winrate_head"] = "end-to-end antisymmetric"
        elif model_key == "v3":
            for attr in ("d_model", "n_heads", "num_layers", "ffn_dim", "dropout", "static_dim", "meta_dim"):
                if hasattr(model, attr):
                    val = getattr(model, attr)
                    out[attr] = float(val) if attr == "dropout" else int(val)
            out["pick_head"] = "role-conditioned transformer + priors"
            out["winrate_head"] = "calibrated antisymmetric ensemble"
        elif model_key == "oracle":
            for attr in ("d_emb", "hidden_dim", "num_blocks", "dropout_rate"):
                if hasattr(model, attr):
                    val = getattr(model, attr)
                    key = "dropout" if attr == "dropout_rate" else attr
                    out[key] = float(val) if attr == "dropout_rate" else int(val)
            out["pick_head"] = "factorized role experts + PMI priors"
            out["winrate_head"] = "calibrated antisymmetric LogReg"

    if isinstance(ckpt_arch, dict):
        for k, v in ckpt_arch.items():
            out[k] = v
    return out


def _infer_hyperparameters(
    model_key: str,
    ckpt_hyper: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """Return complete hyperparameters dict using checkpoint values over registry defaults."""
    out: dict[str, Any] = {
        "optimizer": "AdamW",
        "scheduler": "Warmup + Cosine",
    }
    try:
        spec = get_model_spec(model_key)
        for k, v in (spec.default_config or {}).items():
            out[k] = v
    except ValueError:
        pass
    if isinstance(ckpt_hyper, dict):
        for k, v in ckpt_hyper.items():
            out[k] = v
    return out


def _load_v3_history_run() -> Optional[dict[str, Any]]:
    """Parse `draft_v3_clean_history.json` into the same curve format as TensorBoard runs."""
    if not V3_HISTORY_PATH.is_file():
        return None
    try:
        with open(V3_HISTORY_PATH, "r", encoding="utf-8") as f:
            payload = json.load(f)
        history = payload.get("history")
        if not isinstance(history, list) or len(history) < MIN_RUN_EPOCHS:
            return None
        curve = []
        for idx, row in enumerate(history):
            ep = int(row.get("epoch", idx + 1))
            curve.append({
                "epoch": ep,
                "train_loss": _round_opt(row.get("train_loss")),
                "val_loss": _round_opt(row.get("role_pick_ce")),
                "train_top1": None,
                "train_top5": None,
                "train_top10": None,
                "val_top1": _round_opt(row.get("role_pick_top1")),
                "val_top5": _round_opt(row.get("role_pick_top5")),
                "val_top10": _round_opt(row.get("role_pick_top10")),
                "val_role_acc": _round_opt(row.get("role_acc")),
                "val_wr_mae": None,
                "val_wr_mae_late": None,
                "val_wr_acc_late": _round_opt(row.get("wr_late_acc")),
                "val_pick_top10": _round_opt(row.get("role_pick_top10")),
                "val_ban_top10": _round_opt(row.get("clean_ban_top10")),
            })
        t10 = [p for p in curve if p["val_top10"] is not None]
        best = max(t10, key=lambda p: p["val_top10"]) if t10 else None
        return {
            "run_name": "draft_v3_clean",
            "family": "v3",
            "epochs": len(curve),
            "best_epoch": best["epoch"] if best else None,
            "best_val_top10": best["val_top10"] if best else None,
            "best_val_top5": best["val_top5"] if best else None,
            "best_val_top1": best["val_top1"] if best else None,
            "best_val_loss": min((p["val_loss"] for p in curve if p["val_loss"] is not None), default=None),
            "best_val_role_acc": max((p["val_role_acc"] for p in curve if p["val_role_acc"] is not None), default=None),
            "best_val_wr_acc_late": max((p["val_wr_acc_late"] for p in curve if p["val_wr_acc_late"] is not None), default=None),
            "best_val_wr_mae_late": None,
            "curve": curve,
            "_mtime": V3_HISTORY_PATH.stat().st_mtime,
        }
    except Exception as exc:
        logger.warning("Failed reading V3 history JSON %s: %s", V3_HISTORY_PATH, exc)
        return None


class TelemetryCollector:
    """Extensible overview builder; subclass & override hooks to add new metric sources."""

    def collect_dataset(self) -> dict[str, Any]:
        return _cached_dataset_overview()

    def collect_runs(self) -> list[dict[str, Any]]:
        return _cached_tensorboard_runs()

    def resolve_checkpoint(self, model_key: str) -> Optional[str]:
        try:
            spec = get_model_spec(model_key)
        except ValueError:
            return None
        export_name = spec.export_name or f"{model_key}_model.pth"
        direct = MODELS_DIR / export_name
        if direct.is_file():
            return str(direct)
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
                "architecture": _infer_architecture(key, model, ckpt_info.get("architecture"), dataset["num_champions"]),
                "hyperparameters": _infer_hyperparameters(key, ckpt_info.get("hyperparameters")),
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
    active_families = {s.name for s in list_api_specs()}
    parsed: list[dict[str, Any]] = []

    v3_run = _load_v3_history_run()
    if v3_run is not None and v3_run["family"] in active_families:
        parsed.append(v3_run)

    if RUNS_DIR.is_dir():
        try:
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        except Exception:
            EventAccumulator = None
        if EventAccumulator is not None:
            for run_dir in sorted(RUNS_DIR.iterdir()):
                if not run_dir.is_dir():
                    continue
                family = _infer_run_family(run_dir.name)
                if family not in active_families:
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
                        "family": family,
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

    if not parsed and TELEMETRY_SNAPSHOT_PATH.is_file():
        try:
            snap = json.loads(TELEMETRY_SNAPSHOT_PATH.read_text(encoding="utf-8"))
            snap_runs = snap.get("runs") if isinstance(snap, dict) else None
            if isinstance(snap_runs, list):
                parsed = [
                    r for r in snap_runs
                    if isinstance(r, dict) and r.get("family") in active_families
                ]
                for r in parsed:
                    r.setdefault("_mtime", 0.0)
        except (OSError, ValueError):
            pass

    parsed.sort(key=lambda r: (r["best_val_top10"] or -1.0, r["_mtime"]), reverse=True)
    kept: list[dict[str, Any]] = []
    per_family: dict[str, int] = {}
    for run in parsed:
        fam = run["family"]
        if per_family.get(fam, 0) >= MAX_RUNS_PER_FAMILY:
            continue
        per_family[fam] = per_family.get(fam, 0) + 1
        kept.append(run)
    return kept[:MAX_RUNS_RETURNED]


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
    if not out["available"] and TELEMETRY_SNAPSHOT_PATH.is_file():
        try:
            snap = json.loads(TELEMETRY_SNAPSHOT_PATH.read_text(encoding="utf-8"))
            snap_ds = snap.get("dataset") if isinstance(snap, dict) else None
            if isinstance(snap_ds, dict) and snap_ds.get("available"):
                out.update(snap_ds)
        except (OSError, ValueError):
            pass
    return out


_default_collector = TelemetryCollector()


def get_models_overview(
    models: dict[int, torch.nn.Module],
    metadata: dict[int, dict[str, Any]],
    device: str,
) -> dict[str, Any]:
    return _default_collector.build_overview(models, metadata, device)


def write_telemetry_snapshot(out_path: Path | None = None) -> Path:
    """Write a compact production snapshot of training runs and dataset overview."""
    target = out_path or TELEMETRY_SNAPSHOT_PATH
    _cached_tensorboard_runs.cache_clear()
    _cached_dataset_overview.cache_clear()
    snap = {
        "runs": _cached_tensorboard_runs(),
        "dataset": _cached_dataset_overview(),
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(snap, separators=(",", ":")), encoding="utf-8")
    return target
