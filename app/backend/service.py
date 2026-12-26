"""Draft prediction service: model loading, preprocessing, inference, and scoring."""

from __future__ import annotations

from functools import lru_cache
import itertools
import os
from pathlib import Path
import re
from typing import Any, Dict, Iterable, Optional, Tuple

import pandas as pd
import torch

from app.backend.config import (
    BackendModelSpec,
    COUNTER_MATRIX_PATH,
    MODEL_SPECS,
    MODELS_DIR,
    SYNERGY_MATRIX_PATH,
    TRAINING_CHECKPOINT_DIRS,
    V3_WR_ENSEMBLE_PATH,
    get_inference_device,
)
from app.backend.hub import download_artifact_from_hub, download_model_from_hub
from src.ML_models.draft_MLP import DraftMLPModel
from src.ML_models.draft_graph_net import DraftGraphNet
from src.ML_models.draft_transformer import DraftTransformer
from src.ML_training.utils import expand_mask
from src.utils.champions_helper import champ_id_to_idx_map, get_num_champions
from src.utils.logger_config import get_logger
from src.v3.inference import predict_v3
from src.v3.model import DraftV3Net

logger = get_logger("DraftService", "draft_api.log", consolidated_file=None)


def find_best_checkpoint(folder: str | Path, prefix: str) -> Optional[str]:
    """Return the highest-scored `{prefix}*<int>.pth` file in `folder`, or None."""
    if not os.path.isdir(folder):
        return None
    best_file: Optional[str] = None
    best_score = -1
    for name in os.listdir(folder):
        if not (name.startswith(prefix) and name.endswith(".pth")):
            continue
        match = re.search(r"(\d+)\.pth$", name)
        if match and int(match.group(1)) > best_score:
            best_score = int(match.group(1))
            best_file = name
    return os.path.join(str(folder), best_file) if best_file else None


def resolve_checkpoint(
    model_type: str, folder: str | Path = MODELS_DIR
) -> Tuple[Optional[str], Optional[str]]:
    """Resolve checkpoint from backend dir, local training checkpoints, or HF Hub."""
    local_path = Path(folder) / f"{model_type}_model.pth"
    if local_path.exists():
        return str(local_path), "local"

    if model_type in TRAINING_CHECKPOINT_DIRS:
        ckpt_dir, prefix = TRAINING_CHECKPOINT_DIRS[model_type]
        best_local = find_best_checkpoint(ckpt_dir, prefix)
        if best_local and os.path.exists(best_local):
            return best_local, "local_training_checkpoint"

    downloaded = download_model_from_hub(model_type, download_dir=folder)
    if downloaded and os.path.exists(downloaded):
        return downloaded, "remote_hub"

    return None, None


def _build_model(spec: BackendModelSpec, num_champions: int, arch: Dict[str, Any]) -> torch.nn.Module:
    if spec.key == "mlp":
        return DraftMLPModel(
            num_champions=num_champions,
            num_roles=5,
            mode="learnable",
            embed_size=int(arch.get("embed_size", 128)),
            hidden_dim=int(arch.get("hidden_dim", 512)),
            num_res_blocks=int(arch.get("num_res_blocks", 4)),
            dropout=float(arch.get("dropout", 0.4)),
        )
    if spec.key == "transformer":
        return DraftTransformer(
            num_champions=num_champions,
            num_roles=5,
            dim_feedforward=int(arch.get("dim_feedforward", 768)),
            nhead=int(arch.get("nhead", 8)),
            d_model=int(arch.get("d_model", 256)),
            num_layers=int(arch.get("num_layers", 4)),
            dropout=float(arch.get("dropout", 0.25)),
        )
    if spec.key == "graphnet":
        return DraftGraphNet(
            num_champions=num_champions,
            num_roles=5,
            static_dim=int(arch.get("static_dim", 49)),
            d_model=int(arch.get("d_model", 192)),
            n_heads=int(arch.get("n_heads", 6)),
            num_layers=int(arch.get("num_layers", 3)),
            dropout=float(arch.get("dropout", 0.25)),
        )
    if spec.key == "v3":
        return DraftV3Net(
            num_champions=int(arch.get("num_champions", num_champions)),
            static_dim=int(arch.get("static_dim", 31)),
            meta_dim=int(arch.get("meta_dim", 11)),
            num_patches=int(arch.get("num_patches", 2)),
            num_regions=int(arch.get("num_regions", 3)),
            num_tiers=int(arch.get("num_tiers", 3)),
            d_model=int(arch.get("d_model", 256)),
            n_heads=int(arch.get("n_heads", 8)),
            num_layers=int(arch.get("num_layers", 4)),
            ffn_dim=int(arch.get("ffn_dim", 640)),
            dropout=float(arch.get("dropout", 0.20)),
        )
    raise ValueError(f"Unsupported backend model key: {spec.key}")


def _load_checkpoint_bundle(path: str, device: str) -> Tuple[Optional[dict], Dict[str, Any]]:
    try:
        raw = torch.load(path, map_location=device, weights_only=False)
        if isinstance(raw, dict):
            arch = raw["architecture"] if isinstance(raw.get("architecture"), dict) else {}
            sd = raw["model_state_dict"] if "model_state_dict" in raw else raw
            return sd, arch
        return raw, {}
    except Exception as exc:
        logger.error("Failed reading checkpoint %s: %s", path, exc, exc_info=True)
        return None, {}


def load_state_dict(model: torch.nn.Module, ckpt_path: str, device: str = "cpu") -> bool:
    """Load raw or wrapped state dict into `model`."""
    sd, _ = _load_checkpoint_bundle(ckpt_path, device)
    if sd is None:
        return False
    try:
        model.load_state_dict(sd)
        return True
    except Exception as exc:
        logger.error("Failed loading weights from %s: %s", ckpt_path, exc, exc_info=True)
        return False


def load_models(
    device: str = "cpu",
    metadata_out: Optional[Dict[int, Dict[str, Any]]] = None,
    models_dir: str | Path = MODELS_DIR,
) -> Dict[int, torch.nn.Module]:
    """Load all registered backend models from disk or remote hub."""
    models: Dict[int, torch.nn.Module] = {}
    num_champions = get_num_champions()
    logger.info("Loading %d models on device=%s (num_champions=%d)", len(MODEL_SPECS), device, num_champions)

    for spec in MODEL_SPECS:
        ckpt_path, source = resolve_checkpoint(spec.key, models_dir)
        state_dict, arch = _load_checkpoint_bundle(ckpt_path, device) if ckpt_path else (None, {})
        model = _build_model(spec, num_champions, arch)

        loaded = False
        if state_dict is not None:
            try:
                model.load_state_dict(state_dict)
                loaded = True
                logger.info("Loaded %s from %s (%s)", spec.name, ckpt_path, source)
            except Exception as exc:
                logger.error("Failed loading weights for %s: %s", spec.name, exc, exc_info=True)
        if not loaded:
            logger.warning("No weights loaded for %s; using fallback weights.", spec.name)

        model.to(device).eval()
        models[spec.id] = model
        if metadata_out is not None:
            metadata_out[spec.id] = {
                "id": spec.id,
                "key": spec.key,
                "name": spec.name,
                "label": spec.label,
                "weights_loaded": loaded,
                "weights_source": source if loaded else "untrained_fallback",
            }
    return models


@lru_cache(maxsize=1)
def _load_draft_matrices() -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    syn_df = pd.read_parquet(SYNERGY_MATRIX_PATH) if SYNERGY_MATRIX_PATH.is_file() else None
    cnt_df = pd.read_parquet(COUNTER_MATRIX_PATH) if COUNTER_MATRIX_PATH.is_file() else None
    return syn_df, cnt_df


def compute_draft_scores(
    blue_picks: Iterable[Any], red_picks: Iterable[Any]
) -> Dict[str, Optional[float]]:
    syn_df, cnt_df = _load_draft_matrices()
    bp_ids = [str(c) for c in blue_picks if str(c).isdigit()]
    rp_ids = [str(c) for c in red_picks if str(c).isdigit()]

    def _team_syn(ids: list[str]) -> Optional[float]:
        if syn_df is None:
            return None
        if len(ids) < 2:
            return 0.0
        vals = [
            float(syn_df.loc[a, b])
            for a, b in itertools.combinations(ids, 2)
            if a in syn_df.index and b in syn_df.columns
        ]
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    def _counter() -> Optional[float]:
        if cnt_df is None:
            return None
        if not bp_ids or not rp_ids:
            return 0.0
        vals = []
        for b in bp_ids:
            b_key = int(b) if int(b) in cnt_df.columns else b
            if b_key not in cnt_df.columns:
                continue
            for r in rp_ids:
                r_key = int(r) if int(r) in cnt_df.index else r
                if r_key in cnt_df.index:
                    vals.append(float(cnt_df.loc[r_key, b_key]))
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    return {"blue_synergy": _team_syn(bp_ids), "red_synergy": _team_syn(rp_ids), "counter_score": _counter()}


def preprocess_input(
    data: Any, device: str, num_champions: Optional[int] = None
) -> Tuple[Dict[str, torch.Tensor], Dict[str, int]]:
    if num_champions is None:
        num_champions = get_num_champions()
    id2idx = champ_id_to_idx_map()
    pad_idx = int(id2idx.get("PAD", num_champions))

    def _to_idx(items: Iterable[Any]) -> list[int]:
        out: list[int] = []
        for cid in items:
            if len(out) >= 5:
                break
            out.append(int(id2idx.get(str(cid), pad_idx)))
        return out + [pad_idx] * (5 - len(out))

    bp_idx = _to_idx(data.current_blue_picks)
    bb_idx = _to_idx(data.current_blue_bans)
    rp_idx = _to_idx(data.current_red_picks)
    rb_idx = _to_idx(data.current_red_bans)

    avail = torch.ones((1, num_champions), dtype=torch.long, device=device)
    for lst in (bp_idx, bb_idx, rp_idx, rb_idx):
        for vi in lst:
            if 0 <= vi < num_champions:
                avail[0, vi] = 0

    scores = compute_draft_scores(data.current_blue_picks, data.current_red_picks)
    x_tensor = torch.zeros((1, 10), dtype=torch.float32, device=device)
    x_tensor[0, -4] = float(scores["blue_synergy"] or 0.0)
    x_tensor[0, -3] = float(scores["red_synergy"] or 0.0)
    x_tensor[0, -2] = float(scores["counter_score"] or 0.0)
    x_tensor[0, -1] = float(data.next_side)

    return {
        "bp": torch.tensor([bp_idx], dtype=torch.long, device=device),
        "bb": torch.tensor([bb_idx], dtype=torch.long, device=device),
        "rp": torch.tensor([rp_idx], dtype=torch.long, device=device),
        "rb": torch.tensor([rb_idx], dtype=torch.long, device=device),
        "champ_availability": expand_mask(avail),
        "blue_roles_available": torch.tensor([list(data.blue_roles_available)[:5]], dtype=torch.long, device=device),
        "red_roles_available": torch.tensor([list(data.red_roles_available)[:5]], dtype=torch.long, device=device),
        "X": x_tensor,
        "step": torch.tensor([data.step], dtype=torch.long, device=device),
        "next_side": torch.tensor([[data.next_side]], dtype=torch.long, device=device),
        "next_phase": torch.tensor([data.next_phase], dtype=torch.long, device=device),
    }, id2idx


def postprocess_output(
    champ_logits: torch.Tensor,
    role_logits: torch.Tensor,
    wr_logits: torch.Tensor,
    id2idx: Dict[str, int],
    used_champ_ids: Optional[set[int]] = None,
    weights_loaded: bool = False,
    next_side: int = 1,
    draft_scores: Optional[Dict[str, Optional[float]]] = None,
) -> Dict[str, Any]:
    idx2id = {v: int(k) for k, v in id2idx.items() if k != "PAD"}
    pad_idx = id2idx.get("PAD")
    used_ids = used_champ_ids or set()

    logits_1d = champ_logits.squeeze(0).clone()
    if pad_idx is not None and 0 <= pad_idx < logits_1d.size(0):
        logits_1d[pad_idx] = float("-inf")
    for idx, cid in idx2id.items():
        if cid in used_ids and 0 <= idx < logits_1d.size(0):
            logits_1d[idx] = float("-inf")

    probs = torch.softmax(logits_1d, dim=-1)
    top_vals, top_indices = torch.topk(probs, min(10, probs.size(0)))

    top_champs: list[int] = []
    recommendations: list[dict[str, Any]] = []
    for prob_val, idx_val in zip(top_vals.tolist(), top_indices.tolist()):
        champ_id = idx2id.get(int(idx_val))
        if champ_id is None:
            continue
        top_champs.append(champ_id)
        recommendations.append({"champion_id": champ_id, "probability": round(float(prob_val), 4)})

    role_probs = torch.softmax(role_logits.squeeze(0), dim=-1).tolist()
    blue_wr = float(torch.sigmoid(wr_logits).squeeze().item())
    red_wr = 1.0 - blue_wr

    return {
        "top_champions": top_champs,
        "recommendations": recommendations,
        "top_roles": int(torch.argmax(role_logits).squeeze().item()),
        "role_probabilities": [round(float(p), 4) for p in role_probs],
        "winrate": round(blue_wr if next_side == 1 else red_wr, 4),
        "blue_winrate": round(blue_wr, 4),
        "red_winrate": round(red_wr, 4),
        "weights_loaded": weights_loaded,
        "draft_scores": draft_scores or {"blue_synergy": None, "red_synergy": None, "counter_score": None},
    }


def predict_with_model(
    model: torch.nn.Module,
    tensors: Dict[str, torch.Tensor],
    *,
    otp_penalty: float = 0.18,
    wr_boost: float = 0.12,
    target_role: Optional[int] = None,
    blue_pick_roles: Optional[list[Optional[int]]] = None,
    red_pick_roles: Optional[list[Optional[int]]] = None,
    wr_ensemble: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if isinstance(model, DraftV3Net):
        return predict_v3(
            model=model,
            blue_picks=tensors["bp"].squeeze(0).tolist(),
            red_picks=tensors["rp"].squeeze(0).tolist(),
            blue_bans=tensors["bb"].squeeze(0).tolist(),
            red_bans=tensors["rb"].squeeze(0).tolist(),
            next_side=int(tensors["next_side"].squeeze().item()),
            next_phase=int(tensors["next_phase"].squeeze().item()),
            target_role=target_role,
            blue_pick_roles=blue_pick_roles,
            red_pick_roles=red_pick_roles,
            otp_penalty=otp_penalty,
            wr_boost=wr_boost,
            wr_ensemble=wr_ensemble,
            device=str(tensors["bp"].device),
        )
    args = (
        tensors["X"],
        tensors["bp"],
        tensors["rp"],
        tensors["bb"],
        tensors["rb"],
        tensors["champ_availability"],
        tensors["blue_roles_available"],
        tensors["red_roles_available"],
        tensors["step"],
        tensors["next_side"],
        tensors["next_phase"],
    )
    if isinstance(model, DraftGraphNet):
        return model(*args, otp_penalty=otp_penalty)
    return model(*args)


class DraftEngine:
    """Encapsulated runtime state for FastAPI inference (replaces module globals)."""

    def __init__(self, device: Optional[str] = None, models_dir: str | Path = MODELS_DIR):
        self.device = device or get_inference_device()
        self.models_dir = Path(models_dir)
        self.models: Dict[int, torch.nn.Module] = {}
        self.metadata: Dict[int, Dict[str, Any]] = {}
        self._wr_ensemble: Optional[Dict[str, torch.Tensor]] = None
        self._wr_loaded_attempted = False

    def load(self) -> None:
        self.metadata.clear()
        self.models = load_models(device=self.device, metadata_out=self.metadata, models_dir=self.models_dir)

    def get_wr_ensemble(self) -> Optional[Dict[str, torch.Tensor]]:
        if self._wr_ensemble is not None or self._wr_loaded_attempted:
            return self._wr_ensemble
        self._wr_loaded_attempted = True
        path = V3_WR_ENSEMBLE_PATH
        if not path.exists():
            download_artifact_from_hub("wr_ensemble.pt", path)
        if path.exists():
            try:
                self._wr_ensemble = torch.load(path, map_location="cpu", weights_only=False)
                logger.info("Loaded v3 WR ensemble from %s", path)
            except Exception as exc:
                logger.warning("Failed to load v3 WR ensemble: %s", exc)
        return self._wr_ensemble

    def list_models(self) -> list[Dict[str, Any]]:
        return list(self.metadata.values())

    def predict(self, data: Any) -> Dict[str, Any]:
        model = self.models.get(data.model_id)
        if model is None:
            raise KeyError(data.model_id)
        meta = self.metadata.get(data.model_id, {})

        used_ids = {
            int(cid)
            for lst in (
                data.current_blue_picks,
                data.current_blue_bans,
                data.current_red_picks,
                data.current_red_bans,
            )
            for cid in lst
            if str(cid).isdigit()
        }

        with torch.no_grad():
            tensors, id2idx = preprocess_input(data, device=self.device)
            scores = compute_draft_scores(data.current_blue_picks, data.current_red_picks)
            cl, rl, wl = predict_with_model(
                model,
                tensors,
                otp_penalty=data.otp_penalty,
                wr_boost=data.wr_boost,
                target_role=data.target_role,
                blue_pick_roles=data.blue_pick_roles,
                red_pick_roles=data.red_pick_roles,
                wr_ensemble=self.get_wr_ensemble() if isinstance(model, DraftV3Net) else None,
            )
            return postprocess_output(
                cl,
                rl,
                wl,
                id2idx,
                used_champ_ids=used_ids,
                weights_loaded=bool(meta.get("weights_loaded", False)),
                next_side=data.next_side,
                draft_scores=scores,
            )
