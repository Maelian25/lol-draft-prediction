"""Draft inference engine & artifact hub — driven directly by `src.training.registry`."""

from __future__ import annotations

from functools import lru_cache
import itertools
import os
from pathlib import Path
import re
from typing import Any, Dict, Iterable, Optional, Tuple

from dotenv import load_dotenv
import pandas as pd
import requests
import torch

from src.ML_training.utils import expand_mask
from src.training.registry import ModelContext, ModelSpec, list_api_specs
from src.utils.champions_helper import champ_id_to_idx_map, get_num_champions
from src.utils.logger_config import get_logger

logger = get_logger("DraftService", "draft_api.log", consolidated_file=None)

BACKEND_DIR = Path("./app/backend")
MODELS_DIR = BACKEND_DIR / "models"
SYNERGY_MATRIX_PATH = Path("./data/matrices/synergy_matrix.parquet")
COUNTER_MATRIX_PATH = Path("./data/matrices/counter_matrix.parquet")
V3_WR_ENSEMBLE_PATH = Path("./data/v3/wr_ensemble.pt")
EXTRA_HF_ARTIFACTS: Tuple[Tuple[Path, str], ...] = ((V3_WR_ENSEMBLE_PATH, "wr_ensemble.pt"),)


def load_backend_env() -> None:
    load_dotenv(BACKEND_DIR / ".env")
    load_dotenv("./.env")


def get_inference_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def find_best_checkpoint(folder: str | Path, prefix: str) -> Optional[str]:
    """Return the highest-numbered `{prefix}*<int>.pth` file in `folder`."""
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


class ArtifactHub:
    """Downloads missing model checkpoints or calibration artifacts from HF Hub / HTTP."""

    def __init__(self, models_dir: str | Path = MODELS_DIR, timeout: int = 120):
        self.models_dir = Path(models_dir)
        self.timeout = timeout

    def resolve_url(self, filename: str) -> Optional[str]:
        load_backend_env()
        base_url = os.getenv("MODEL_BASE_URL", "").strip().rstrip("/")
        if base_url:
            return f"{base_url}/{filename}"
        hf_repo = os.getenv("HF_MODEL_REPO", "").strip().strip("/")
        if hf_repo:
            rev = os.getenv("HF_MODEL_REVISION", "main").strip() or "main"
            return f"https://huggingface.co/{hf_repo}/resolve/{rev}/{filename}"
        return None

    def download(self, filename: str, target_path: str | Path) -> Optional[str]:
        url = self.resolve_url(filename)
        if not url:
            logger.info("No remote URL configured for '%s' (set HF_MODEL_REPO or MODEL_BASE_URL).", filename)
            return None
        dest = Path(target_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f".{dest.name}.tmp")
        headers = {}
        token = os.getenv("HF_TOKEN", "").strip()
        if token and "huggingface.co" in url:
            headers["Authorization"] = f"Bearer {token}"
        try:
            logger.info("Downloading '%s' from %s...", filename, url)
            with requests.get(url, headers=headers, stream=True, timeout=self.timeout) as resp:
                resp.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            tmp.replace(dest)
            return str(dest)
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            logger.warning("Could not download '%s' from %s: %s", filename, url, exc)
            return None

    def resolve_checkpoint(self, spec: ModelSpec) -> Tuple[Optional[str], Optional[str]]:
        filename = spec.export_name or f"{spec.name}_model.pth"
        local = self.models_dir / filename
        if local.exists():
            return str(local), "local"
        if spec.ckpt_dir and spec.ckpt_prefix:
            best = find_best_checkpoint(spec.ckpt_dir, spec.ckpt_prefix)
            if best and os.path.exists(best):
                return best, "local_training_checkpoint"
        fetched = self.download(filename, local)
        if fetched and os.path.exists(fetched):
            return fetched, "remote_hub"
        return None, None


def _read_checkpoint(path: str, device: str) -> Tuple[Optional[dict], Dict[str, Any]]:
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
    sd, _ = _read_checkpoint(ckpt_path, device)
    if sd is None:
        return False
    try:
        model.load_state_dict(sd)
        return True
    except Exception as exc:
        logger.error("Failed loading weights from %s: %s", ckpt_path, exc, exc_info=True)
        return False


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
            bk = int(b) if int(b) in cnt_df.columns else b
            if bk not in cnt_df.columns:
                continue
            for r in rp_ids:
                rk = int(r) if int(r) in cnt_df.index else r
                if rk in cnt_df.index:
                    vals.append(float(cnt_df.loc[rk, bk]))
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


class DraftEngine:
    """Zero-branch runtime engine: loads & executes every API model via `src.training.registry`."""

    def __init__(self, device: Optional[str] = None, models_dir: str | Path = MODELS_DIR):
        self.device = device or get_inference_device()
        self.hub = ArtifactHub(models_dir=models_dir)
        self.specs: Dict[int, ModelSpec] = {}
        self.models: Dict[int, torch.nn.Module] = {}
        self.metadata: Dict[int, Dict[str, Any]] = {}
        self._wr_ensemble: Optional[Dict[str, torch.Tensor]] = None
        self._wr_attempted = False

    def load(self) -> None:
        self.specs.clear()
        self.models.clear()
        self.metadata.clear()
        num_champions = get_num_champions()
        api_specs = list_api_specs()
        logger.info("Loading %d registry models on %s (C=%d)", len(api_specs), self.device, num_champions)

        for spec in api_specs:
            ckpt_path, source = self.hub.resolve_checkpoint(spec)
            sd, arch = _read_checkpoint(ckpt_path, self.device) if ckpt_path else (None, {})
            ctx = ModelContext(
                num_champions=int(arch.get("num_champions", num_champions)),
                pad_idx=int(arch.get("num_champions", num_champions)),
                num_patches=int(arch.get("num_patches", 2)),
                num_regions=int(arch.get("num_regions", 3)),
                num_tiers=int(arch.get("num_tiers", 3)),
            )
            adapter = spec.builder(ctx, **arch)
            model = adapter.raw_model

            loaded = False
            if sd is not None:
                try:
                    model.load_state_dict(sd)
                    loaded = True
                    logger.info("Loaded %s from %s (%s)", spec.display_name, ckpt_path, source)
                except Exception as exc:
                    logger.error("Failed loading weights for %s: %s", spec.display_name, exc, exc_info=True)
            if not loaded:
                logger.warning("No weights loaded for %s; using fallback weights.", spec.display_name)

            model.to(self.device).eval()
            mid = int(spec.api_id)
            self.specs[mid] = spec
            self.models[mid] = model
            self.metadata[mid] = {
                "id": mid,
                "key": spec.name,
                "name": spec.display_name,
                "label": spec.label,
                "weights_loaded": loaded,
                "weights_source": source if loaded else "untrained_fallback",
            }

    def get_wr_ensemble(self) -> Optional[Dict[str, torch.Tensor]]:
        if self._wr_ensemble is not None or self._wr_attempted:
            return self._wr_ensemble
        self._wr_attempted = True
        if not V3_WR_ENSEMBLE_PATH.exists():
            self.hub.download("wr_ensemble.pt", V3_WR_ENSEMBLE_PATH)
        if V3_WR_ENSEMBLE_PATH.exists():
            try:
                self._wr_ensemble = torch.load(V3_WR_ENSEMBLE_PATH, map_location="cpu", weights_only=False)
                logger.info("Loaded v3 WR ensemble from %s", V3_WR_ENSEMBLE_PATH)
            except Exception as exc:
                logger.warning("Failed to load v3 WR ensemble: %s", exc)
        return self._wr_ensemble

    def list_models(self) -> list[Dict[str, Any]]:
        return list(self.metadata.values())

    def predict(self, data: Any) -> Dict[str, Any]:
        spec = self.specs.get(data.model_id)
        model = self.models.get(data.model_id)
        if spec is None or model is None:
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
            cl, rl, wl = spec.api_predict(
                model,
                tensors,
                otp_penalty=data.otp_penalty,
                wr_boost=data.wr_boost,
                target_role=data.target_role,
                blue_pick_roles=data.blue_pick_roles,
                red_pick_roles=data.red_pick_roles,
                wr_ensemble=self.get_wr_ensemble() if spec.uses_wr_ensemble else None,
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
