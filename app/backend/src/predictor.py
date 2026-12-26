from functools import lru_cache
import itertools
import math
from typing import Any, Dict, Iterable, Optional, Tuple
import os
import re
import pandas as pd
import torch

from app.backend.src.utils import download_artifact_from_hub, download_model_from_hub
from src.ML_models.draft_MLP import DraftMLPModel
from src.ML_models.draft_graph_net import DraftGraphNet
from src.ML_models.draft_transformer import DraftTransformer
from src.ML_training.utils import expand_mask
from src.utils.champions_helper import champ_id_to_idx_map, get_num_champions
from src.utils.logger_config import get_logger
from src.v3.inference import predict_v3
from src.v3.model import DraftV3Net

# Initialize module logger
logger = get_logger("Predictor", "predictor.log", consolidated_file="draft_api.log")

TRAINING_CHECKPOINT_DIRS = {
    "mlp": ("data/MLP_checkpoints", "mlp"),
    "transformer": ("data/TRANSFORMER_checkpoints", "transformer"),
    "graphnet": ("data/GRAPHNET_checkpoints", "best_model"),
    "v3": ("data/V3_checkpoints", "best_v3"),
}

_WR_ENSEMBLE_CACHE: Optional[Dict[str, torch.Tensor]] = None


def _get_wr_ensemble() -> Optional[Dict[str, torch.Tensor]]:
    global _WR_ENSEMBLE_CACHE
    if _WR_ENSEMBLE_CACHE is not None:
        return _WR_ENSEMBLE_CACHE
    path = "./data/v3/wr_ensemble.pt"
    if not os.path.exists(path):
        downloaded = download_artifact_from_hub("wr_ensemble.pt", path)
        if downloaded:
            path = downloaded
    if os.path.exists(path):
        try:
            _WR_ENSEMBLE_CACHE = torch.load(path, map_location="cpu", weights_only=False)
            logger.info("Loaded leak-free v3 WR ensemble from %s", path)
        except Exception as err:
            logger.warning("Failed to load v3 WR ensemble: %s", err)
    return _WR_ENSEMBLE_CACHE


def get_best_checkpoint(folder: str, prefix: str) -> Optional[str]:
    """Get the best checkpoint file from the specified folder, local development version."""
    if not os.path.isdir(folder):
        return None
    try:
        files = [
            f for f in os.listdir(folder) if f.startswith(prefix) and f.endswith(".pth")
        ]
    except Exception:
        logger.exception("Unable to list checkpoint folder: %s", folder)
        return None

    best_file = None
    best_score = -1
    for f in files:
        m = re.search(r"(\d+)\.pth$", f)
        if m:
            score = int(m.group(1))
            if score > best_score:
                best_score = score
                best_file = f

    return os.path.join(folder, best_file) if best_file else None


def get_checkpoint(
    model_type: str = "transformer",
    folder: str = "./app/backend/models",
) -> Tuple[Optional[str], Optional[str]]:
    """Resolve checkpoint path for ``model_type``.

    Checks:
    1. Local backend models directory (``{folder}/{model_type}_model.pth``)
    2. Local training checkpoints (``data/*_checkpoints``)
    3. Free remote hub (Hugging Face Hub / direct URL via ``MODEL_BASE_URL``)

    Returns ``(checkpoint_path, source_label)`` or ``(None, None)``.
    """
    local_model_path = os.path.join(folder, f"{model_type}_model.pth")
    if os.path.exists(local_model_path):
        return local_model_path, "local"

    if model_type in TRAINING_CHECKPOINT_DIRS:
        ckpt_dir, prefix = TRAINING_CHECKPOINT_DIRS[model_type]
        best_local = get_best_checkpoint(ckpt_dir, prefix)
        if best_local and os.path.exists(best_local):
            return best_local, "local_training_checkpoint"

    downloaded = download_model_from_hub(model_type, folder)
    if downloaded and os.path.exists(downloaded):
        return downloaded, "remote_hub"

    return None, None


def _load_state_dict(model: torch.nn.Module, ckpt_path: str, device: str) -> bool:
    """Load model weights from checkpoint path, supporting both wrapped and raw dicts."""
    try:
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        state_dict = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
        model.load_state_dict(state_dict)
        return True
    except Exception as err:
        logger.error("Failed to load weights from %s: %s", ckpt_path, err, exc_info=True)
        return False


def load_models(
    device: str = "cpu",
    metadata_out: Optional[Dict[int, Dict[str, Any]]] = None,
) -> Dict[int, torch.nn.Module]:
    """Load pre-trained models from disk (or free hub) and return a dict of models.

    Keys are model IDs: 1=MLP, 2=Transformer.
    If no weights are found, falls back to initialized weights so the API remains usable.
    """
    models: Dict[int, torch.nn.Module] = {}

    num_champions = get_num_champions()
    logger.info("Loading models on device: %s (num_champions=%d)", device, num_champions)

    # 1: MLP
    mlp_ckpt, mlp_source = get_checkpoint("mlp", "./app/backend/models")
    model_mlp = DraftMLPModel(
        num_champions=num_champions,
        num_roles=5,
        mode="learnable",
        embed_size=128,
        hidden_dim=512,
        num_res_blocks=4,
        dropout=0.4,
    )
    mlp_loaded = False
    if mlp_ckpt:
        mlp_loaded = _load_state_dict(model_mlp, mlp_ckpt, device)
        if mlp_loaded:
            logger.info("MLP checkpoint loaded from %s (%s)", mlp_ckpt, mlp_source)
    if not mlp_loaded:
        logger.warning("No MLP weights loaded; using initialized fallback weights.")

    model_mlp.to(device)
    model_mlp.eval()
    models[1] = model_mlp
    if metadata_out is not None:
        metadata_out[1] = {
            "id": 1,
            "key": "mlp",
            "name": "DraftMLPModel",
            "label": "MLP (Residual)",
            "weights_loaded": mlp_loaded,
            "weights_source": mlp_source if mlp_loaded else "untrained_fallback",
        }
    logger.info("MLP model ready and registered under id 1")

    # 2: Transformer
    tr_ckpt, tr_source = get_checkpoint("transformer", "./app/backend/models")
    model_tr = DraftTransformer(
        num_champions=num_champions,
        num_roles=5,
        dim_feedforward=768,
        nhead=8,
        d_model=256,
        num_layers=4,
        dropout=0.25,
    )
    tr_loaded = False
    if tr_ckpt:
        tr_loaded = _load_state_dict(model_tr, tr_ckpt, device)
        if tr_loaded:
            logger.info("Transformer checkpoint loaded from %s (%s)", tr_ckpt, tr_source)
    if not tr_loaded:
        logger.warning("No Transformer weights loaded; using initialized fallback weights.")

    model_tr.to(device)
    model_tr.eval()
    models[2] = model_tr
    if metadata_out is not None:
        metadata_out[2] = {
            "id": 2,
            "key": "transformer",
            "name": "DraftTransformer",
            "label": "Draft Transformer",
            "weights_loaded": tr_loaded,
            "weights_source": tr_source if tr_loaded else "untrained_fallback",
        }
    logger.info("Transformer model ready and registered under id 2")

    # 3: DraftGraphNet (Heterogeneous Pairwise Interaction GNN)
    gn_ckpt, gn_source = get_checkpoint("graphnet", "./app/backend/models")
    gn_arch: Dict[str, Any] = {}
    if gn_ckpt:
        try:
            raw_ck = torch.load(gn_ckpt, map_location="cpu", weights_only=False)
            if isinstance(raw_ck, dict) and isinstance(raw_ck.get("architecture"), dict):
                gn_arch = raw_ck["architecture"]
        except Exception:
            pass

    model_gn = DraftGraphNet(
        num_champions=num_champions,
        num_roles=5,
        static_dim=int(gn_arch.get("static_dim", 49)),
        d_model=int(gn_arch.get("d_model", 192)),
        n_heads=int(gn_arch.get("n_heads", 6)),
        num_layers=int(gn_arch.get("num_layers", 3)),
        dropout=float(gn_arch.get("dropout", 0.25)),
    )
    gn_loaded = False
    if gn_ckpt:
        gn_loaded = _load_state_dict(model_gn, gn_ckpt, device)
        if gn_loaded:
            logger.info("DraftGraphNet checkpoint loaded from %s (%s)", gn_ckpt, gn_source)
    if not gn_loaded:
        logger.warning("No DraftGraphNet weights loaded; using initialized fallback weights.")

    model_gn.to(device)
    model_gn.eval()
    models[3] = model_gn
    if metadata_out is not None:
        metadata_out[3] = {
            "id": 3,
            "key": "graphnet",
            "name": "DraftGraphNet",
            "label": "Draft GraphNet",
            "weights_loaded": gn_loaded,
            "weights_source": gn_source if gn_loaded else "untrained_fallback",
        }
    logger.info("DraftGraphNet model ready and registered under id 3")

    # 4: DraftV3Net (Zero-scratch Role-Slot Set Transformer + leak-free LOO WR ensemble)
    v3_ckpt, v3_source = get_checkpoint("v3", "./app/backend/models")
    v3_arch: Dict[str, Any] = {}
    if v3_ckpt:
        try:
            raw_v3 = torch.load(v3_ckpt, map_location="cpu", weights_only=False)
            if isinstance(raw_v3, dict) and isinstance(raw_v3.get("architecture"), dict):
                v3_arch = raw_v3["architecture"]
        except Exception:
            pass

    model_v3 = DraftV3Net(
        num_champions=int(v3_arch.get("num_champions", num_champions)),
        static_dim=int(v3_arch.get("static_dim", 31)),
        meta_dim=int(v3_arch.get("meta_dim", 11)),
        num_patches=int(v3_arch.get("num_patches", 2)),
        num_regions=int(v3_arch.get("num_regions", 3)),
        num_tiers=int(v3_arch.get("num_tiers", 3)),
        d_model=int(v3_arch.get("d_model", 256)),
        n_heads=int(v3_arch.get("n_heads", 8)),
        num_layers=int(v3_arch.get("num_layers", 4)),
        ffn_dim=int(v3_arch.get("ffn_dim", 640)),
        dropout=float(v3_arch.get("dropout", 0.20)),
    )
    v3_loaded = False
    if v3_ckpt:
        v3_loaded = _load_state_dict(model_v3, v3_ckpt, device)
        if v3_loaded:
            logger.info("DraftV3Net checkpoint loaded from %s (%s)", v3_ckpt, v3_source)
    if not v3_loaded:
        logger.warning("No DraftV3Net weights loaded; using initialized fallback weights.")

    model_v3.to(device)
    model_v3.eval()
    models[4] = model_v3
    if metadata_out is not None:
        metadata_out[4] = {
            "id": 4,
            "key": "v3",
            "name": "DraftV3Net",
            "label": "Draft V3 (Zero-Scratch)",
            "weights_loaded": v3_loaded,
            "weights_source": v3_source if v3_loaded else "untrained_fallback",
        }
    logger.info("DraftV3Net model ready and registered under id 4")

    return models


@lru_cache(maxsize=1)
def _load_draft_matrices() -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    """Load synergy and counter matrices from data/matrices if available."""
    syn_path = "./data/matrices/synergy_matrix.parquet"
    cnt_path = "./data/matrices/counter_matrix.parquet"
    syn_df = pd.read_parquet(syn_path) if os.path.exists(syn_path) else None
    cnt_df = pd.read_parquet(cnt_path) if os.path.exists(cnt_path) else None
    return syn_df, cnt_df


def compute_draft_scores(
    blue_picks: Iterable[Any], red_picks: Iterable[Any]
) -> Dict[str, Optional[float]]:
    """Compute team synergy and counter scores when parquet matrices are present."""
    syn_df, cnt_df = _load_draft_matrices()
    bp_ids = [str(c) for c in blue_picks if str(c).isdigit()]
    rp_ids = [str(c) for c in red_picks if str(c).isdigit()]

    def _team_syn(ids: list[str]) -> Optional[float]:
        if syn_df is None:
            return None
        if len(ids) < 2:
            return 0.0
        total = 0.0
        count = 0
        for c1, c2 in itertools.combinations(ids, 2):
            if c1 in syn_df.index and c2 in syn_df.columns:
                total += float(syn_df.loc[c1, c2])
                count += 1
        return round(total / count, 4) if count else 0.0

    def _counter() -> Optional[float]:
        if cnt_df is None:
            return None
        if not bp_ids or not rp_ids:
            return 0.0
        total = 0.0
        count = 0
        for b in bp_ids:
            for r in rp_ids:
                b_key = int(b) if int(b) in cnt_df.columns else b
                r_key = int(r) if int(r) in cnt_df.index else r
                if b_key in cnt_df.columns and r_key in cnt_df.index:
                    total += float(cnt_df.loc[r_key, b_key])
                    count += 1
        return round(total / count, 4) if count else 0.0

    return {
        "blue_synergy": _team_syn(bp_ids),
        "red_synergy": _team_syn(rp_ids),
        "counter_score": _counter(),
    }


def preprocess_input(
    data: Any, device: str, num_champions: Optional[int] = None
) -> Tuple[Dict[str, torch.Tensor], Dict[str, int]]:
    """Convert incoming JSON-like data (champion IDs) into model tensors.

    Automatically pads or truncates pick/ban lists to length 5.
    Returns a tuple (tensors_dict, id2idx_map).
    """
    if num_champions is None:
        num_champions = get_num_champions()
    id2idx = champ_id_to_idx_map()
    pad_idx = int(id2idx.get("PAD", num_champions))

    def _to_idx_list(lst: Iterable[Any]) -> list[int]:
        res = []
        for cid in lst:
            if len(res) >= 5:
                break
            idx = id2idx.get(str(cid))
            if idx is None:
                idx = pad_idx
                if str(cid) != "PAD":
                    logger.debug(
                        "Unknown champion id %s encountered during preprocessing; using PAD index %s",
                        cid,
                        pad_idx,
                    )
            res.append(int(idx))
        while len(res) < 5:
            res.append(pad_idx)
        return res

    bp_idx = _to_idx_list(data.current_blue_picks)
    bb_idx = _to_idx_list(data.current_blue_bans)
    rp_idx = _to_idx_list(data.current_red_picks)
    rb_idx = _to_idx_list(data.current_red_bans)

    batch_size = 1

    tensors: Dict[str, torch.Tensor] = {}
    tensors["bp"] = torch.tensor([bp_idx], dtype=torch.long, device=device)
    tensors["bb"] = torch.tensor([bb_idx], dtype=torch.long, device=device)
    tensors["rp"] = torch.tensor([rp_idx], dtype=torch.long, device=device)
    tensors["rb"] = torch.tensor([rb_idx], dtype=torch.long, device=device)

    # champ_mask: ones with zeros for used champions
    champ_availability = torch.ones(
        (batch_size, num_champions), dtype=torch.long, device=device
    )
    used = set()
    for lst in (bp_idx, bb_idx, rp_idx, rb_idx):
        for vi in lst:
            if 0 <= vi < num_champions:
                used.add(vi)
    for ui in used:
        champ_availability[0, ui] = 0

    champ_availability = expand_mask(champ_availability)
    tensors["champ_availability"] = champ_availability

    # Role masks: accept provided lists (length=5)
    tensors["blue_roles_available"] = torch.tensor(
        [list(data.blue_roles_available)[:5]], dtype=torch.long, device=device
    )
    tensors["red_roles_available"] = torch.tensor(
        [list(data.red_roles_available)[:5]], dtype=torch.long, device=device
    )

    # X placeholder: populate last 4 slots [blue_syn, red_syn, counter, side]
    x_tensor = torch.zeros((batch_size, 10), dtype=torch.float32, device=device)
    scores = compute_draft_scores(data.current_blue_picks, data.current_red_picks)
    x_tensor[0, -4] = float(scores["blue_synergy"] or 0.0)
    x_tensor[0, -3] = float(scores["red_synergy"] or 0.0)
    x_tensor[0, -2] = float(scores["counter_score"] or 0.0)
    x_tensor[0, -1] = float(data.next_side)
    tensors["X"] = x_tensor

    tensors["step"] = torch.tensor([data.step], dtype=torch.long, device=device)
    tensors["next_side"] = torch.tensor(
        [data.next_side], dtype=torch.long, device=device
    ).unsqueeze(1)
    tensors["next_phase"] = torch.tensor(
        [data.next_phase], dtype=torch.long, device=device
    )

    return tensors, id2idx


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
    """Convert model output tensors into human-readable format with probabilities."""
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
    k = min(10, probs.size(0))
    top_vals, top_indices = torch.topk(probs, k)

    recommendations = []
    top_champs = []
    for prob_val, idx_val in zip(top_vals.tolist(), top_indices.tolist()):
        champ_id = idx2id.get(int(idx_val))
        if champ_id is None:
            continue
        top_champs.append(champ_id)
        recommendations.append(
            {
                "champion_id": champ_id,
                "probability": round(float(prob_val), 4),
            }
        )

    role_probs = torch.softmax(role_logits.squeeze(0), dim=-1).tolist()
    top_roles = int(torch.argmax(role_logits).squeeze().item())

    # wr_head predicts Blue Side winrate directly (1.0 = Blue win, 0.0 = Red win)
    blue_winrate = float(torch.sigmoid(wr_logits).squeeze().item())
    red_winrate = 1.0 - blue_winrate
    side_winrate = blue_winrate if next_side == 1 else red_winrate

    logger.debug(
        "Postprocess result -> top_champs: %s | top_roles: %s | side_wr: %.4f",
        top_champs,
        top_roles,
        side_winrate,
    )

    return {
        "top_champions": top_champs,
        "recommendations": recommendations,
        "top_roles": top_roles,
        "role_probabilities": [round(float(p), 4) for p in role_probs],
        "winrate": round(side_winrate, 4),
        "blue_winrate": round(blue_winrate, 4),
        "red_winrate": round(red_winrate, 4),
        "weights_loaded": weights_loaded,
        "draft_scores": draft_scores or {
            "blue_synergy": None,
            "red_synergy": None,
            "counter_score": None,
        },
    }


def predict_with_model(
    model: torch.nn.Module,
    tensors: Dict[str, torch.Tensor],
    otp_penalty: float = 0.18,
    wr_boost: float = 0.12,
    target_role: Optional[int] = None,
    blue_pick_roles: Optional[list[Optional[int]]] = None,
    red_pick_roles: Optional[list[Optional[int]]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run inference with the given model and input tensors."""
    logger.debug("Running inference with model %s", model.__class__.__name__)
    if isinstance(model, DraftV3Net):
        device = str(tensors["bp"].device)
        outputs = predict_v3(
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
            wr_ensemble=_get_wr_ensemble(),
            device=device,
        )
    elif isinstance(model, DraftGraphNet):
        outputs = model(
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
            otp_penalty=otp_penalty,
        )
    else:
        outputs = model(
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
    logger.debug("Inference completed for model %s", model.__class__.__name__)
    return outputs
