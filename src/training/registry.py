"""Single plug-and-play model registry shared by training, benchmarking, FastAPI, telemetry, and HF Hub.

Add any new model architecture in one place:
    @register_model(
        "v4",
        api_id=5,
        display_name="DraftV4Net",
        label="Draft V4",
        default_config={"lr": 1e-3, "epochs": 15},
    )
    def _build_v4(ctx: ModelContext, **overrides) -> UnifiedModelAdapter:
        return DictModelAdapter(MyV4Model(...), ctx.num_champions, ctx.pad_idx)

Training (`python -m src.training --model v4`), benchmarking (`--benchmark`),
FastAPI serving (`/health`, `/models`, `/predict`, `/models/overview`),
and Hugging Face uploads (`upload-hf`) all pick it up automatically.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from src.ML_models.draft_MLP import DraftMLPModel
from src.ML_models.draft_graph_net import DraftGraphNet
from src.ML_models.draft_transformer import DraftTransformer
from src.training.adapters import DictModelAdapter, LegacyModelAdapter, UnifiedModelAdapter
from src.v3.inference import predict_v3
from src.v3.model import DraftV3Net


@dataclass
class ModelContext:
    num_champions: int
    pad_idx: int
    num_patches: int = 2
    num_regions: int = 3
    num_tiers: int = 3
    priors: Dict[str, torch.Tensor] = field(default_factory=dict)


ApiPredictFn = Callable[..., Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]


def _default_api_predict(
    model: torch.nn.Module,
    tensors: Dict[str, torch.Tensor],
    **kwargs: Any,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return model(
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


def _graphnet_api_predict(
    model: torch.nn.Module,
    tensors: Dict[str, torch.Tensor],
    *,
    otp_penalty: float = 0.18,
    **kwargs: Any,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return model(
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


def _v3_api_predict(
    model: torch.nn.Module,
    tensors: Dict[str, torch.Tensor],
    *,
    otp_penalty: float = 0.18,
    wr_boost: float = 0.12,
    target_role: Optional[int] = None,
    blue_pick_roles: Optional[list[Optional[int]]] = None,
    red_pick_roles: Optional[list[Optional[int]]] = None,
    wr_ensemble: Optional[Dict[str, torch.Tensor]] = None,
    **kwargs: Any,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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


@dataclass
class ModelSpec:
    name: str
    builder: Callable[..., UnifiedModelAdapter]
    api_id: Optional[int] = None
    display_name: str = ""
    label: str = ""
    default_config: Dict[str, Any] = field(default_factory=dict)
    export_name: Optional[str] = None
    ckpt_dir: Optional[str] = None
    ckpt_prefix: Optional[str] = None
    api_predict: ApiPredictFn = _default_api_predict
    uses_wr_ensemble: bool = False


_REGISTRY: Dict[str, ModelSpec] = {}


def register_model(
    name: str,
    *,
    api_id: Optional[int] = None,
    display_name: Optional[str] = None,
    label: Optional[str] = None,
    default_config: Optional[Dict[str, Any]] = None,
    export_name: Optional[str] = None,
    ckpt_dir: Optional[str] = None,
    ckpt_prefix: Optional[str] = None,
    api_predict: ApiPredictFn = _default_api_predict,
    uses_wr_ensemble: bool = False,
):
    def _decorator(fn: Callable[..., UnifiedModelAdapter]):
        key = name.lower().strip()
        _REGISTRY[key] = ModelSpec(
            name=key,
            builder=fn,
            api_id=api_id,
            display_name=display_name or fn.__name__,
            label=label or key.upper(),
            default_config=dict(default_config or {}),
            export_name=export_name or f"{key}_model.pth",
            ckpt_dir=ckpt_dir or f"data/{key.upper()}_checkpoints",
            ckpt_prefix=ckpt_prefix or f"best_{key}",
            api_predict=api_predict,
            uses_wr_ensemble=uses_wr_ensemble,
        )
        return fn

    return _decorator


def list_models() -> List[str]:
    return sorted(_REGISTRY.keys())


def list_api_specs() -> List[ModelSpec]:
    """Return models exposed on the REST API, ordered by `api_id`."""
    return sorted((s for s in _REGISTRY.values() if s.api_id is not None), key=lambda s: int(s.api_id))


def get_model_spec(name: str) -> ModelSpec:
    key = name.lower().strip()
    if key not in _REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Registered: {list_models()}")
    return _REGISTRY[key]


def build_model(name: str, ctx: ModelContext, **overrides: Any) -> UnifiedModelAdapter:
    return get_model_spec(name).builder(ctx, **overrides)


@register_model(
    "mlp",
    api_id=1,
    display_name="DraftMLPModel",
    label="MLP (Residual)",
    default_config={
        "epochs": 14,
        "batch_size": 512,
        "lr": 5e-4,
        "weight_decay": 2.5e-2,
        "label_smoothing": 0.0,
        "any_role_prob": 0.20,
        "train_wr": True,
    },
    export_name="mlp_model.pth",
    ckpt_dir="data/MLP_checkpoints",
    ckpt_prefix="mlp",
)
def _build_mlp(ctx: ModelContext, **overrides: Any) -> UnifiedModelAdapter:
    model = DraftMLPModel(
        num_champions=ctx.num_champions,
        num_roles=5,
        mode="learnable",
        embed_size=int(overrides.get("embed_size", 128)),
        hidden_dim=int(overrides.get("hidden_dim", 512)),
        num_res_blocks=int(overrides.get("num_res_blocks", 4)),
        dropout=float(overrides.get("dropout", 0.40)),
    )
    return LegacyModelAdapter(
        model,
        ctx.num_champions,
        ctx.pad_idx,
        cross_counter=ctx.priors.get("cross_counter"),
        team_synergy=ctx.priors.get("team_synergy"),
        pack_slots=bool(overrides.get("pack_slots", False)),
        needs_x_static=True,
    )


@register_model(
    "transformer",
    api_id=2,
    display_name="DraftTransformer",
    label="Draft Transformer",
    default_config={
        "epochs": 14,
        "batch_size": 512,
        "lr": 5e-4,
        "weight_decay": 1.5e-2,
        "label_smoothing": 0.0,
        "any_role_prob": 0.20,
        "train_wr": True,
    },
    export_name="transformer_model.pth",
    ckpt_dir="data/TRANSFORMER_checkpoints",
    ckpt_prefix="transformer",
)
def _build_transformer(ctx: ModelContext, **overrides: Any) -> UnifiedModelAdapter:
    model = DraftTransformer(
        num_champions=ctx.num_champions,
        num_roles=5,
        dim_feedforward=int(overrides.get("dim_feedforward", 768)),
        nhead=int(overrides.get("nhead", 8)),
        d_model=int(overrides.get("d_model", 256)),
        num_layers=int(overrides.get("num_layers", 4)),
        dropout=float(overrides.get("dropout", 0.25)),
    )
    return LegacyModelAdapter(
        model,
        ctx.num_champions,
        ctx.pad_idx,
        cross_counter=ctx.priors.get("cross_counter"),
        team_synergy=ctx.priors.get("team_synergy"),
        pack_slots=bool(overrides.get("pack_slots", False)),
        needs_x_static=True,
    )


@register_model(
    "graphnet",
    api_id=3,
    display_name="DraftGraphNet",
    label="Draft GraphNet",
    default_config={
        "epochs": 12,
        "batch_size": 512,
        "lr": 8e-4,
        "weight_decay": 2e-2,
        "label_smoothing": 0.0,
        "any_role_prob": 0.20,
        "train_wr": True,
    },
    export_name="graphnet_model.pth",
    ckpt_dir="data/GRAPHNET_checkpoints",
    ckpt_prefix="best_model",
    api_predict=_graphnet_api_predict,
)
def _build_graphnet(ctx: ModelContext, **overrides: Any) -> UnifiedModelAdapter:
    model = DraftGraphNet(
        num_champions=ctx.num_champions,
        num_roles=5,
        static_dim=int(overrides.get("static_dim", 49)),
        d_model=int(overrides.get("d_model", 192)),
        n_heads=int(overrides.get("n_heads", 6)),
        num_layers=int(overrides.get("num_layers", 3)),
        dropout=float(overrides.get("dropout", 0.25)),
    )
    return LegacyModelAdapter(
        model,
        ctx.num_champions,
        ctx.pad_idx,
        cross_counter=ctx.priors.get("cross_counter"),
        team_synergy=ctx.priors.get("team_synergy"),
        pack_slots=bool(overrides.get("pack_slots", False)),
        needs_x_static=False,
    )


@register_model(
    "v3",
    api_id=4,
    display_name="DraftV3Net",
    label="Draft V3 (Zero-Scratch)",
    default_config={
        "epochs": 12,
        "batch_size": 1024,
        "lr": 1.5e-3,
        "weight_decay": 2e-2,
        "label_smoothing": 0.0,
        "any_role_prob": 0.20,
        "train_wr": False,
    },
    export_name="v3_model.pth",
    ckpt_dir="data/V3_checkpoints",
    ckpt_prefix="best_v3",
    api_predict=_v3_api_predict,
    uses_wr_ensemble=True,
)
def _build_v3(ctx: ModelContext, **overrides: Any) -> UnifiedModelAdapter:
    static_dim = int(ctx.priors["static_feats"].size(1)) if "static_feats" in ctx.priors else int(overrides.get("static_dim", 31))
    meta_dim = int(ctx.priors["meta_feats"].size(1)) if "meta_feats" in ctx.priors else int(overrides.get("meta_dim", 11))
    model = DraftV3Net(
        num_champions=int(overrides.get("num_champions", ctx.num_champions)),
        static_dim=static_dim,
        meta_dim=meta_dim,
        num_patches=int(overrides.get("num_patches", ctx.num_patches)),
        num_regions=int(overrides.get("num_regions", ctx.num_regions)),
        num_tiers=int(overrides.get("num_tiers", ctx.num_tiers)),
        d_model=int(overrides.get("d_model", 256)),
        n_heads=int(overrides.get("n_heads", 8)),
        num_layers=int(overrides.get("num_layers", 4)),
        ffn_dim=int(overrides.get("ffn_dim", 640)),
        dropout=float(overrides.get("dropout", 0.20)),
        priors=ctx.priors or None,
    )
    return DictModelAdapter(model, ctx.num_champions, ctx.pad_idx)
