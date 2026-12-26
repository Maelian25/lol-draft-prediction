"""Single plug-and-play model registry shared by training, benchmarking, FastAPI, telemetry, and HF Hub.

Every registered model is a `BaseDraftModel` subclass implementing polymorphic `predict_api`
and `forward_*_batch` methods — zero external adapters or `if/elif` chains needed.

Add any new model architecture in one place:
    @register_model(
        "v4",
        api_id=5,
        display_name="DraftV4Net",
        label="Draft V4",
        default_config={"lr": 1e-3, "epochs": 15},
    )
    def _build_v4(ctx: ModelContext, **overrides) -> BaseDraftModel:
        return MyV4Model(...)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import torch

from src.ML_models.base import BaseDraftModel
from src.ML_models.draft_MLP import DraftMLPModel
from src.ML_models.draft_graph_net import DraftGraphNet
from src.ML_models.draft_oracle_net import DraftOracleNet
from src.ML_models.draft_transformer import DraftTransformer
from src.ML_models.draft_v3 import DraftV3Net


@dataclass
class ModelContext:
    num_champions: int
    pad_idx: int
    num_patches: int = 2
    num_regions: int = 3
    num_tiers: int = 3
    priors: Dict[str, torch.Tensor] = field(default_factory=dict)


@dataclass
class ModelSpec:
    name: str
    builder: Callable[..., BaseDraftModel]
    api_id: Optional[int] = None
    display_name: str = ""
    label: str = ""
    default_config: Dict[str, Any] = field(default_factory=dict)
    export_name: Optional[str] = None
    ckpt_dir: Optional[str] = None
    ckpt_prefix: Optional[str] = None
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
    uses_wr_ensemble: bool = False,
):
    def _decorator(fn: Callable[..., BaseDraftModel]):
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


def build_model(name: str, ctx: ModelContext, **overrides: Any) -> BaseDraftModel:
    model = get_model_spec(name).builder(ctx, **overrides)
    model.configure_training_context(
        cross_counter=ctx.priors.get("cross_counter"),
        team_synergy=ctx.priors.get("team_synergy"),
        pack_slots=bool(overrides.get("pack_slots", False)),
    )
    return model


@register_model(
    "mlp",
    api_id=1,
    display_name="Neural Baseline (MLP)",
    label="Baseline MLP",
    default_config={
        "epochs": 14,
        "batch_size": 512,
        "lr": 5e-4,
        "weight_decay": 2.5e-2,
        "label_smoothing": 0.0,
        "any_role_prob": 0.20,
        "train_wr": True,
    },
    export_name="baseline_mlp_model.pth",
    ckpt_dir="data/MLP_checkpoints",
    ckpt_prefix="mlp",
)
def _build_mlp(ctx: ModelContext, **overrides: Any) -> BaseDraftModel:
    return DraftMLPModel(
        num_champions=ctx.num_champions,
        num_roles=5,
        mode="learnable",
        embed_size=int(overrides.get("embed_size", 128)),
        hidden_dim=int(overrides.get("hidden_dim", 512)),
        num_res_blocks=int(overrides.get("num_res_blocks", 4)),
        dropout=float(overrides.get("dropout", 0.40)),
    )


@register_model(
    "transformer",
    api_id=2,
    display_name="Draft Sequence (Transformer)",
    label="Sequence Transformer",
    default_config={
        "epochs": 14,
        "batch_size": 512,
        "lr": 5e-4,
        "weight_decay": 1.5e-2,
        "label_smoothing": 0.0,
        "any_role_prob": 0.20,
        "train_wr": True,
    },
    export_name="sequence_transformer_model.pth",
    ckpt_dir="data/TRANSFORMER_checkpoints",
    ckpt_prefix="transformer",
)
def _build_transformer(ctx: ModelContext, **overrides: Any) -> BaseDraftModel:
    return DraftTransformer(
        num_champions=ctx.num_champions,
        num_roles=5,
        dim_feedforward=int(overrides.get("dim_feedforward", 768)),
        nhead=int(overrides.get("nhead", 8)),
        d_model=int(overrides.get("d_model", 256)),
        num_layers=int(overrides.get("num_layers", 4)),
        dropout=float(overrides.get("dropout", 0.25)),
    )


@register_model(
    "graphnet",
    api_id=3,
    display_name="Synergy Graph (GraphNet)",
    label="Synergy GraphNet",
    default_config={
        "epochs": 12,
        "batch_size": 512,
        "lr": 8e-4,
        "weight_decay": 2e-2,
        "label_smoothing": 0.0,
        "any_role_prob": 0.20,
        "train_wr": True,
    },
    export_name="synergy_graphnet_model.pth",
    ckpt_dir="data/GRAPHNET_checkpoints",
    ckpt_prefix="best_model",
)
def _build_graphnet(ctx: ModelContext, **overrides: Any) -> BaseDraftModel:
    return DraftGraphNet(
        num_champions=ctx.num_champions,
        num_roles=5,
        static_dim=int(overrides.get("static_dim", 49)),
        d_model=int(overrides.get("d_model", 192)),
        n_heads=int(overrides.get("n_heads", 6)),
        num_layers=int(overrides.get("num_layers", 3)),
        dropout=float(overrides.get("dropout", 0.25)),
    )


@register_model(
    "v3",
    api_id=4,
    display_name="DraftPilot V3 (Pro)",
    label="DraftPilot V3",
    default_config={
        "epochs": 12,
        "batch_size": 1024,
        "lr": 1.5e-3,
        "weight_decay": 2e-2,
        "label_smoothing": 0.0,
        "any_role_prob": 0.20,
        "train_wr": False,
    },
    export_name="draftpilot_v3_model.pth",
    ckpt_dir="data/V3_checkpoints",
    ckpt_prefix="best_v3",
    uses_wr_ensemble=True,
)
def _build_v3(ctx: ModelContext, **overrides: Any) -> BaseDraftModel:
    static_dim = (
        int(ctx.priors["static_feats"].size(1))
        if "static_feats" in ctx.priors
        else int(overrides.get("static_dim", 31))
    )
    meta_dim = (
        int(ctx.priors["meta_feats"].size(1))
        if "meta_feats" in ctx.priors
        else int(overrides.get("meta_dim", 11))
    )
    return DraftV3Net(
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


@register_model(
    "oracle",
    api_id=5,
    display_name="Role Experts (Oracle)",
    label="Role Experts",
    default_config={
        "epochs": 14,
        "batch_size": 2048,
        "lr": 1.5e-3,
        "weight_decay": 2e-2,
        "label_smoothing": 0.0,
        "any_role_prob": 0.20,
        "train_wr": True,
    },
    export_name="oracle_model.pth",
    ckpt_dir="data/ORACLE_checkpoints",
    ckpt_prefix="best_oracle",
)
def _build_oracle(ctx: ModelContext, **overrides: Any) -> BaseDraftModel:
    return DraftOracleNet(
        num_champions=int(overrides.get("num_champions", ctx.num_champions)),
        num_roles=5,
        d_emb=int(overrides.get("d_emb", 160)),
        hidden_dim=int(overrides.get("hidden_dim", 512)),
        num_blocks=int(overrides.get("num_blocks", 4)),
        dropout=float(overrides.get("dropout", 0.25)),
        priors=None,
    )
