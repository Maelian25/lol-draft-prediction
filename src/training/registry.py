"""Plug-and-play model registry for UnifiedTrainer.

Add any new model architecture in ~10 lines:
    @register_model("v4", default_config={"lr": 1e-3, "epochs": 15, ...})
    def build_v4(ctx: ModelContext, **overrides) -> UnifiedModelAdapter:
        model = MyNewModel(...)
        return DictModelAdapter(model, ctx.num_champions, ctx.pad_idx)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import torch

from src.ML_models.draft_MLP import DraftMLPModel
from src.ML_models.draft_graph_net import DraftGraphNet
from src.ML_models.draft_transformer import DraftTransformer
from src.training.adapters import DictModelAdapter, LegacyModelAdapter, UnifiedModelAdapter
from src.v3.model import DraftV3Net


@dataclass
class ModelContext:
    num_champions: int
    pad_idx: int
    num_patches: int
    num_regions: int
    num_tiers: int
    priors: Dict[str, torch.Tensor]


@dataclass
class ModelSpec:
    name: str
    builder: Callable[..., UnifiedModelAdapter]
    default_config: Dict[str, Any] = field(default_factory=dict)
    export_name: Optional[str] = None
    ckpt_dir: Optional[str] = None
    ckpt_prefix: Optional[str] = None


_REGISTRY: Dict[str, ModelSpec] = {}


def register_model(
    name: str,
    *,
    default_config: Optional[Dict[str, Any]] = None,
    export_name: Optional[str] = None,
    ckpt_dir: Optional[str] = None,
    ckpt_prefix: Optional[str] = None,
):
    def _decorator(fn: Callable[..., UnifiedModelAdapter]):
        key = name.lower().strip()
        _REGISTRY[key] = ModelSpec(
            name=key,
            builder=fn,
            default_config=dict(default_config or {}),
            export_name=export_name or f"{key}_model.pth",
            ckpt_dir=ckpt_dir or f"data/{key.upper()}_checkpoints",
            ckpt_prefix=ckpt_prefix or f"best_{key}",
        )
        return fn

    return _decorator


def list_models() -> List[str]:
    return sorted(_REGISTRY.keys())


def get_model_spec(name: str) -> ModelSpec:
    key = name.lower().strip()
    if key not in _REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Registered: {list_models()}")
    return _REGISTRY[key]


def build_model(name: str, ctx: ModelContext, **overrides: Any) -> UnifiedModelAdapter:
    return get_model_spec(name).builder(ctx, **overrides)


@register_model(
    "v3",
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
)
def _build_v3(ctx: ModelContext, **overrides: Any) -> UnifiedModelAdapter:
    model = DraftV3Net(
        num_champions=ctx.num_champions,
        static_dim=int(ctx.priors["static_feats"].size(1)),
        meta_dim=int(ctx.priors["meta_feats"].size(1)),
        num_patches=ctx.num_patches,
        num_regions=ctx.num_regions,
        num_tiers=ctx.num_tiers,
        d_model=int(overrides.get("d_model", 256)),
        n_heads=int(overrides.get("n_heads", 8)),
        num_layers=int(overrides.get("num_layers", 4)),
        ffn_dim=int(overrides.get("ffn_dim", 640)),
        dropout=float(overrides.get("dropout", 0.20)),
        priors=ctx.priors,
    )
    return DictModelAdapter(model, ctx.num_champions, ctx.pad_idx)


@register_model(
    "graphnet",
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
    "transformer",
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
    "mlp",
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
