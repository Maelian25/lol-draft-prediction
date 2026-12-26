"""Tests for the unified plug-and-play training & benchmarking framework."""

from __future__ import annotations

import os
import tempfile

import torch
import torch.nn as nn

from src.training import (
    BaseDraftModel,
    ModelContext,
    UnifiedTrainer,
    list_models,
    register_model,
)


def _write_synthetic_v3(tmpdir: str, n: int = 32, C: int = 20):
    pad = C
    # Disjoint picks and bans per match, matching real LoL drafts (20 unique champs)
    perms = torch.stack([torch.randperm(C)[:20] for _ in range(n)])
    bp = perms[:, :5]
    rp = perms[:, 5:10]
    bb = perms[:, 10:15]
    rb = perms[:, 15:20]
    is_val = torch.zeros(n, dtype=torch.bool)
    is_val[-8:] = True
    matches = {
        "blue_picks": bp.short(),
        "red_picks": rp.short(),
        "blue_bans": bb.short(),
        "red_bans": rb.short(),
        "region": torch.randint(0, 3, (n,), dtype=torch.uint8),
        "tier": torch.randint(0, 3, (n,), dtype=torch.uint8),
        "patch": torch.randint(0, 2, (n,), dtype=torch.uint8),
        "missing_ban": torch.zeros(n, dtype=torch.uint8),
        "blue_win": torch.randint(0, 2, (n,), dtype=torch.uint8),
        "is_val": is_val,
        "patches": ["16.23", "16.24"],
        "regions": ["EU", "KR", "US"],
        "tiers": ["master", "grandmaster", "challenger"],
        "num_champions": C,
        "pad_idx": pad,
    }
    priors = {
        "num_champions": C,
        "global_blue_wr": 0.5,
        "base_wr": torch.full((C,), 0.5),
        "role_base_wr": torch.full((5, C), 0.5),
        "wr_ci_lower": torch.full((C,), 0.48),
        "role_wr_ci_lower": torch.full((5, C), 0.48),
        "pick_count": torch.full((C,), 50.0),
        "role_pick_count": torch.full((5, C), 10.0),
        "p_pick_given_role": torch.full((5, C), 1.0 / C),
        "p_role_given_champ": torch.full((C, 5), 0.2),
        "p_clean_ban": torch.full((C,), 1.0 / C),
        "p_pick_role_patch": torch.full((2, 5, C), 1.0 / C),
        "p_pick_role_region": torch.full((3, 5, C), 1.0 / C),
        "p_pick_role_tier": torch.full((3, 5, C), 1.0 / C),
        "lane_counter": torch.zeros((5, C, C)),
        "cross_counter": torch.zeros((C, C)),
        "team_synergy": torch.zeros((C, C)),
        "role_pair_synergy": torch.zeros((10, C, C)),
        "static_feats": torch.randn((C, 31)),
        "meta_feats": torch.randn((C, 11)),
    }
    mp = os.path.join(tmpdir, "matches.pt")
    pp = os.path.join(tmpdir, "priors.pt")
    torch.save(matches, mp)
    torch.save(priors, pp)
    return mp, pp


def test_all_four_registered_models_train_and_eval_in_unified_trainer():
    assert {"mlp", "transformer", "graphnet", "v3"}.issubset(set(list_models()))

    overrides_map = {
        "mlp": {"embed_size": 16, "hidden_dim": 32, "num_res_blocks": 1, "dropout": 0.1},
        "transformer": {"d_model": 32, "nhead": 4, "dim_feedforward": 64, "num_layers": 1, "dropout": 0.1},
        "graphnet": {"d_model": 32, "n_heads": 4, "num_layers": 1, "static_dim": 49, "dropout": 0.1},
        "v3": {"d_model": 32, "n_heads": 4, "num_layers": 1, "ffn_dim": 64, "dropout": 0.1},
    }

    with tempfile.TemporaryDirectory() as tmp:
        mp, pp = _write_synthetic_v3(tmp)
        for key, ov in overrides_map.items():
            trainer = UnifiedTrainer(
                key,
                matches_path=mp,
                priors_path=pp,
                epochs=1,
                batch_size=8,
                train_wr=True,
                device="cpu",
                out_dir=os.path.join(tmp, key),
                tensorboard=False,
                model_overrides=ov,
            )
            res = trainer.train()
            assert 0.0 <= res["best_metrics"]["role_pick_top10"] <= 1.0
            assert 0.0 <= res["best_metrics"]["clean_ban_top10"] <= 1.0
            assert 0.0 <= res["best_metrics"]["wr_full_acc"] <= 1.0
            # Verify unwrapped raw_model state_dict saved cleanly (no "raw_model." prefix)
            ck = torch.load(os.path.join(tmp, key, f"{trainer.spec.ckpt_prefix}.pth"), weights_only=False)
            assert not any(k.startswith("raw_model.") for k in ck["model_state_dict"].keys())


def test_plug_in_custom_model_registration():
    class TinyDraftNet(BaseDraftModel):
        def __init__(self, num_champions: int):
            super().__init__()
            self.num_champions = num_champions
            self.pad_idx = num_champions
            self.emb = nn.Embedding(num_champions + 1, 16, padding_idx=num_champions)
            self.pick = nn.Linear(16, num_champions)
            self.ban = nn.Linear(16, num_champions)
            self.role = nn.Linear(16, 5)
            self.wr = nn.Linear(16, 1)

        def _encode(self, batch):
            return self.emb(torch.cat([batch["blue_by_role"], batch["red_by_role"]], dim=1)).mean(dim=1)

        def forward_pick_batch(self, batch):
            h = self._encode(batch)
            return self.pick(h), self.role(h)

        def forward_ban_batch(self, batch):
            return self.ban(self._encode(batch))

        def forward_wr_batch(self, batch):
            return self.wr(self._encode(batch)).squeeze(-1)

        def predict_api(self, tensors, **kwargs):
            h = self.emb(torch.cat([tensors["bp"], tensors["rp"]], dim=1)).mean(dim=1)
            return self.pick(h), self.role(h), self.wr(h).squeeze(-1)

    @register_model("_test_tiny_draft", default_config={"epochs": 1, "batch_size": 8, "train_wr": True})
    def _build_tiny(ctx: ModelContext, **overrides):
        return TinyDraftNet(ctx.num_champions)

    with tempfile.TemporaryDirectory() as tmp:
        mp, pp = _write_synthetic_v3(tmp)
        trainer = UnifiedTrainer(
            "_test_tiny_draft",
            matches_path=mp,
            priors_path=pp,
            device="cpu",
            out_dir=tmp,
            tensorboard=False,
        )
        res = trainer.train()
        assert "role_pick_top10" in res["best_metrics"]
