"""Tests for shared training primitives, match-level split isolation, and checkpoint roundtrip."""

import os

import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit

from app.backend.service import load_state_dict, postprocess_output, preprocess_input
from src.ML_models.draft_MLP import DraftMLPModel
from src.ML_models.draft_transformer import DraftTransformer
from src.training import ModelContext, MultiTaskLossWrapper, UnifiedTrainer, build_model, expand_mask
from src.utils.champions_helper import get_num_champions
from tests.test_unified_trainer import _write_synthetic_v3


def test_models_backward_and_multitask_loss_cpu():
    """Verify DraftMLPModel, DraftTransformer, and MultiTaskLossWrapper train step on CPU."""
    num_champs = get_num_champions()
    batch = 4
    X = torch.randn(batch, 10)
    bp = torch.randint(0, num_champs + 1, (batch, 5))
    rp = torch.randint(0, num_champs + 1, (batch, 5))
    bb = torch.randint(0, num_champs + 1, (batch, 5))
    rb = torch.randint(0, num_champs + 1, (batch, 5))
    champ_mask = expand_mask(torch.ones(batch, num_champs, dtype=torch.long))
    b_role_mask = torch.ones(batch, 5, dtype=torch.long)
    r_role_mask = torch.ones(batch, 5, dtype=torch.long)
    step = torch.tensor([2, 7, 13, 18], dtype=torch.long)
    side = torch.tensor([[1], [0], [1], [0]], dtype=torch.long)
    phase = torch.tensor([0, 1, 0, 1], dtype=torch.long)

    y_champ = torch.randint(0, num_champs, (batch,))
    y_role = torch.randint(0, 5, (batch,))
    y_wr = torch.tensor([1.0, 0.0, 1.0, 0.0])

    loss_c_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.05)
    loss_r_fn = torch.nn.CrossEntropyLoss()
    loss_w_fn = torch.nn.BCEWithLogitsLoss(reduction="none")
    mtl = MultiTaskLossWrapper([-0.8, 0.0, 0.5], requires_grad=True)

    for model in (
        DraftMLPModel(num_champions=num_champs, num_roles=5, mode="learnable"),
        DraftTransformer(num_champions=num_champs, num_roles=5),
    ):
        champ_logits, role_logits, wr_logits = model(
            X, bp, rp, bb, rb, champ_mask, b_role_mask, r_role_mask, step, side, phase
        )
        loss_c = loss_c_fn(champ_logits, y_champ)
        mask = (phase == 1) & (step >= 6)
        loss_r = loss_r_fn(role_logits[mask], y_role[mask])
        raw_wr = loss_w_fn(wr_logits[mask].squeeze(-1), y_wr[mask])
        weights = (step[mask].float() / 19.0).clamp(min=0.25)
        loss_w = (raw_wr * weights).mean()
        total_loss = mtl(loss_c, loss_r, loss_w)
        total_loss.backward()
        assert torch.isfinite(total_loss).item()


def test_group_shuffle_split_prevents_match_leakage():
    """Verify all 20 steps of the same match_id stay in either train or val."""
    match_ids = [f"EUW1_{m}" for m in range(10) for _ in range(20)]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    idx_train, idx_val = next(splitter.split(np.arange(len(match_ids)), groups=match_ids))
    train_matches = {match_ids[i] for i in idx_train}
    val_matches = {match_ids[i] for i in idx_val}
    assert train_matches.isdisjoint(val_matches)


def test_end_to_end_synthetic_training_and_reload(tmp_path):
    """Run UnifiedTrainer train+val+save+reload and execute polymorphic predict_api()."""
    num_champs = get_num_champions()
    mp, pp = _write_synthetic_v3(str(tmp_path), n=32, C=num_champs)

    class DummyState:
        current_blue_picks = ["59", "61"]
        current_blue_bans = ["134", "141", "64"]
        current_red_picks = ["112"]
        current_red_bans = ["78", "236", "526"]
        blue_roles_available = [1, 0, 0, 1, 1]
        red_roles_available = [1, 1, 0, 1, 1]
        step = 9
        next_phase = 1
        next_side = 1

    for key, overrides in (
        ("mlp", {"hidden_dim": 64, "num_res_blocks": 1, "embed_size": 16}),
        ("transformer", {"d_model": 32, "nhead": 4, "dim_feedforward": 64, "num_layers": 1}),
    ):
        save_dir = tmp_path / f"{key}_ckpt"
        trainer = UnifiedTrainer(
            key,
            matches_path=mp,
            priors_path=pp,
            epochs=1,
            batch_size=8,
            train_wr=True,
            device="cpu",
            out_dir=str(save_dir),
            tensorboard=False,
            model_overrides=overrides,
        )
        trainer.train()

        pth_files = [f for f in os.listdir(save_dir) if f.endswith(".pth")]
        assert len(pth_files) == 1

        ctx = ModelContext(num_champions=num_champs, pad_idx=num_champs)
        fresh_model = build_model(key, ctx, **overrides)
        assert load_state_dict(fresh_model, str(save_dir / pth_files[0]), device="cpu")
        fresh_model.eval()

        tensors, id2idx = preprocess_input(DummyState(), device="cpu")
        c_logits, r_logits, w_logits = fresh_model.predict_api(tensors)
        res = postprocess_output(c_logits, r_logits, w_logits, id2idx, weights_loaded=True, next_side=1)
        assert len(res["top_champions"]) == 10
        assert 0.0 <= res["blue_winrate"] <= 1.0
