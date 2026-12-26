"""Unit tests for the zero-scratch DraftV3 pipeline."""

import os
import torch

from src.ML_models.draft_v3_inference import assign_picks_to_roles, compute_ensemble_winrate, predict_v3
from src.ML_models.draft_v3 import DraftV3Net


def test_draft_v3_shapes_and_antisymmetry():
    C = 173
    m = DraftV3Net(num_champions=C, d_model=64, n_heads=4, num_layers=2, ffn_dim=128)
    m.eval()

    bp = torch.tensor([[1, 2, 3, 173, 173], [10, 11, 12, 13, 14]])
    rp = torch.tensor([[4, 5, 173, 6, 173], [20, 21, 22, 23, 24]])
    bans = torch.full((2, 10), 173, dtype=torch.long)
    ts = torch.tensor([1, 0])
    tr = torch.tensor([3, 5])

    out = m(bp, rp, bans, ts, tr, compute_wr=True, otp_penalty=0.2, wr_boost=0.1)
    assert out["pick_logits"].shape == (2, C)
    assert out["ban_logits"].shape == (2, C)
    assert out["role_logits"].shape == (2, 5)
    assert out["wr_logit"].shape == (2,)

    out_sw = m(rp, bp, bans, 1 - ts, tr, compute_wr=True)
    err = ((out["wr_logit"] - m.wr_side_bias) + (out_sw["wr_logit"] - m.wr_side_bias)).abs().max().item()
    assert err < 1e-5, f"Antisymmetry error too high: {err}"


def test_assign_picks_to_roles_respects_explicit():
    import numpy as np

    C, pad = 173, 173
    p_rc = np.full((C, 5), 0.2, dtype=np.float32)
    p_rc[7, 0] = 0.9  # champ 7 strongly TOP
    p_rc[8, 1] = 0.9  # champ 8 strongly JGL
    slots = assign_picks_to_roles([7, 8], p_rc, C, pad, explicit_roles=[2, None])
    assert slots[2] == 7
    assert slots[1] == 8
    assert slots[0] == pad


def test_v3_inference_and_wr_ensemble_if_present():
    if not (os.path.exists("data/v3/wr_ensemble.pt") and os.path.exists("data/v3/priors_v3.pt")):
        return
    priors = torch.load("data/v3/priors_v3.pt", map_location="cpu", weights_only=False)
    wr_ens = torch.load("data/v3/wr_ensemble.pt", map_location="cpu", weights_only=False)
    m = DraftV3Net(
        num_champions=int(priors["num_champions"]),
        static_dim=priors["static_feats"].size(1),
        meta_dim=priors["meta_feats"].size(1),
        d_model=64,
        n_heads=4,
        num_layers=2,
        ffn_dim=128,
        priors=priors,
    )
    m.eval()
    cl, rl, wl = predict_v3(
        m,
        blue_picks=[1, 2],
        red_picks=[3, 4],
        blue_bans=[5, 6],
        red_bans=[7, 8],
        next_side=1,
        next_phase=1,
        target_role=2,
        blue_pick_roles=[0, 1],
        red_pick_roles=[0, 1],
        wr_ensemble=wr_ens,
    )
    assert cl.shape == (1, 173)
    assert rl.shape == (1, 5)
    assert wl.shape == (1,)

    # Exact antisymmetry of WR ensemble
    b1, _, l1 = compute_ensemble_winrate([1, 2, 3, 4, 5], [6, 7, 8, 9, 10], wr_ens)
    b2, _, l2 = compute_ensemble_winrate([6, 7, 8, 9, 10], [1, 2, 3, 4, 5], wr_ens)
    ic = 0.5 * float(wr_ens["loo_intercept"]) + 0.5 * float(wr_ens["onehot_intercept"])
    assert abs((l1 - ic) + (l2 - ic)) < 1e-5
    assert 0.0 < b1 < 1.0 and 0.0 < b2 < 1.0
