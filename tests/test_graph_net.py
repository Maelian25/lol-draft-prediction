"""Unit tests for DraftGraphNet architecture, masking, antisymmetry, and anti-OTP scoring."""

import torch

from src.ML_models.draft_graph_net import DraftGraphNet


def _make_dummy_model(num_champions: int = 20) -> DraftGraphNet:
    torch.manual_seed(0)
    syn = torch.randn(num_champions + 1, num_champions + 1) * 0.05
    syn = 0.5 * (syn + syn.T)
    syn.fill_diagonal_(0.0)
    syn[-1, :] = 0.0
    syn[:, -1] = 0.0

    cnt = torch.randn(num_champions + 1, num_champions + 1) * 0.05
    cnt = 0.5 * (cnt - cnt.T)
    cnt.fill_diagonal_(0.0)
    cnt[-1, :] = 0.0
    cnt[:, -1] = 0.0

    role_prior = torch.softmax(torch.randn(num_champions + 1, 5), dim=-1)
    meta_prior = torch.zeros(num_champions + 1, 4)
    # Give champ 0 high reliability (0.95) and champ 1 low reliability (0.10, OTP)
    meta_prior[:num_champions, 3] = 0.5
    meta_prior[0, 3] = 0.95
    meta_prior[1, 3] = 0.10

    static_features = torch.randn(num_champions + 1, 49)
    static_features[-1] = 0.0

    return DraftGraphNet(
        num_champions=num_champions,
        num_roles=5,
        static_dim=49,
        d_model=48,
        n_heads=4,
        num_layers=2,
        dropout=0.1,
        static_features=static_features,
        synergy_matrix=syn,
        counter_matrix=cnt,
        role_prior=role_prior,
        meta_prior=meta_prior,
    )


def test_draft_graph_net_shapes_masking_and_antisymmetry():
    num_champs = 20
    pad = num_champs
    model = _make_dummy_model(num_champs)
    model.eval()

    bp = torch.tensor([[2, 3, pad, pad, pad], [4, 5, 6, pad, pad]], dtype=torch.long)
    rp = torch.tensor([[7, 8, pad, pad, pad], [9, 10, 11, pad, pad]], dtype=torch.long)
    bb = torch.tensor([[12, 13, 14, pad, pad], [12, 13, 14, 15, pad]], dtype=torch.long)
    rb = torch.tensor([[16, 17, 18, pad, pad], [16, 17, 18, 19, pad]], dtype=torch.long)
    b_roles = torch.tensor([[0, 0, 1, 1, 1], [0, 0, 0, 1, 1]], dtype=torch.long)
    r_roles = torch.tensor([[1, 0, 0, 1, 1], [1, 0, 0, 0, 1]], dtype=torch.long)

    avail = torch.ones((2, num_champs + 1), dtype=torch.long)
    avail[:, pad] = 0
    for row in range(2):
        for lst in (bp, rp, bb, rb):
            for cid in lst[row].tolist():
                if cid < num_champs:
                    avail[row, cid] = 0

    step = torch.tensor([10, 17], dtype=torch.long)
    side = torch.tensor([1, 0], dtype=torch.long)
    phase = torch.tensor([1, 1], dtype=torch.long)

    with torch.no_grad():
        c1, r1, w1 = model(None, bp, rp, bb, rb, avail, b_roles, r_roles, step, side, phase)
        c2, r2, w2 = model(None, rp, bp, rb, bb, avail, r_roles, b_roles, step, 1 - side, phase)

    assert c1.shape == (2, num_champs + 1)
    assert r1.shape == (2, 5)
    assert w1.shape == (2, 1)
    assert not torch.isnan(c1).any()
    assert not torch.isnan(r1).any()
    assert not torch.isnan(w1).any()

    # PAD & used champions must be masked out
    assert (c1[:, pad] < -1e8).all()
    assert c1[0, 2] < -1e8

    # Taken roles must be masked out
    assert r1[0, 0] < -1e8 and r1[0, 1] < -1e8
    assert r1[0, 2] > -1e8

    # Exact winrate antisymmetry around blue_side_bias
    asym_err = float(((w1 + w2) - 2.0 * model.blue_side_bias).abs().max().item())
    assert asym_err < 1e-5


def test_draft_graph_net_otp_penalty_reduces_low_reliability_logit():
    num_champs = 20
    pad = num_champs
    model = _make_dummy_model(num_champs)
    model.eval()

    bp = torch.full((1, 5), pad, dtype=torch.long)
    rp = torch.full((1, 5), pad, dtype=torch.long)
    bb = torch.full((1, 5), pad, dtype=torch.long)
    rb = torch.full((1, 5), pad, dtype=torch.long)
    roles = torch.ones((1, 5), dtype=torch.long)
    avail = torch.ones((1, num_champs + 1), dtype=torch.long)
    avail[:, pad] = 0

    with torch.no_grad():
        c_raw, _, _ = model(
            None, bp, rp, bb, rb, avail, roles, roles,
            torch.tensor([6]), torch.tensor([1]), torch.tensor([1]),
            otp_penalty=0.0,
        )
        c_pen, _, _ = model(
            None, bp, rp, bb, rb, avail, roles, roles,
            torch.tensor([6]), torch.tensor([1]), torch.tensor([1]),
            otp_penalty=0.5,
        )

    # Low-reliability champ 1 (0.10) gets penalized much more than high-reliability champ 0 (0.95)
    delta_high = float((c_pen[0, 0] - c_raw[0, 0]).item())
    delta_low = float((c_pen[0, 1] - c_raw[0, 1]).item())
    assert delta_low < delta_high - 0.8
