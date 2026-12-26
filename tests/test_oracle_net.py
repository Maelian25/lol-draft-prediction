"""Unit tests for DraftOracleNet factorization, role experts, masking, and WR antisymmetry."""

import torch

from src.ML_models.draft_oracle_net import DraftOracleNet


def _make_model(num_champs: int = 20) -> DraftOracleNet:
    torch.manual_seed(7)
    m = DraftOracleNet(num_champions=num_champs, num_roles=5, d_emb=32, hidden_dim=64, num_blocks=2, dropout=0.1)
    with torch.no_grad():
        rp = torch.full((5, num_champs), -3.0)
        for r in range(5):
            rp[r, r * 4 : (r + 1) * 4] = 0.0
        m.role_champ_logp.copy_(rp)
        m.champ_reliability.fill_(0.5)
        m.champ_reliability[0] = 0.95
        m.champ_reliability[1] = 0.10
    return m


def test_oracle_factorization_masking_and_role_experts():
    num_champs = 20
    pad = num_champs
    m = _make_model(num_champs)
    m.eval()

    bp = torch.tensor([[0, pad, pad, pad, pad]], dtype=torch.long)
    rp = torch.tensor([[5, pad, pad, pad, pad]], dtype=torch.long)
    bb = torch.tensor([[10, 11, 12, pad, pad]], dtype=torch.long)
    rb = torch.tensor([[13, 14, 15, pad, pad]], dtype=torch.long)
    b_roles = torch.tensor([[0, 1, 1, 1, 1]], dtype=torch.long)
    r_roles = torch.tensor([[1, 0, 1, 1, 1]], dtype=torch.long)
    avail = torch.ones((1, num_champs + 1), dtype=torch.long)
    avail[0, pad] = 0
    for cid in [0, 5, 10, 11, 12, 13, 14, 15]:
        avail[0, cid] = 0

    with torch.no_grad():
        c_marg, r_log, w1 = m(
            None, bp, rp, bb, rb, avail, b_roles, r_roles,
            torch.tensor([8]), torch.tensor([1]), torch.tensor([1]),
        )
        c_jg, _, _ = m(
            None, bp, rp, bb, rb, avail, b_roles, r_roles,
            torch.tensor([8]), torch.tensor([1]), torch.tensor([1]),
            target_role=torch.tensor([1]),
        )
        c_api, r_api, w_api = m.predict_api(
            {
                "bp": bp, "rp": rp, "bb": bb, "rb": rb,
                "champ_availability": avail,
                "blue_roles_available": b_roles,
                "red_roles_available": r_roles,
                "step": torch.tensor([8]),
                "next_side": torch.tensor([[1]]),
                "next_phase": torch.tensor([1]),
            },
            target_role=1,
            otp_penalty=0.18,
        )
        _, _, w2 = m(
            None, rp, bp, rb, bb, avail, r_roles, b_roles,
            torch.tensor([8]), torch.tensor([0]), torch.tensor([1]),
        )

    assert c_marg.shape == (1, num_champs + 1)
    assert c_jg.shape == (1, num_champs + 1)
    assert c_api.shape == (1, num_champs + 1)
    assert r_log.shape == (1, 5) and r_api.shape == (1, 5)
    assert not torch.isnan(c_marg).any() and not torch.isnan(c_jg).any()
    assert not torch.isnan(c_api).any() and not torch.isnan(w_api).any()
    assert c_marg[0, 0] < -1e8 and c_marg[0, pad] < -1e8
    assert r_log[0, 0] < -1e8
    assert c_jg[0, 4] > c_jg[0, 16]
    assert abs(float(((w1 + w2) - 2 * m.blue_side_bias).item())) < 1e-5
