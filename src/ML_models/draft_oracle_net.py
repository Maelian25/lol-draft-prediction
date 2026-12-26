"""DraftOracleNet — Factorized Role-Expert & Co-Occurrence PMI Network.

Architecture highlights:
1. Explicitly factorizes champion selection by the Law of Total Probability:
      P(c | draft) = sum_{r=0..4} P(r | draft) * P(c | draft, role=r)
   Role-conditioned queries (`target_role=r`) directly invoke the specialized
   lane expert `P(c | draft, role=r)`.
2. Injects leak-free Empirical-Bayes pairwise signals into candidate logits:
   - Ally pick PMI + Enemy pick PMI + Ban->Pick PMI + Ban->Ban PMI
   - Ally Synergy winrate delta + Antisymmetric Counter winrate delta
   - Per-role log P(champ | role) prior + anti-OTP reliability penalty
3. Fast Residual Set Encoder with strictly antisymmetric calibrated Winrate Head.

All priors are stored as registered buffers — checkpoints are 100% self-contained.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.ML_models.base import LegacyTupleDraftModel


class ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class DraftOracleNet(LegacyTupleDraftModel):
    """Factorized Role-Expert & PMI Co-Occurrence Draft Recommendation Network."""

    needs_x_static: bool = False

    def __init__(
        self,
        num_champions: int = 173,
        num_roles: int = 5,
        d_emb: int = 160,
        hidden_dim: int = 512,
        num_blocks: int = 4,
        dropout: float = 0.25,
        priors: Optional[Any] = None,
    ):
        super().__init__()
        self.num_champions = num_champions
        self.num_roles = num_roles
        self.pad_idx = num_champions
        self.d_emb = d_emb
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.dropout_rate = dropout

        c1 = num_champions + 1
        self.register_buffer(
            "role_champ_logp",
            priors.role_champ_logp.clone() if priors is not None else torch.zeros(num_roles, num_champions),
        )
        self.register_buffer(
            "champ_role_prob",
            priors.champ_role_prob.clone() if priors is not None else torch.full((c1, num_roles), 0.2),
        )
        self.register_buffer(
            "pick_logp",
            priors.pick_logp.clone() if priors is not None else torch.zeros(num_champions),
        )
        self.register_buffer(
            "ban_logp",
            priors.ban_logp.clone() if priors is not None else torch.zeros(num_champions),
        )
        self.register_buffer(
            "ally_pmi",
            priors.ally_pmi.clone() if priors is not None else torch.zeros(c1, num_champions),
        )
        self.register_buffer(
            "enemy_pmi",
            priors.enemy_pmi.clone() if priors is not None else torch.zeros(c1, num_champions),
        )
        self.register_buffer(
            "ban_pick_pmi",
            priors.ban_pick_pmi.clone() if priors is not None else torch.zeros(c1, num_champions),
        )
        self.register_buffer(
            "ban_ban_pmi",
            priors.ban_ban_pmi.clone() if priors is not None else torch.zeros(c1, num_champions),
        )
        self.register_buffer(
            "synergy_eb",
            priors.synergy_eb.clone() if priors is not None else torch.zeros(c1, c1),
        )
        self.register_buffer(
            "counter_eb",
            priors.counter_eb.clone() if priors is not None else torch.zeros(c1, c1),
        )
        self.register_buffer(
            "champ_eb_wr",
            priors.champ_eb_wr.clone() if priors is not None else torch.zeros(c1),
        )
        self.register_buffer(
            "champ_reliability",
            priors.champ_reliability.clone() if priors is not None else torch.ones(num_champions),
        )
        self.register_buffer(
            "step_role_logp",
            priors.step_role_logp.clone() if priors is not None else torch.zeros(20, num_roles),
        )

        # Shared champion embedding (also used as candidate prototype matrix)
        self.champ_emb = nn.Embedding(c1, d_emb, padding_idx=self.pad_idx)
        self.step_emb = nn.Embedding(20, 24)
        self.side_emb = nn.Embedding(2, 12)
        self.phase_emb = nn.Embedding(2, 12)

        # Perspective-invariant set summary: [ally_sum, enemy_sum, ally_ban_sum, enemy_ban_sum, diff, step, side, phase, roles(10)]
        in_dim = d_emb * 5 + 24 + 12 + 12 + 10
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList([ResBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)

        # Role predictor (conditioned on draft context + step prior + open-role mask)
        self.role_head = nn.Linear(hidden_dim, num_roles)
        self.role_prior_weight = nn.Parameter(torch.tensor(1.0))

        # 5 Role-Expert query projections -> dot-product with candidate embeddings
        self.role_queries = nn.Linear(hidden_dim, num_roles * d_emb)
        # Ban query projection
        self.ban_query = nn.Linear(hidden_dim, d_emb)

        # Learned global + per-role bias & PMI/EB signal weights
        self.role_champ_bias = nn.Parameter(torch.zeros(num_roles, num_champions))
        self.ban_champ_bias = nn.Parameter(torch.zeros(num_champions))

        self.w_role_prior = nn.Parameter(torch.tensor(1.0))
        self.w_pick_ally_pmi = nn.Parameter(torch.tensor(0.8))
        self.w_pick_enemy_pmi = nn.Parameter(torch.tensor(0.6))
        self.w_pick_bp_pmi = nn.Parameter(torch.tensor(0.3))
        self.w_pick_syn = nn.Parameter(torch.tensor(2.5))
        self.w_pick_cnt = nn.Parameter(torch.tensor(2.5))

        self.w_ban_prior = nn.Parameter(torch.tensor(1.0))
        self.w_ban_bb_pmi = nn.Parameter(torch.tensor(0.5))
        self.w_ban_bp_pmi = nn.Parameter(torch.tensor(0.5))
        self.w_ban_threat = nn.Parameter(torch.tensor(2.0))

        # Strictly antisymmetric calibrated Winrate Head: [b_syn - r_syn, br_cnt, b_wr - r_wr]
        self.wr_stats_weight = nn.Parameter(torch.tensor([13.0, 11.2, 0.0]))
        self.blue_side_bias = nn.Parameter(torch.tensor(-0.064))

    def _pool_sum(self, picks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mask = (picks != self.pad_idx).float()
        emb = self.champ_emb(picks) * mask.unsqueeze(-1)
        denom = mask.sum(dim=1, keepdim=True).clamp(min=1.0).sqrt()
        return emb.sum(dim=1) / denom, mask

    def _weighted_embed_mean(
        self, ids: torch.Tensor, mask: torch.Tensor, mat: torch.Tensor, negate: bool = False
    ) -> torch.Tensor:
        vals = F.embedding(ids, mat)  # (B, 5, C)
        if negate:
            vals = -vals
        return (vals * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1.0)

    def _compute_wr_logits(self, bp: torch.Tensor, rp: torch.Tensor) -> torch.Tensor:
        b_v = (bp != self.pad_idx).float()
        r_v = (rp != self.pad_idx).float()
        stride = self.pad_idx + 1
        eye5 = torch.eye(5, device=bp.device).unsqueeze(0)

        def _pair_sum(mat: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            flat_idx = (a.unsqueeze(2) * stride + b.unsqueeze(1)).reshape(-1)
            return mat.reshape(-1).index_select(0, flat_idx).view(a.size(0), 5, 5)

        b_pm = b_v.unsqueeze(2) * b_v.unsqueeze(1) * (1.0 - eye5)
        b_syn = (_pair_sum(self.synergy_eb, bp, bp) * b_pm).sum(dim=(1, 2)) / b_pm.sum(dim=(1, 2)).clamp(min=1.0)

        r_pm = r_v.unsqueeze(2) * r_v.unsqueeze(1) * (1.0 - eye5)
        r_syn = (_pair_sum(self.synergy_eb, rp, rp) * r_pm).sum(dim=(1, 2)) / r_pm.sum(dim=(1, 2)).clamp(min=1.0)

        br_pm = b_v.unsqueeze(2) * r_v.unsqueeze(1)
        br_cnt = (_pair_sum(self.counter_eb, bp, rp) * br_pm).sum(dim=(1, 2)) / br_pm.sum(dim=(1, 2)).clamp(min=1.0)

        b_wr = (F.embedding(bp, self.champ_eb_wr.unsqueeze(-1)).squeeze(-1) * b_v).sum(dim=1) / b_v.sum(dim=1).clamp(min=1.0)
        r_wr = (F.embedding(rp, self.champ_eb_wr.unsqueeze(-1)).squeeze(-1) * r_v).sum(dim=1) / r_v.sum(dim=1).clamp(min=1.0)

        feats = torch.stack([b_syn - r_syn, br_cnt, b_wr - r_wr], dim=-1)
        return torch.matmul(feats, self.wr_stats_weight).unsqueeze(-1) + self.blue_side_bias

    def forward_role_experts(
        self,
        bp: torch.Tensor,
        rp: torch.Tensor,
        bb: torch.Tensor,
        rb: torch.Tensor,
        champ_availability: Optional[torch.Tensor],
        blue_roles_available: torch.Tensor,
        red_roles_available: torch.Tensor,
        step: torch.Tensor,
        next_side: torch.Tensor,
        next_phase: torch.Tensor,
        otp_penalty: float = 0.0,
    ):
        """Return (pick_logits_by_role (B,5,C), ban_logits (B,C), role_logits (B,5), wr_logits (B,1))."""
        side_1d = next_side.view(-1).long()
        phase_1d = next_phase.view(-1).long()
        step_1d = step.view(-1).long().clamp(0, 19)
        is_blue = (side_1d == 1).unsqueeze(-1)

        ally_p = torch.where(is_blue, bp, rp).long()
        enemy_p = torch.where(is_blue, rp, bp).long()
        ally_b = torch.where(is_blue, bb, rb).long()
        enemy_b = torch.where(is_blue, rb, bb).long()
        ally_roles = torch.where(is_blue, blue_roles_available, red_roles_available).float()
        enemy_roles = torch.where(is_blue, red_roles_available, blue_roles_available).float()

        z_a, m_a = self._pool_sum(ally_p)
        z_e, m_e = self._pool_sum(enemy_p)
        z_ab, m_ab = self._pool_sum(ally_b)
        z_eb, m_eb = self._pool_sum(enemy_b)

        all_bans = torch.cat([ally_b, enemy_b], dim=1)
        all_bans_m = torch.cat([m_ab, m_eb], dim=1)

        x = torch.cat(
            [
                z_a,
                z_e,
                z_a - z_e,
                z_ab,
                z_eb,
                self.step_emb(step_1d),
                self.side_emb(side_1d),
                self.phase_emb(phase_1d),
                ally_roles,
                enemy_roles,
            ],
            dim=-1,
        )
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)

        # 1. Role logits (masked to open roles)
        raw_role = self.role_head(h) + self.role_prior_weight * self.step_role_logp[step_1d]
        open_mask = ally_roles > 0.5
        has_open = open_mask.any(dim=-1, keepdim=True)
        safe_role_mask = torch.where(has_open, open_mask, torch.ones_like(open_mask))
        role_logits = raw_role.masked_fill(~safe_role_mask, -1e9)

        # 2. Shared pairwise PMI + Empirical-Bayes candidate scores
        ally_pmi_s = self._weighted_embed_mean(ally_p, m_a, self.ally_pmi)
        enemy_pmi_s = self._weighted_embed_mean(enemy_p, m_e, self.enemy_pmi)
        bp_pmi_s = self._weighted_embed_mean(all_bans, all_bans_m, self.ban_pick_pmi)
        syn_s = self._weighted_embed_mean(ally_p, m_a, self.synergy_eb[:, : self.num_champions])
        cnt_s = self._weighted_embed_mean(enemy_p, m_e, self.counter_eb[:, : self.num_champions], negate=True)

        shared_pick_signal = (
            self.w_pick_ally_pmi * ally_pmi_s
            + self.w_pick_enemy_pmi * enemy_pmi_s
            + self.w_pick_bp_pmi * bp_pmi_s
            + self.w_pick_syn * syn_s
            + self.w_pick_cnt * cnt_s
        )  # (B, C)

        # 3. 5 Role-Expert pick logits: (B, 5, C)
        cand_emb = self.champ_emb.weight[: self.num_champions]  # (C, d_emb)
        q_roles = self.role_queries(h).view(-1, self.num_roles, self.d_emb)  # (B, 5, d_emb)
        role_proto = torch.matmul(q_roles, cand_emb.T) * (self.d_emb ** -0.5)  # (B, 5, C)

        pick_logits_by_role = (
            role_proto
            + self.w_role_prior * self.role_champ_logp.unsqueeze(0)
            + self.role_champ_bias.unsqueeze(0)
            + shared_pick_signal.unsqueeze(1)
        )

        # 4. Ban logits: (B, C)
        q_ban = self.ban_query(h)
        ban_proto = torch.matmul(q_ban, cand_emb.T) * (self.d_emb ** -0.5)
        bb_pmi_s = self._weighted_embed_mean(all_bans, all_bans_m, self.ban_ban_pmi)
        ban_ally_pmi = self._weighted_embed_mean(ally_p, m_a, self.ban_pick_pmi)
        ban_threat_s = self._weighted_embed_mean(ally_p, m_a, self.counter_eb[:, : self.num_champions], negate=True)

        ban_logits = (
            ban_proto
            + self.w_ban_prior * self.ban_logp.unsqueeze(0)
            + self.ban_champ_bias.unsqueeze(0)
            + self.w_ban_bb_pmi * bb_pmi_s
            + self.w_ban_bp_pmi * ban_ally_pmi
            + self.w_ban_threat * ban_threat_s
        )

        if otp_penalty > 0.0:
            pen = otp_penalty * torch.log(self.champ_reliability.clamp(min=0.05))
            pick_logits_by_role = pick_logits_by_role + pen.view(1, 1, -1)

        if champ_availability is not None:
            avail_c = champ_availability[:, : self.num_champions] > 0.5
            pick_logits_by_role = pick_logits_by_role.masked_fill(~avail_c.unsqueeze(1), -1e9)
            ban_logits = ban_logits.masked_fill(~avail_c, -1e9)

        wr_logits = self._compute_wr_logits(bp.long(), rp.long())
        return pick_logits_by_role, ban_logits, role_logits, wr_logits

    def forward(
        self,
        X: Optional[torch.Tensor],
        bp: torch.Tensor,
        rp: torch.Tensor,
        bb: torch.Tensor,
        rb: torch.Tensor,
        champ_availability: torch.Tensor,
        blue_roles_available: torch.Tensor,
        red_roles_available: torch.Tensor,
        step: torch.Tensor,
        next_side: torch.Tensor,
        next_phase: torch.Tensor,
        target_role: Optional[torch.Tensor] = None,
        otp_penalty: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact Law-of-Total-Probability mixture (or exact role expert when target_role is given)."""
        pick_by_role, ban_logits, role_logits, wr_logits = self.forward_role_experts(
            bp,
            rp,
            bb,
            rb,
            champ_availability,
            blue_roles_available,
            red_roles_available,
            step,
            next_side,
            next_phase,
            otp_penalty=otp_penalty,
        )

        bsz = bp.size(0)
        device = bp.device
        phase_1d = next_phase.view(-1).long()

        if target_role is not None:
            r_idx = target_role.view(-1).long().clamp(0, self.num_roles - 1)
            pick_logits_c = pick_by_role[torch.arange(bsz, device=device), r_idx]
        else:
            role_logp = F.log_softmax(role_logits, dim=-1)  # (B, 5)
            champ_logp_r = F.log_softmax(pick_by_role, dim=-1)  # (B, 5, C)
            pick_logits_c = torch.logsumexp(role_logp.unsqueeze(-1) + champ_logp_r, dim=1)

        is_pick = (phase_1d == 1).unsqueeze(-1)
        champ_logits_c = torch.where(is_pick, pick_logits_c, ban_logits)

        pad_col = torch.full((bsz, 1), -1e9, device=device, dtype=champ_logits_c.dtype)
        champ_logits = torch.cat([champ_logits_c, pad_col], dim=-1)
        return champ_logits, role_logits, wr_logits

    def predict_api(
        self, tensors: dict[str, torch.Tensor], **kwargs: Any
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        target_role_raw = kwargs.get("target_role")
        target_role = None
        if target_role_raw is not None:
            target_role = torch.tensor(
                [int(target_role_raw)], dtype=torch.long, device=tensors["bp"].device
            )
        otp_penalty = float(kwargs.get("otp_penalty") or 0.0)
        return self(
            None,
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
            target_role=target_role,
            otp_penalty=otp_penalty,
        )
