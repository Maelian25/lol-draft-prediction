"""DraftV3Net: Zero-scratch Role-Slot Set Transformer with explicit matchup/synergy priors.

Design principles:
1. Role-slotted representation: every picked champion carries its EXACT role slot (TOP..SUP).
   Disambiguates flex picks (e.g. Jayce Top vs Mid, Karma Mid vs Sup) completely.
2. Side-symmetric encoding: pick/ban heads encode from target_side perspective (SELF vs ENEMY).
3. Clean ban supervision: ban_head trains ONLY on matches without fabricated random bans.
4. Explicit domain residuals (initialized cleanly, learned gating):
   - Role-conditioned & context-conditioned (patch/region/tier) log-prior residual
   - Exact lane-vs-lane counter residual (direct matchup vs enemy same-role pick!)
   - Cross-lane counter residual (vs all picked enemies)
   - Role-pair duo synergy residual (vs all picked allies, e.g. Bot+Sup, Mid+Jgl)
   - Team synergy residual
5. Strictly antisymmetric winrate head by construction:
   f(blue, red) = g(blue, red) - g(red, blue) + b_side + ctx_bias
   Guarantees exact 0.0 antisymmetry error.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.ML_models.base import BaseDraftModel
from src.training.features import ROLE_PAIRS


def _role_pair_matrix() -> torch.Tensor:
    """Map (r1, r2) -> role_pair index in 0..9 (-1 on diagonal)."""
    mat = torch.full((5, 5), -1, dtype=torch.long)
    for k, (r1, r2) in enumerate(ROLE_PAIRS):
        mat[r1, r2] = k
        mat[r2, r1] = k
    return mat


class SwiGLUBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float = 0.2):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.w12 = nn.Linear(d_model, ffn_dim * 2)
        self.w3 = nn.Linear(ffn_dim, d_model)
        self.drop2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.drop1(attn_out)

        h = self.norm2(x)
        a, b = self.w12(h).chunk(2, dim=-1)
        x = x + self.drop2(self.w3(F.silu(a) * b))
        return x


class DraftV3Net(BaseDraftModel):
    def __init__(
        self,
        num_champions: int = 173,
        static_dim: int = 31,
        meta_dim: int = 11,
        num_patches: int = 2,
        num_regions: int = 3,
        num_tiers: int = 3,
        d_model: int = 256,
        n_heads: int = 8,
        num_layers: int = 4,
        ffn_dim: int = 640,
        dropout: float = 0.20,
        priors: Optional[Dict[str, torch.Tensor]] = None,
    ):
        super().__init__()
        self.num_champions = num_champions
        self.pad_idx = num_champions
        self.d_model = d_model
        self.num_patches = num_patches
        self.num_regions = num_regions
        self.num_tiers = num_tiers

        # Buffers: domain matrices & priors (float32 for fast matmul on MPS)
        if priors is not None:
            self.register_buffer("lane_counter", priors["lane_counter"].float())        # [5, C, C]
            self.register_buffer("cross_counter", priors["cross_counter"].float())      # [C, C]
            self.register_buffer("team_synergy", priors["team_synergy"].float())        # [C, C]
            self.register_buffer("role_pair_synergy", priors["role_pair_synergy"].float())  # [10, C, C]
            self.register_buffer("base_wr", priors["base_wr"].float() - 0.5)            # [C]
            self.register_buffer("role_base_wr", priors["role_base_wr"].float() - 0.5)  # [5, C]
            self.register_buffer("wr_ci_lower", priors["wr_ci_lower"].float() - 0.5)    # [C]
            self.register_buffer("role_wr_ci_lower", priors["role_wr_ci_lower"].float() - 0.5)  # [5, C]
            self.register_buffer("pick_count", priors["pick_count"].float())            # [C]
            self.register_buffer("role_pick_count", priors["role_pick_count"].float())  # [5, C]

            eps = 1e-6
            self.register_buffer("log_p_role", torch.log(priors["p_pick_given_role"].float().clamp_min(eps)))
            self.register_buffer("log_p_any", torch.log(priors["p_pick_given_role"].float().mean(dim=0).clamp_min(eps)))
            self.register_buffer("log_p_ban", torch.log(priors["p_clean_ban"].float().clamp_min(eps)))
            self.register_buffer("log_p_role_patch", torch.log(priors["p_pick_role_patch"].float().clamp_min(eps)))
            self.register_buffer("log_p_role_region", torch.log(priors["p_pick_role_region"].float().clamp_min(eps)))
            self.register_buffer("log_p_role_tier", torch.log(priors["p_pick_role_tier"].float().clamp_min(eps)))
            self.register_buffer("p_role_given_champ", priors["p_role_given_champ"].float())
            self.register_buffer("static_feats", priors["static_feats"].float())
            self.register_buffer("meta_feats", priors["meta_feats"].float())
            self.register_buffer("global_blue_logit", torch.tensor(float(torch.logit(torch.tensor(priors["global_blue_wr"])))))
        else:
            self.register_buffer("lane_counter", torch.zeros(5, num_champions, num_champions))
            self.register_buffer("cross_counter", torch.zeros(num_champions, num_champions))
            self.register_buffer("team_synergy", torch.zeros(num_champions, num_champions))
            self.register_buffer("role_pair_synergy", torch.zeros(10, num_champions, num_champions))
            self.register_buffer("base_wr", torch.zeros(num_champions))
            self.register_buffer("role_base_wr", torch.zeros(5, num_champions))
            self.register_buffer("wr_ci_lower", torch.zeros(num_champions))
            self.register_buffer("role_wr_ci_lower", torch.zeros(5, num_champions))
            self.register_buffer("pick_count", torch.ones(num_champions) * 100.0)
            self.register_buffer("role_pick_count", torch.ones(5, num_champions) * 20.0)
            self.register_buffer("log_p_role", torch.zeros(5, num_champions))
            self.register_buffer("log_p_any", torch.zeros(num_champions))
            self.register_buffer("log_p_ban", torch.zeros(num_champions))
            self.register_buffer("log_p_role_patch", torch.zeros(num_patches, 5, num_champions))
            self.register_buffer("log_p_role_region", torch.zeros(num_regions, 5, num_champions))
            self.register_buffer("log_p_role_tier", torch.zeros(num_tiers, 5, num_champions))
            self.register_buffer("p_role_given_champ", torch.full((num_champions, 5), 0.2))
            self.register_buffer("static_feats", torch.zeros(num_champions, static_dim))
            self.register_buffer("meta_feats", torch.zeros(num_champions, meta_dim))
            self.register_buffer("global_blue_logit", torch.tensor(0.0))

        self.register_buffer("pair_idx_mat", _role_pair_matrix())

        # Token & champion embeddings
        self.champ_emb = nn.Embedding(num_champions + 1, d_model, padding_idx=self.pad_idx)
        self.static_proj = nn.Sequential(
            nn.Linear(static_dim + meta_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.role_emb = nn.Embedding(6, d_model)    # 0..4 roles, 5=UNKNOWN/NONE
        self.kind_emb = nn.Embedding(4, d_model)    # 0=CLS, 1=SELF, 2=ENEMY, 3=BAN
        self.patch_emb = nn.Embedding(num_patches + 1, d_model)   # last=UNK
        self.region_emb = nn.Embedding(num_regions + 1, d_model)  # last=UNK
        self.tier_emb = nn.Embedding(num_tiers + 1, d_model)      # last=UNK
        self.empty_slot_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # Target-role token injected into CLS
        self.target_role_emb = nn.Embedding(6, d_model)  # 0..4 role, 5=ANY
        self.side_emb = nn.Embedding(2, d_model)         # 0=red, 1=blue

        self.in_drop = nn.Dropout(dropout * 0.5)
        self.layers = nn.ModuleList(
            [SwiGLUBlock(d_model, n_heads, ffn_dim, dropout=dropout) for _ in range(num_layers)]
        )
        self.out_norm = nn.LayerNorm(d_model)

        # Output prototype projection for champion scoring
        self.champ_proto_proj = nn.Linear(d_model, d_model, bias=False)

        # Pick head (predicts next pick for target_side given target_role or ANY)
        self.pick_query = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.pick_bias = nn.Parameter(torch.zeros(num_champions))
        # Learned residual gates for domain priors & matchup/synergy signals
        self.pick_prior_gate = nn.Linear(d_model, 4)  # [role_prior, patch_delta, reg_delta, tier_delta]
        self.pick_matchup_w = nn.Parameter(torch.tensor([4.0, 2.0, 2.5, 1.5]))  # [lane_cnt, cross_cnt, duo_syn, team_syn]

        # Ban head (predicts ban for target_side, supervised ONLY on clean_ban matches)
        self.ban_query = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.ban_bias = nn.Parameter(torch.zeros(num_champions))
        self.ban_prior_w = nn.Parameter(torch.tensor(0.8))

        # Role prediction head (which unfilled role will be picked next)
        self.role_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 5),
        )

        # Antisymmetric Winrate Head: g(team_a, team_b) - g(team_b, team_a) + side_bias
        self.wr_team_mlp = nn.Sequential(
            nn.Linear(d_model * 2 + 4, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )
        # Direct statistical WR linear weights (initialized strongly from domain signal)
        self.wr_stat_w = nn.Parameter(torch.tensor([2.5, 2.0, 1.5, 1.2, 1.5]))
        # [base_role_wr_diff, lane_counter_sum, cross_counter_mean, duo_syn_diff, team_syn_diff]
        self.wr_side_bias = nn.Parameter(self.global_blue_logit.clone())

        # Fixed role indices buffer & pre-padded matchup lookup buffers (zero per-batch allocation!)
        self.register_buffer("role_ids", torch.arange(5, dtype=torch.long))
        zero_c = torch.zeros((1, num_champions), dtype=torch.float32)
        self.register_buffer("cross_t_pad", torch.cat([self.cross_counter.T, zero_c], dim=0))  # [C+1, C]
        self.register_buffer("syn_pad", torch.cat([self.team_synergy, zero_c], dim=0))         # [C+1, C]
        self.register_buffer(
            "lc_pad",
            torch.cat([self.lane_counter.transpose(1, 2), torch.zeros((5, 1, num_champions))], dim=1),
        )  # [5, C+1, C]
        self.register_buffer(
            "rps_pad",
            torch.cat([self.role_pair_synergy, torch.zeros((10, 1, num_champions))], dim=1),
        )  # [10, C+1, C]
        # Initialize prior gates cleanly (role prior on, context deltas gentle)
        nn.init.zeros_(self.pick_prior_gate.weight)
        with torch.no_grad():
            self.pick_prior_gate.bias.copy_(torch.tensor([0.7, -1.5, -1.5, -1.5]))

    def _champion_bank(self) -> torch.Tensor:
        """Combined embedding bank [C+1, d_model] (last row is PAD)."""
        c_idx = torch.arange(self.num_champions, device=self.champ_emb.weight.device)
        e = self.champ_emb(c_idx)
        s = self.static_proj(torch.cat([self.static_feats, self.meta_feats], dim=-1))
        bank = e + s
        pad = self.champ_emb.weight[self.pad_idx : self.pad_idx + 1]
        return torch.cat([bank, pad], dim=0)

    def _encode_perspective(
        self,
        self_by_role: torch.Tensor,   # [B, 5] champ idx or PAD
        enemy_by_role: torch.Tensor,  # [B, 5] champ idx or PAD
        bans: torch.Tensor,           # [B, 10] champ idx or PAD
        target_role: torch.Tensor,    # [B] 0..5 (5=ANY)
        target_side: torch.Tensor,    # [B] 0=red, 1=blue
        patch: torch.Tensor,          # [B]
        region: torch.Tensor,         # [B]
        tier: torch.Tensor,           # [B]
        bank: torch.Tensor,           # [C+1, d_model]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = self_by_role.size(0)
        device = self_by_role.device

        # CLS token carries global context metadata (side-agnostic so pick/ban & WR are 100% side-symmetric!)
        cls_tok = (
            self.kind_emb.weight[0].view(1, 1, -1)
            + self.target_role_emb(target_role).unsqueeze(1)
            + self.patch_emb(patch).unsqueeze(1)
            + self.region_emb(region).unsqueeze(1)
            + self.tier_emb(tier).unsqueeze(1)
        )  # [B, 1, D]

        role_e = self.role_emb(self.role_ids).unsqueeze(0)  # [1, 5, D]

        self_valid = self_by_role < self.pad_idx
        self_tok = bank[self_by_role] + role_e + self.kind_emb.weight[1].view(1, 1, -1)
        self_tok = torch.where(
            self_valid.unsqueeze(-1),
            self_tok,
            self.empty_slot_emb + role_e + self.kind_emb.weight[1].view(1, 1, -1),
        )

        enemy_valid = enemy_by_role < self.pad_idx
        enemy_tok = bank[enemy_by_role] + role_e + self.kind_emb.weight[2].view(1, 1, -1)
        enemy_tok = torch.where(
            enemy_valid.unsqueeze(-1),
            enemy_tok,
            self.empty_slot_emb + role_e + self.kind_emb.weight[2].view(1, 1, -1),
        )

        ban_valid = bans < self.pad_idx
        ban_tok = (
            bank[bans]
            + self.role_emb.weight[5].view(1, 1, -1)
            + self.kind_emb.weight[3].view(1, 1, -1)
        )

        tokens = torch.cat([cls_tok, self_tok, enemy_tok, ban_tok], dim=1)  # [B, 21, D]
        tokens = self.in_drop(tokens)

        # Mask out only PAD ban tokens (empty pick slots remain attended so model sees open roles!)
        pad_mask = torch.zeros((B, 21), dtype=torch.bool, device=device)
        pad_mask[:, 11:] = ~ban_valid

        for layer in self.layers:
            tokens = layer(tokens, key_padding_mask=pad_mask)
        tokens = self.out_norm(tokens)

        cls_out = tokens[:, 0, :]
        self_out = tokens[:, 1:6, :]
        enemy_out = tokens[:, 6:11, :]
        return cls_out, self_out, enemy_out

    def _compute_candidate_matchup_scores(
        self,
        self_by_role: torch.Tensor,   # [B, 5]
        enemy_by_role: torch.Tensor,  # [B, 5]
        target_role: torch.Tensor,    # [B] 0..5
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute explicit matchup & synergy score for ALL 173 candidate champions [B, C]."""
        B = self_by_role.size(0)
        C = self.num_champions
        device = self_by_role.device

        # 1. Cross-lane counter against all picked enemies [B, C]
        enemy_safe = enemy_by_role.clamp(max=C)
        cross_score = self.cross_t_pad[enemy_safe].sum(dim=1)  # [B, C]

        # 2. Team synergy with all picked allies [B, C]
        self_safe = self_by_role.clamp(max=C)
        team_syn_score = self.syn_pad[self_safe].sum(dim=1)  # [B, C]

        # 3. Direct lane-vs-lane counter [B, C] (only when target_role in 0..4 and enemy lane picked)
        lane_score = torch.zeros((B, C), device=device, dtype=torch.float32)
        duo_score = torch.zeros((B, C), device=device, dtype=torch.float32)
        known_role = target_role < 5
        if known_role.any():
            b_idx = torch.nonzero(known_role, as_tuple=False).squeeze(-1)
            tr = target_role[b_idx]  # [Bk]
            e_lane = enemy_by_role[b_idx, tr].clamp(max=C)
            valid_e = (e_lane < C).unsqueeze(-1).float()
            lane_score[b_idx] = self.lc_pad[tr, e_lane] * valid_e

            ds = torch.zeros((len(b_idx), C), device=device, dtype=torch.float32)
            for ar in range(5):
                a_c = self_by_role[b_idx, ar].clamp(max=C)
                valid_a = ((a_c < C) & (tr != ar)).unsqueeze(-1).float()
                pair_k = self.pair_idx_mat[tr, ar].clamp(min=0)
                ds = ds + self.rps_pad[pair_k, a_c] * valid_a
            duo_score[b_idx] = ds

        return lane_score, cross_score, duo_score, team_syn_score

    def _compute_draft_wr_stats(
        self,
        blue_by_role: torch.Tensor,  # [B, 5]
        red_by_role: torch.Tensor,   # [B, 5]
    ) -> torch.Tensor:
        """Strictly antisymmetric tabular WR statistics [B, 5]."""
        B = blue_by_role.size(0)
        C = self.num_champions
        device = blue_by_role.device

        b_valid = (blue_by_role < C).float()
        r_valid = (red_by_role < C).float()
        b_safe = blue_by_role.clamp(max=C)
        r_safe = red_by_role.clamp(max=C)

        # 1. Role base WR diff
        rb_pad = torch.cat([self.role_base_wr, torch.zeros((5, 1), device=device)], dim=1)  # [5, C+1]
        b_wr = rb_pad[self.role_ids.unsqueeze(0), b_safe] * b_valid
        r_wr = rb_pad[self.role_ids.unsqueeze(0), r_safe] * r_valid
        wr_diff = (b_wr.sum(dim=1) - r_wr.sum(dim=1))

        # 2. Direct lane-vs-lane counter sum
        lane_sum = torch.zeros(B, device=device, dtype=torch.float32)
        lc_pad = F.pad(self.lane_counter, (0, 1, 0, 1), value=0.0)  # [5, C+1, C+1]
        for r in range(5):
            lane_sum = lane_sum + lc_pad[r, b_safe[:, r], r_safe[:, r]] * (b_valid[:, r] * r_valid[:, r])

        # 3. Cross-lane counter mean
        cc_pad = F.pad(self.cross_counter, (0, 1, 0, 1), value=0.0)
        cross_sum = torch.zeros(B, device=device, dtype=torch.float32)
        cross_cnt = torch.zeros(B, device=device, dtype=torch.float32)
        for r1 in range(5):
            for r2 in range(5):
                m = b_valid[:, r1] * r_valid[:, r2]
                cross_sum = cross_sum + cc_pad[b_safe[:, r1], r_safe[:, r2]] * m
                cross_cnt = cross_cnt + m
        cross_mean = cross_sum / cross_cnt.clamp_min(1.0)

        # 4. Role-pair duo synergy diff & team synergy diff
        rps_pad = F.pad(self.role_pair_synergy, (0, 1, 0, 1), value=0.0)
        ts_pad = F.pad(self.team_synergy, (0, 1, 0, 1), value=0.0)
        duo_diff = torch.zeros(B, device=device, dtype=torch.float32)
        syn_diff = torch.zeros(B, device=device, dtype=torch.float32)
        for k, (r1, r2) in enumerate(ROLE_PAIRS):
            mb = b_valid[:, r1] * b_valid[:, r2]
            mr = r_valid[:, r1] * r_valid[:, r2]
            duo_diff = duo_diff + rps_pad[k, b_safe[:, r1], b_safe[:, r2]] * mb - rps_pad[k, r_safe[:, r1], r_safe[:, r2]] * mr
            syn_diff = syn_diff + ts_pad[b_safe[:, r1], b_safe[:, r2]] * mb - ts_pad[r_safe[:, r1], r_safe[:, r2]] * mr

        return torch.stack([wr_diff, lane_sum, cross_mean, duo_diff, syn_diff], dim=-1)

    def forward(
        self,
        blue_by_role: torch.Tensor,   # [B, 5] champ idx or PAD
        red_by_role: torch.Tensor,    # [B, 5] champ idx or PAD
        bans: torch.Tensor,           # [B, 10] champ idx or PAD
        target_side: torch.Tensor,    # [B] 0=red, 1=blue
        target_role: torch.Tensor,    # [B] 0..4 or 5=ANY
        patch: Optional[torch.Tensor] = None,
        region: Optional[torch.Tensor] = None,
        tier: Optional[torch.Tensor] = None,
        compute_wr: bool = True,
        otp_penalty: float = 0.0,
        wr_boost: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        B = blue_by_role.size(0)
        C = self.num_champions
        device = blue_by_role.device

        if patch is None:
            patch = torch.full((B,), self.num_patches, dtype=torch.long, device=device)
        if region is None:
            region = torch.full((B,), self.num_regions, dtype=torch.long, device=device)
        if tier is None:
            tier = torch.full((B,), self.num_tiers, dtype=torch.long, device=device)

        bank = self._champion_bank()  # [C+1, D]
        protos = self.champ_proto_proj(bank[:C])  # [C, D]

        # Canonical perspective for pick/ban
        is_blue = (target_side == 1).unsqueeze(-1)
        self_by_role = torch.where(is_blue, blue_by_role, red_by_role)
        enemy_by_role = torch.where(is_blue, red_by_role, blue_by_role)

        cls_out, self_out, enemy_out = self._encode_perspective(
            self_by_role, enemy_by_role, bans, target_role, target_side, patch, region, tier, bank
        )

        # ---- 1. PICK LOGITS ----
        role_tok = self.target_role_emb(target_role)
        pq = self.pick_query(torch.cat([cls_out, role_tok], dim=-1))  # [B, D]
        pick_logits = (pq @ protos.T) / (self.d_model ** 0.5) + self.pick_bias.unsqueeze(0)

        # Prior residuals: base role prior + context deltas
        tr_safe = target_role.clamp(max=4)
        known_role = (target_role < 5).unsqueeze(-1).float()
        base_log_p = known_role * self.log_p_role[tr_safe] + (1.0 - known_role) * self.log_p_any.unsqueeze(0)

        p_safe = patch.clamp(max=self.num_patches - 1)
        p_known = (patch < self.num_patches).unsqueeze(-1).float() * known_role
        patch_delta = (self.log_p_role_patch[p_safe, tr_safe] - self.log_p_role[tr_safe]) * p_known

        r_safe = region.clamp(max=self.num_regions - 1)
        r_known = (region < self.num_regions).unsqueeze(-1).float() * known_role
        reg_delta = (self.log_p_role_region[r_safe, tr_safe] - self.log_p_role[tr_safe]) * r_known

        t_safe = tier.clamp(max=self.num_tiers - 1)
        t_known = (tier < self.num_tiers).unsqueeze(-1).float() * known_role
        tier_delta = (self.log_p_role_tier[t_safe, tr_safe] - self.log_p_role[tr_safe]) * t_known

        gates = torch.sigmoid(self.pick_prior_gate(cls_out)) * 1.5  # [B, 4] in (0, 1.5)
        pick_logits = (
            pick_logits
            + gates[:, 0:1] * base_log_p
            + gates[:, 1:2] * patch_delta
            + gates[:, 2:3] * reg_delta
            + gates[:, 3:4] * tier_delta
        )

        # Matchup & synergy residual
        lane_s, cross_s, duo_s, team_s = self._compute_candidate_matchup_scores(
            self_by_role, enemy_by_role, target_role
        )
        mw = self.pick_matchup_w
        pick_logits = pick_logits + mw[0] * lane_s + mw[1] * cross_s + mw[2] * duo_s + mw[3] * team_s

        # Optional inference-time anti-OTP & Wilson WR boost
        if otp_penalty > 0.0:
            cnt_ref = torch.where(
                known_role > 0.5,
                self.role_pick_count[tr_safe],
                self.pick_count.unsqueeze(0).expand(B, -1),
            )
            # Smoothly penalize rarely-picked OTP champions (< ~150 games)
            low_sample = torch.clamp(1.0 - torch.log1p(cnt_ref) / 6.0, min=0.0)
            pick_logits = pick_logits - otp_penalty * 2.5 * low_sample
        if wr_boost > 0.0:
            wr_ref = torch.where(
                known_role > 0.5,
                self.role_wr_ci_lower[tr_safe],
                self.wr_ci_lower.unsqueeze(0).expand(B, -1),
            )
            pick_logits = pick_logits + wr_boost * 12.0 * wr_ref

        # ---- 2. BAN LOGITS ----
        bq = self.ban_query(cls_out)
        ban_logits = (bq @ protos.T) / (self.d_model ** 0.5) + self.ban_bias.unsqueeze(0)
        ban_logits = ban_logits + self.ban_prior_w * self.log_p_ban.unsqueeze(0)

        # ---- 3. ROLE LOGITS ----
        role_logits = self.role_head(cls_out)

        # ---- 4. STRICTLY ANTISYMMETRIC WINRATE LOGIT ----
        wr_logit = torch.zeros(B, device=device, dtype=torch.float32)
        wr_stats = None
        if compute_wr:
            wr_stats = self._compute_draft_wr_stats(blue_by_role, red_by_role)  # [B, 5]
            stat_logit = (wr_stats * self.wr_stat_w.unsqueeze(0)).sum(dim=-1)

            # Antisymmetric neural interaction: g(self, enemy) - g(enemy, self)
            b_mean = self_out.mean(dim=1)
            r_mean = enemy_out.mean(dim=1)
            # Convert perspective stats to (self, enemy)
            sign = torch.where(target_side == 1, 1.0, -1.0).unsqueeze(-1)
            s_wr = wr_stats[:, :4] * sign
            g_ab = self.wr_team_mlp(torch.cat([b_mean, r_mean, s_wr], dim=-1)).squeeze(-1)
            g_ba = self.wr_team_mlp(torch.cat([r_mean, b_mean, -s_wr], dim=-1)).squeeze(-1)
            nn_blue_logit = (g_ab - g_ba) * sign.squeeze(-1)

            wr_logit = stat_logit + nn_blue_logit + self.wr_side_bias

        return {
            "pick_logits": pick_logits,
            "ban_logits": ban_logits,
            "role_logits": role_logits,
            "wr_logit": wr_logit,
            "wr_stats": wr_stats,
        }

    # ---- BaseDraftModel polymorphic overrides ----

    def _call_batch(self, batch: Dict[str, torch.Tensor], compute_wr: bool) -> Dict[str, torch.Tensor]:
        return self(
            batch["blue_by_role"],
            batch["red_by_role"],
            batch["bans"],
            batch["target_side"],
            batch["target_role"],
            patch=batch.get("patch"),
            region=batch.get("region"),
            tier=batch.get("tier"),
            compute_wr=compute_wr,
        )

    def forward_pick_batch(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self._call_batch(batch, compute_wr=False)
        return out["pick_logits"], out["role_logits"]

    def forward_ban_batch(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self._call_batch(batch, compute_wr=False)["ban_logits"]

    def forward_wr_batch(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self._call_batch(batch, compute_wr=True)["wr_logit"]

    def predict_api(
        self,
        tensors: Dict[str, torch.Tensor],
        *,
        otp_penalty: float = 0.18,
        wr_boost: float = 0.12,
        target_role: Optional[int] = None,
        blue_pick_roles: Optional[list[Optional[int]]] = None,
        red_pick_roles: Optional[list[Optional[int]]] = None,
        wr_ensemble: Optional[Dict[str, torch.Tensor]] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from src.ML_models.draft_v3_inference import predict_v3

        return predict_v3(
            model=self,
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
