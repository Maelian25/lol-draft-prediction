"""DraftGraphNet — Heterogeneous Pairwise Interaction Graph Neural Network for LoL Drafts.

Unlike flat MLPs or vanilla sequence Transformers, DraftGraphNet models every draft as a
20-node heterogeneous interaction graph with 4 typed node groups (Blue Picks, Red Picks,
Blue Bans, Red Bans) and typed pairwise edges carrying Empirical-Bayes synergy & counter priors:

1. Gated Static + Learnable Node Encoder: fuses 49-dim static champion features
   (Data Dragon stats/tags + canonical role dist + anti-OTP EB meta) with learnable embeddings.
2. Typed Edge-Conditioned Graph Attention Layers (3 layers) with FiLM global draft conditioning
   (step, acting side, phase, open roles) and SwiGLU residual feed-forward blocks.
3. Role-Gated Prototype Pick Head + Pairwise Synergy/Counter Candidate Scoring:
   scores every candidate champion via learned bilinear compatibility + exact synergy with allies
   + exact antisymmetric counter against enemies + soft role-compatibility gate.
4. Dedicated Ban Prototype Head with Enemy-Counter Threat Scoring.
5. End-to-End Antisymmetric Winrate Head (NO backbone detach!):
   enforces structural Blue/Red antisymmetry f(B, R) - f(R, B) + side_bias.

All priors are stored as registered buffers, making checkpoints 100% self-contained.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.ML_models.base import LegacyTupleDraftModel


def _build_edge_type_matrix() -> torch.Tensor:
    """Build static (20, 20) edge-type lookup for [BP(0..4), RP(5..9), BB(10..14), RB(15..19)].

    Edge types:
      0: Ally-Ally Synergy (BP-BP or RP-RP)
      1: Enemy-Enemy Counter (BP->RP or RP->BP)
      2: Same-side Ban->Pick (BB<->BP or RB<->RP)
      3: Cross-side Ban->Pick (RB<->BP or BB<->RP)
      4: Same-side Ban-Ban (BB-BB or RB-RB)
      5: Cross-side Ban-Ban (BB-RB)
      6: Self-loop (i == j)
    """
    mat = torch.zeros((20, 20), dtype=torch.long)
    for i in range(20):
        gi = i // 5  # 0=BP, 1=RP, 2=BB, 3=RB
        for j in range(20):
            if i == j:
                mat[i, j] = 6
                continue
            gj = j // 5
            if (gi == 0 and gj == 0) or (gi == 1 and gj == 1):
                mat[i, j] = 0
            elif (gi == 0 and gj == 1) or (gi == 1 and gj == 0):
                mat[i, j] = 1
            elif (gi in (0, 2) and gj in (0, 2)) or (gi in (1, 3) and gj in (1, 3)):
                mat[i, j] = 2
            elif (gi in (0, 3) and gj in (0, 3)) or (gi in (1, 2) and gj in (1, 2)):
                mat[i, j] = 3
            elif (gi == 2 and gj == 2) or (gi == 3 and gj == 3):
                mat[i, j] = 4
            else:
                mat[i, j] = 5
    return mat


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.2):
        super().__init__()
        self.w12 = nn.Linear(d_model, hidden_dim * 2)
        self.w3 = nn.Linear(hidden_dim, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class DraftGraphLayer(nn.Module):
    """Typed Edge-Conditioned Graph Attention + FiLM Draft Conditioning + SwiGLU FFN."""

    def __init__(self, d_model: int, n_heads: int, d_cond: int, dropout: float = 0.2):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        # Typed edge attention bias + pairwise prior scalar projection
        self.edge_type_bias = nn.Embedding(7, n_heads)
        self.edge_prior_bias = nn.Linear(1, n_heads)
        self.edge_val_proj = nn.Linear(1, d_model, bias=False)

        # FiLM conditioning from global draft state (step, side, phase, open roles)
        self.film1 = nn.Linear(d_cond, d_model * 2)
        self.film2 = nn.Linear(d_cond, d_model * 2)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLU(d_model, int(d_model * 2.5), dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,            # (B, 20, D)
        cond: torch.Tensor,         # (B, d_cond)
        valid_mask: torch.Tensor,   # (B, 20) bool True where slot is filled
        edge_types: torch.Tensor,   # (20, 20) long
        edge_priors: torch.Tensor,  # (B, 20, 20) float
    ) -> torch.Tensor:
        bsz, n_nodes, _ = h.shape

        # FiLM pre-norm modulation
        g1, b1 = self.film1(cond).unsqueeze(1).chunk(2, dim=-1)
        x = self.norm1(h) * (1.0 + 0.1 * torch.tanh(g1)) + 0.1 * b1

        q = self.q_proj(x).view(bsz, n_nodes, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, n_nodes, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, n_nodes, self.n_heads, self.head_dim).transpose(1, 2)

        # (B, H, 20, 20)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # Add typed edge bias + pairwise synergy/counter prior bias
        et_bias = self.edge_type_bias(edge_types).permute(2, 0, 1).unsqueeze(0)  # (1, H, 20, 20)
        ep_bias = self.edge_prior_bias(edge_priors.unsqueeze(-1)).permute(0, 3, 1, 2)  # (B, H, 20, 20)
        attn = attn + et_bias + ep_bias

        # Mask out PAD keys (keep self-loop valid so empty graphs never produce NaN)
        key_valid = valid_mask.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, 20)
        eye = torch.eye(n_nodes, device=h.device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
        allowed = key_valid | eye
        attn = attn.masked_fill(~allowed, -1e9)

        weights = F.softmax(attn, dim=-1)
        weights = self.drop(weights)

        out = torch.matmul(weights, v)  # (B, H, 20, Dh)
        out = out.transpose(1, 2).contiguous().view(bsz, n_nodes, self.d_model)

        # Pairwise prior value injection (weighted average of incident edge priors)
        avg_prior = (weights.mean(dim=1) * edge_priors).sum(dim=-1, keepdim=True)  # (B, 20, 1)
        out = out + self.edge_val_proj(avg_prior)

        h = h + self.drop(self.out_proj(out))

        # FiLM + SwiGLU FFN
        g2, b2 = self.film2(cond).unsqueeze(1).chunk(2, dim=-1)
        x2 = self.norm2(h) * (1.0 + 0.1 * torch.tanh(g2)) + 0.1 * b2
        h = h + self.drop(self.ffn(x2))

        # Keep empty PAD slots cleanly zeroed
        return h * valid_mask.unsqueeze(-1).float()


class AttentivePool(nn.Module):
    """Masked attentive + mean pooling over a 5-slot team group."""

    def __init__(self, d_model: int):
        super().__init__()
        self.score = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: (B, 5, D), mask: (B, 5) bool
        has_any = mask.any(dim=-1, keepdim=True)  # (B, 1)
        logits = self.score(x).squeeze(-1).masked_fill(~mask, -1e9)
        w = F.softmax(logits, dim=-1) * mask.float()
        pooled = (x * w.unsqueeze(-1)).sum(dim=1)
        return pooled * has_any.float()


class DraftGraphNet(LegacyTupleDraftModel):
    """Heterogeneous Pairwise Interaction Graph Neural Network for LoL Drafts."""

    needs_x_static = False

    def __init__(
        self,
        num_champions: int = 173,
        num_roles: int = 5,
        static_dim: int = 49,
        d_model: int = 192,
        n_heads: int = 6,
        num_layers: int = 3,
        dropout: float = 0.25,
        static_features: Optional[torch.Tensor] = None,
        synergy_matrix: Optional[torch.Tensor] = None,
        counter_matrix: Optional[torch.Tensor] = None,
        role_prior: Optional[torch.Tensor] = None,
        meta_prior: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.num_champions = num_champions
        self.num_roles = num_roles
        self.pad_idx = num_champions
        self.static_dim = static_dim
        self.d_model = d_model
        self.n_heads = n_heads
        self.num_layers = num_layers
        self.dropout_rate = dropout

        # Self-contained Empirical-Bayes buffers (loaded from checkpoint automatically)
        self.register_buffer(
            "static_features",
            static_features.clone().float()
            if static_features is not None
            else torch.zeros(num_champions + 1, static_dim),
        )
        self.register_buffer(
            "synergy_matrix",
            synergy_matrix.clone().float()
            if synergy_matrix is not None
            else torch.zeros(num_champions + 1, num_champions + 1),
        )
        self.register_buffer(
            "counter_matrix",
            counter_matrix.clone().float()
            if counter_matrix is not None
            else torch.zeros(num_champions + 1, num_champions + 1),
        )
        self.register_buffer(
            "role_prior",
            role_prior.clone().float()
            if role_prior is not None
            else torch.full((num_champions + 1, num_roles), 1.0 / num_roles),
        )
        self.register_buffer(
            "meta_prior",
            meta_prior.clone().float()
            if meta_prior is not None
            else torch.zeros(num_champions + 1, 4),
        )
        self.register_buffer("edge_types", _build_edge_type_matrix())

        # Gated Node Encoder: learnable ID embedding + static champion attributes
        self.champ_emb = nn.Embedding(num_champions + 1, d_model, padding_idx=self.pad_idx)
        self.static_proj = nn.Sequential(
            nn.Linear(static_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_model, d_model),
        )
        self.static_gate = nn.Sequential(
            nn.Linear(static_dim, d_model),
            nn.Sigmoid(),
        )
        self.node_norm = nn.LayerNorm(d_model)

        # Shared semantic node type embeddings: 0=Pick, 1=Ban (side symmetry preserved via edge_types)
        self.node_kind_emb = nn.Embedding(2, d_model)
        self.slot_emb = nn.Embedding(5, d_model)

        # Global draft state conditioner (side-symmetric for graph layers)
        d_cond = 128
        self.step_emb = nn.Embedding(20, 32)
        self.side_emb = nn.Embedding(2, 16)
        self.phase_emb = nn.Embedding(2, 16)
        self.cond_proj = nn.Sequential(
            nn.Linear(32 + 16 + 10, d_cond),
            nn.LayerNorm(d_cond),
            nn.GELU(),
            nn.Linear(d_cond, d_cond),
        )

        # 3 Typed Edge-Conditioned Graph Attention Layers
        self.layers = nn.ModuleList(
            [DraftGraphLayer(d_model, n_heads, d_cond, dropout=dropout) for _ in range(num_layers)]
        )

        # Shared attentive poolers (identical weights for Blue & Red -> exact antisymmetry)
        self.pool_pick = AttentivePool(d_model)
        self.pool_ban = AttentivePool(d_model)

        # Perspective-invariant draft context for Role / Pick / Ban heads
        # [z_ally, z_enemy, z_ally - z_enemy, z_ally_ban, z_enemy_ban, cond, side_emb(16), ally_roles, enemy_roles]
        ctx_in = d_model * 5 + d_cond + 16 + 10
        self.role_head = nn.Sequential(
            nn.Linear(ctx_in, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_roles),
        )

        # Prototype query heads (matched against all 173 fused champion embeddings)
        self.pick_query = nn.Sequential(
            nn.Linear(ctx_in + num_roles, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(384, d_model),
        )
        self.ban_query = nn.Sequential(
            nn.Linear(ctx_in, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(384, d_model),
        )

        # Learned per-champion base biases & pairwise prior weights
        self.pick_champ_bias = nn.Parameter(torch.zeros(num_champions))
        self.ban_champ_bias = nn.Parameter(torch.zeros(num_champions))
        self.pick_syn_weight = nn.Parameter(torch.tensor(2.0))
        self.pick_cnt_weight = nn.Parameter(torch.tensor(2.0))
        self.pick_role_gate = nn.Parameter(torch.tensor(0.8))
        self.pick_open_role_gate = nn.Parameter(torch.tensor(0.5))
        self.pick_meta_weights = nn.Linear(4, 1, bias=False)

        self.ban_threat_weight = nn.Parameter(torch.tensor(1.5))
        self.ban_meta_weights = nn.Linear(4, 1, bias=False)

        # End-to-End Antisymmetric Winrate Head (NO detach!)
        # Input per direction: [z_A, z_B, z_A - z_B, z_A * z_B, z_ABan, z_BBan, stats_AB(6)]
        self.wr_scorer = nn.Sequential(
            nn.Linear(d_model * 6 + 6, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(dropout + 0.1),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        # Direct antisymmetric per-champion winrate residual (+173 params, PAD=0)
        self.wr_champ_weight = nn.Parameter(torch.zeros(num_champions + 1))
        # Direct antisymmetric team-stats residual: [b_syn, r_syn, br_cnt, b_wr_prior, r_wr_prior, b_count-r_count]
        self.wr_stats_weight = nn.Parameter(torch.zeros(6))
        self.wr_mlp_scale = nn.Parameter(torch.tensor(1.0))
        self.blue_side_bias = nn.Parameter(torch.tensor(-0.07))

    def _encode_all_champions(self) -> torch.Tensor:
        """Compute fused (174, D) champion representations combining learnable + static features."""
        idx = torch.arange(self.num_champions + 1, device=self.static_features.device)
        e_id = self.champ_emb(idx)
        e_st = self.static_proj(self.static_features)
        gate = self.static_gate(self.static_features)
        fused = self.node_norm(e_id + gate * e_st)
        # Zero out PAD row cleanly
        pad_mask = (idx != self.pad_idx).unsqueeze(-1).float()
        return fused * pad_mask

    def _pair_lookup(self, mat: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Fast 1D flattened pair lookup mat[a_i, b_j] -> (B, 5, 5) without slow 2D MPS fancy indexing."""
        stride = self.num_champions + 1
        flat_idx = (a.unsqueeze(2) * stride + b.unsqueeze(1)).reshape(-1)
        return mat.reshape(-1).index_select(0, flat_idx).view(a.size(0), a.size(1), b.size(1))

    def _build_edge_priors(self, nodes: torch.Tensor) -> torch.Tensor:
        """Compute (B, 20, 20) signed pairwise synergy/counter prior matrix for active draft nodes."""
        bsz = nodes.size(0)
        priors = torch.zeros((bsz, 20, 20), device=nodes.device, dtype=self.synergy_matrix.dtype)

        bp = nodes[:, 0:5]
        rp = nodes[:, 5:10]

        priors[:, 0:5, 0:5] = self._pair_lookup(self.synergy_matrix, bp, bp)
        priors[:, 5:10, 5:10] = self._pair_lookup(self.synergy_matrix, rp, rp)
        br_cnt = self._pair_lookup(self.counter_matrix, bp, rp)
        priors[:, 0:5, 5:10] = br_cnt
        priors[:, 5:10, 0:5] = -br_cnt.transpose(1, 2)
        return priors

    def _compute_team_wr_stats(
        self, bp: torch.Tensor, rp: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute exact team-level synergy, antisymmetric counter, and EB meta stats (B, 6) for (B,R) & (R,B)."""
        b_valid = (bp != self.pad_idx).float()  # (B, 5)
        r_valid = (rp != self.pad_idx).float()  # (B, 5)

        eye5 = torch.eye(5, device=bp.device).unsqueeze(0)
        b_pair_mask = b_valid.unsqueeze(2) * b_valid.unsqueeze(1) * (1.0 - eye5)
        b_syn_mat = self._pair_lookup(self.synergy_matrix, bp, bp) * b_pair_mask
        b_syn = b_syn_mat.sum(dim=(1, 2)) / b_pair_mask.sum(dim=(1, 2)).clamp(min=1.0)

        r_pair_mask = r_valid.unsqueeze(2) * r_valid.unsqueeze(1) * (1.0 - eye5)
        r_syn_mat = self._pair_lookup(self.synergy_matrix, rp, rp) * r_pair_mask
        r_syn = r_syn_mat.sum(dim=(1, 2)) / r_pair_mask.sum(dim=(1, 2)).clamp(min=1.0)

        br_mask = b_valid.unsqueeze(2) * r_valid.unsqueeze(1)
        br_cnt_mat = self._pair_lookup(self.counter_matrix, bp, rp) * br_mask
        br_cnt = br_cnt_mat.sum(dim=(1, 2)) / br_mask.sum(dim=(1, 2)).clamp(min=1.0)

        b_wr_prior = (F.embedding(bp, self.meta_prior[:, :1]).squeeze(-1) * b_valid).sum(dim=1) / b_valid.sum(dim=1).clamp(min=1.0)
        r_wr_prior = (F.embedding(rp, self.meta_prior[:, :1]).squeeze(-1) * r_valid).sum(dim=1) / r_valid.sum(dim=1).clamp(min=1.0)
        b_count = b_valid.sum(dim=1) / 5.0
        r_count = r_valid.sum(dim=1) / 5.0

        stats_br = torch.stack(
            [b_syn, r_syn, br_cnt, b_wr_prior, r_wr_prior, b_count - r_count], dim=-1
        )
        stats_rb = torch.stack(
            [r_syn, b_syn, -br_cnt, r_wr_prior, b_wr_prior, r_count - b_count], dim=-1
        )
        return stats_br, stats_rb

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
        otp_penalty: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass matching predictor.predict_with_model signature cleanly.

        Returns:
            champ_logits: (B, num_champions + 1) with unavailable/PAD masked to -1e9
            role_logits:  (B, 5) with taken roles masked to -1e9
            wr_logits:    (B, 1) Blue-side win probability logit
        """
        bsz = bp.size(0)
        device = bp.device
        side_1d = next_side.view(-1).long()
        phase_1d = next_phase.view(-1).long()
        step_1d = step.view(-1).long().clamp(0, 19)

        # 1. Encode all 174 champions once per batch
        all_champ_emb = self._encode_all_champions()  # (174, D)
        cand_emb = all_champ_emb[: self.num_champions]  # (173, D)

        # 2. Assemble 20-node graph: [BP, RP, BB, RB]
        nodes = torch.cat([bp, rp, bb, rb], dim=1).long()  # (B, 20)
        valid_mask = nodes != self.pad_idx  # (B, 20)

        h = all_champ_emb[nodes]  # (B, 20, D)
        kind_ids = torch.tensor([0] * 10 + [1] * 10, device=device, dtype=torch.long).unsqueeze(0)
        slot_ids = torch.arange(5, device=device).repeat(4).unsqueeze(0)
        h = (h + self.node_kind_emb(kind_ids) + self.slot_emb(slot_ids)) * valid_mask.unsqueeze(-1).float()

        # 3. Side-symmetric global conditioning vector
        is_blue = (side_1d == 1).unsqueeze(-1)
        ally_roles = torch.where(is_blue, blue_roles_available, red_roles_available).float()
        enemy_roles = torch.where(is_blue, red_roles_available, blue_roles_available).float()

        cond = self.cond_proj(
            torch.cat(
                [
                    self.step_emb(step_1d),
                    self.phase_emb(phase_1d),
                    ally_roles,
                    enemy_roles,
                ],
                dim=-1,
            )
        )

        # 4. Pairwise edge-conditioned message passing
        edge_priors = self._build_edge_priors(nodes)
        for layer in self.layers:
            h = layer(h, cond, valid_mask, self.edge_types, edge_priors)

        # 5. Structured team readouts (shared weights -> exact Blue/Red symmetry)
        z_bp = self.pool_pick(h[:, 0:5], valid_mask[:, 0:5])
        z_rp = self.pool_pick(h[:, 5:10], valid_mask[:, 5:10])
        z_bb = self.pool_ban(h[:, 10:15], valid_mask[:, 10:15])
        z_rb = self.pool_ban(h[:, 15:20], valid_mask[:, 15:20])

        # Acting-side perspective readouts
        z_ally = torch.where(is_blue, z_bp, z_rp)
        z_enemy = torch.where(is_blue, z_rp, z_bp)
        z_ally_ban = torch.where(is_blue, z_bb, z_rb)
        z_enemy_ban = torch.where(is_blue, z_rb, z_bb)
        ally_picks = torch.where(is_blue, bp, rp).long()
        enemy_picks = torch.where(is_blue, rp, bp).long()

        ctx = torch.cat(
            [
                z_ally,
                z_enemy,
                z_ally - z_enemy,
                z_ally_ban,
                z_enemy_ban,
                cond,
                self.side_emb(side_1d),
                ally_roles,
                enemy_roles,
            ],
            dim=-1,
        )

        # 6. Role Head (masked to open roles for acting team)
        raw_role_logits = self.role_head(ctx)
        role_open_mask = ally_roles > 0.5
        has_open = role_open_mask.any(dim=-1, keepdim=True)
        safe_role_mask = torch.where(has_open, role_open_mask, torch.ones_like(role_open_mask))
        role_logits = raw_role_logits.masked_fill(~safe_role_mask, -1e9)
        role_probs = F.softmax(role_logits, dim=-1)  # (B, 5)

        # 7. Role-Gated Prototype Pick Head + Pairwise Synergy/Counter Candidate Priors
        q_pick = self.pick_query(torch.cat([ctx, role_probs], dim=-1))  # (B, D)
        pick_proto = torch.matmul(q_pick, cand_emb.T) * (self.d_model ** -0.5)  # (B, 173)

        # Pairwise candidate synergy with allies & counter against enemies via fast 1D F.embedding
        ally_v = (ally_picks != self.pad_idx).float()    # (B, 5)
        enemy_v = (enemy_picks != self.pad_idx).float()  # (B, 5)
        # syn_matrix[ally_picks, :173] -> (B, 5, 173) weighted mean over 5 slots
        cand_syn = (
            F.embedding(ally_picks, self.synergy_matrix[:, : self.num_champions]) * ally_v.unsqueeze(-1)
        ).sum(dim=1) / ally_v.sum(dim=-1, keepdim=True).clamp(min=1.0)
        # C[cand, enemy] = -C[enemy, cand] (exact antisymmetry -> fast 1D embedding!)
        cand_cnt = (
            -F.embedding(enemy_picks, self.counter_matrix[:, : self.num_champions]) * enemy_v.unsqueeze(-1)
        ).sum(dim=1) / enemy_v.sum(dim=-1, keepdim=True).clamp(min=1.0)

        # Soft role compatibility gate: log P(role | champ) weighted by predicted & open roles
        champ_roles = self.role_prior[: self.num_champions]  # (173, 5)
        pred_role_compat = torch.matmul(role_probs, champ_roles.T).clamp(min=1e-4).log()
        open_role_compat = torch.matmul(
            ally_roles / ally_roles.sum(dim=-1, keepdim=True).clamp(min=1.0),
            champ_roles.T,
        ).clamp(min=1e-4).log()

        pick_meta_score = self.pick_meta_weights(self.meta_prior[: self.num_champions]).squeeze(-1)  # (173,)

        pick_logits_173 = (
            pick_proto
            + self.pick_champ_bias.unsqueeze(0)
            + self.pick_syn_weight * cand_syn
            + self.pick_cnt_weight * cand_cnt
            + self.pick_role_gate * pred_role_compat
            + self.pick_open_role_gate * open_role_compat
            + pick_meta_score.unsqueeze(0)
        )

        # Optional inference-time anti-OTP reliability penalty
        if otp_penalty > 0.0:
            rel = self.meta_prior[: self.num_champions, 3].clamp(min=0.05)
            pick_logits_173 = pick_logits_173 + otp_penalty * torch.log(rel).unsqueeze(0)

        # 8. Ban Prototype Head (with counter-threat against our already-picked champions)
        q_ban = self.ban_query(ctx)  # (B, D)
        ban_proto = torch.matmul(q_ban, cand_emb.T) * (self.d_model ** -0.5)
        # How strongly candidate c counters our already-picked allies: C[c, ally] = -C[ally, c]
        ban_threat = (
            -F.embedding(ally_picks, self.counter_matrix[:, : self.num_champions]) * ally_v.unsqueeze(-1)
        ).sum(dim=1) / ally_v.sum(dim=-1, keepdim=True).clamp(min=1.0)
        ban_meta_score = self.ban_meta_weights(self.meta_prior[: self.num_champions]).squeeze(-1)

        ban_logits_173 = (
            ban_proto
            + self.ban_champ_bias.unsqueeze(0)
            + self.ban_threat_weight * ban_threat
            + ban_meta_score.unsqueeze(0)
        )

        # Route pick vs ban logits and append PAD column
        is_pick = (phase_1d == 1).unsqueeze(-1)
        champ_logits_173 = torch.where(is_pick, pick_logits_173, ban_logits_173)
        pad_col = torch.full((bsz, 1), -1e9, device=device, dtype=champ_logits_173.dtype)
        champ_logits = torch.cat([champ_logits_173, pad_col], dim=-1)

        if champ_availability is not None:
            avail_mask = champ_availability[:, : self.num_champions + 1] > 0.5
            champ_logits = champ_logits.masked_fill(~avail_mask, -1e9)

        # 9. End-to-End Antisymmetric Winrate Head (NO detach!)
        stats_br, stats_rb = self._compute_team_wr_stats(bp.long(), rp.long())
        wr_in_br = torch.cat([z_bp, z_rp, z_bp - z_rp, z_bp * z_rp, z_bb, z_rb, stats_br], dim=-1)
        wr_in_rb = torch.cat([z_rp, z_bp, z_rp - z_bp, z_rp * z_bp, z_rb, z_bb, stats_rb], dim=-1)
        w_vec = self.wr_champ_weight.clone()
        w_vec[self.pad_idx] = 0.0
        b_champ_wr = (F.embedding(bp.long(), w_vec.unsqueeze(-1)).squeeze(-1) * (bp != self.pad_idx).float()).sum(dim=1, keepdim=True)
        r_champ_wr = (F.embedding(rp.long(), w_vec.unsqueeze(-1)).squeeze(-1) * (rp != self.pad_idx).float()).sum(dim=1, keepdim=True)
        wr_logits = (
            self.wr_mlp_scale * (self.wr_scorer(wr_in_br) - self.wr_scorer(wr_in_rb))
            + torch.matmul(stats_br, self.wr_stats_weight).unsqueeze(-1)
            + (b_champ_wr - r_champ_wr)
            + self.blue_side_bias
        )

        return champ_logits, role_logits, wr_logits

    def predict_api(
        self, tensors: Dict[str, torch.Tensor], *, otp_penalty: float = 0.18, **kwargs: Any
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self(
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
