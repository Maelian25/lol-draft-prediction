import torch
import torch.nn as nn
import torch.nn.functional as F

from src.ML_models.utils import head_mlp


class DraftTransformer(nn.Module):
    def __init__(
        self,
        num_champions,
        num_roles,
        dim_feedforward=256,
        nhead=4,
        num_layers=2,
        dropout=0.1,
        d_model=128,
        max_steps=20,
    ) -> None:
        super().__init__()

        self.d_model = d_model
        self.pad_idx = num_champions

        # Champion, slot position, segment (bp/rp/bb/rb), step, side, and phase embeddings
        self.champ_embedding = nn.Embedding(
            num_champions + 1, d_model, padding_idx=num_champions
        )
        self.pos_embedding = nn.Embedding(20, d_model)
        self.segment_embedding = nn.Embedding(4, d_model)
        self.register_buffer(
            "segment_ids",
            torch.tensor(
                [0] * 5 + [1] * 5 + [2] * 5 + [3] * 5, dtype=torch.long
            ).unsqueeze(0),
            persistent=False,
        )

        self.step_embedding = nn.Embedding(max_steps, d_model)
        self.side_embedding = nn.Embedding(2, d_model)
        self.phase_embedding = nn.Embedding(2, d_model)
        self.roles_proj = nn.Linear(2 * num_roles, d_model)

        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        # Transformer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation=F.gelu,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.head_dropout = nn.Dropout(dropout)
        self.wr_dropout = nn.Dropout(max(dropout, 0.5))

        # Projection for [blue_syn, red_syn, counter] + side_emb
        stats_dim = max(32, d_model // 4)
        self.wr_side_emb = nn.Embedding(2, 16)
        self.stats_proj = nn.Sequential(
            nn.Linear(3 + 16, stats_dim),
            nn.GELU(),
        )

        # Separate pick and ban heads, plus role and winrate heads
        self.pick_head = head_mlp("pick", d_model, num_champions + 1)
        self.ban_head = head_mlp("ban", d_model, num_champions + 1)
        self.role_head = head_mlp("role", d_model, num_roles)
        self.wr_head = head_mlp("wr", d_model + stats_dim, 1)

    def forward(
        self,
        X_static,
        blue_picks,
        red_picks,
        blue_bans,
        red_bans,
        champ_mask,
        b_role_mask,
        r_role_mask,
        step_idx,
        side,
        phase,
    ):
        batch_size = blue_picks.size(0)

        # Canonicalize to ally vs enemy perspective for active team
        is_blue = side.view(-1, 1) == 1
        ally_p = torch.where(is_blue, blue_picks, red_picks)
        enemy_p = torch.where(is_blue, red_picks, blue_picks)
        ally_b = torch.where(is_blue, blue_bans, red_bans)
        enemy_b = torch.where(is_blue, red_bans, blue_bans)
        ally_roles = torch.where(is_blue, b_role_mask, r_role_mask).float()
        enemy_roles = torch.where(is_blue, r_role_mask, b_role_mask).float()

        # Champion sequence (Batch, 20)
        input_ids = torch.cat([ally_p, enemy_p, ally_b, enemy_b], dim=1).long()
        x = self.champ_embedding(input_ids)

        # Positional & Segment Embeddings
        positions = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
        x = x + self.pos_embedding(positions) + self.segment_embedding(self.segment_ids)

        # Step, side, phase, and open-roles conditioning
        step_emb = self.step_embedding(step_idx.long().view(-1))
        side_emb = self.side_embedding(side.long().view(-1))
        phase_emb = self.phase_embedding(phase.long().view(-1))
        roles_emb = self.roles_proj(torch.cat([ally_roles, enemy_roles], dim=1))

        cond_emb = (step_emb + side_emb + phase_emb + roles_emb).unsqueeze(1)
        x = x + step_emb.unsqueeze(1)

        # Sequence: [CLS, 20 champion slots]
        cls_tokens = self.cls_token.expand(batch_size, -1, -1) + cond_emb
        x = torch.cat((cls_tokens, x), dim=1)

        # Padding mask: never mask CLS (0), mask PAD champion slots
        prefix_pad = torch.zeros((batch_size, 1), dtype=torch.bool, device=input_ids.device)
        seq_pad = input_ids == self.pad_idx
        src_key_padding_mask = torch.cat((prefix_pad, seq_pad), dim=1)

        # Transformer
        x_out = self.transformer(x, src_key_padding_mask=src_key_padding_mask)

        # Preds from normalized CLS token
        context = self.final_norm(x_out[:, 0, :])

        # Extract [blue_syn, red_syn, counter] from X_static[:, -4:-1]
        if X_static is not None and X_static.size(1) >= 4:
            draft_stats = X_static[:, -4:-1].float()
        else:
            draft_stats = torch.zeros(
                (batch_size, 3), dtype=context.dtype, device=context.device
            )
        wr_side = self.wr_side_emb(side.long().view(-1))
        stats_feat = self.stats_proj(torch.cat([draft_stats, wr_side], dim=1))

        wr_pred = self.wr_head(
            self.wr_dropout(torch.cat([context.detach(), stats_feat], dim=1))
        )
        head_in = self.head_dropout(context)
        pick_logits = self.pick_head(head_in)
        ban_logits = self.ban_head(head_in)
        role_logits = self.role_head(head_in)

        # Select pick or ban head per sample and mask unavailable choices
        champ_logits = torch.where(phase.view(-1, 1) == 1, pick_logits, ban_logits)
        champ_logits = self.__apply_mask(champ_logits, champ_mask)

        final_role_mask = torch.where(side.view(-1, 1) == 1, b_role_mask, r_role_mask)
        role_logits = self.__apply_mask(role_logits, final_role_mask)

        return champ_logits, role_logits, wr_pred

    def __apply_mask(self, logits: torch.Tensor, mask: torch.Tensor):
        unavailable = mask == 0
        return logits.masked_fill(unavailable, -1.0e9)
