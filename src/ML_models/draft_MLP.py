import math
import torch
import torch.nn as nn
from src.ML_models.utils import head_mlp
from src.utils.logger_config import get_logger


class ResidualBlock(nn.Module):
    """
    Residual block to allow modle to be deep without losing too much info

    Structure : Input -> [Linear -> BN -> GELU -> Dropout]
                      -> [Linear -> BN] + Input
                      -> Gelu
    """

    def __init__(self, hidden_dim, dropout=0.3) -> None:
        super(ResidualBlock, self).__init__()

        self.linear1 = nn.Linear(hidden_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)

        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()

    def forward(self, x):
        residual = x
        output = self.linear1(x)
        output = self.bn1(output)
        output = self.activation(output)
        output = self.dropout(output)

        output = self.linear2(output)
        output = self.bn2(output)

        output += residual
        output = self.activation(output)

        return output


class DraftMLPModel(nn.Module):
    """
    MLP Model using only linear layers

    First model to try and see if the model can learn how to draft
    """

    def __init__(
        self,
        num_champions,
        num_roles,
        mode,
        hidden_dim=512,
        dropout=0.15,
        input_dim=0,
        num_res_blocks=1,
        embed_size=64,
        step_embed_size=16,
        max_steps=20,
    ) -> None:
        super().__init__()

        self.logger = get_logger(self.__class__.__name__, "draft_training.log")

        self.mode = mode
        self.team_size = num_roles
        self.num_champions = num_champions
        self.embed_size = embed_size
        self.step_embed_size = step_embed_size
        self.side_embed_size = step_embed_size
        self.phase_embed_size = step_embed_size
        self.max_steps = max_steps
        self.dropout = dropout

        if mode == "learnable":
            self.__init_embeddings()

            # ally/enemy picks & bans (sum+mean each = 8*E) + ally-enemy diff/prod (2*E) + cond + masks + stats
            input_dim = (
                10 * embed_size
                + step_embed_size
                + self.side_embed_size
                + self.phase_embed_size
                + 2 * num_roles
                + 3
            )

        self.logger.info(f"Input dim using {mode} mode : {input_dim}")

        # Backbone (shared representation)
        self.input_projection = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [ResidualBlock(hidden_dim, dropout) for _ in range(num_res_blocks)]
        )
        self.head_dropout = nn.Dropout(dropout)

        self.pick_head = head_mlp("pick", hidden_dim, num_champions + 1)
        self.ban_head = head_mlp("ban", hidden_dim, num_champions + 1)

        self.role_head = head_mlp("role", hidden_dim, num_roles)
        wr_stats_dim = 32
        self.wr_stats_proj = nn.Sequential(
            nn.Linear(3 + self.side_embed_size, wr_stats_dim),
            nn.GELU(),
        )
        self.wr_dropout = nn.Dropout(max(dropout, 0.5))
        self.wr_head = head_mlp("wr", hidden_dim + wr_stats_dim, 1)

        # Initialize weights sensibly
        self.__init_weights()

    def forward(
        self,
        X_static,
        bp,
        rp,
        bb,
        rb,
        champ_mask,
        b_role_mask,
        r_role_mask,
        step,
        side,
        phase,
    ):

        if X_static is not None and X_static.size(1) >= 4:
            draft_stats = X_static[:, -4:-1].float()
        else:
            draft_stats = torch.zeros(
                (bp.size(0), 3), dtype=torch.float32, device=bp.device
            )

        if self.mode == "learnable":
            is_blue = side == 1
            ally_p = torch.where(is_blue, bp, rp)
            enemy_p = torch.where(is_blue, rp, bp)
            ally_b = torch.where(is_blue, bb, rb)
            enemy_b = torch.where(is_blue, rb, bb)
            ally_roles = torch.where(is_blue, b_role_mask, r_role_mask).float()
            enemy_roles = torch.where(is_blue, r_role_mask, b_role_mask).float()

            ap_emb = self._pool_group(ally_p)
            ep_emb = self._pool_group(enemy_p)
            ab_emb = self._pool_group(ally_b)
            eb_emb = self._pool_group(enemy_b)
            ap_mean = ap_emb[:, self.embed_size :]
            ep_mean = ep_emb[:, self.embed_size :]
            team_diff = ap_mean - ep_mean
            team_prod = ap_mean * ep_mean
            step_emb = self.step_embedding(step.long())
            side_embed = self.side_embedding(side.squeeze(1))
            phase_emb = self.phase_embedding(phase.long())

            X = torch.cat(
                [
                    ap_emb,
                    ep_emb,
                    ab_emb,
                    eb_emb,
                    team_diff,
                    team_prod,
                    side_embed,
                    step_emb,
                    phase_emb,
                    ally_roles,
                    enemy_roles,
                    draft_stats,
                ],
                dim=1,
            )

        else:
            side_embed = torch.zeros(
                (bp.size(0), self.side_embed_size), dtype=X_static.dtype, device=X_static.device
            )
            X = X_static

        out = self.input_projection(X)
        for block in self.blocks:
            out = block(out)

        head_in = self.head_dropout(out)
        pick_logits = self.pick_head(head_in)
        ban_logits = self.ban_head(head_in)
        role_logits = self.role_head(head_in)
        wr_stats = self.wr_stats_proj(torch.cat([draft_stats, side_embed], dim=1))
        winrate = self.wr_head(self.wr_dropout(torch.cat([out.detach(), wr_stats], dim=1)))

        champ_logits = torch.where(phase.unsqueeze(1) == 1, pick_logits, ban_logits)
        champ_logits = self.__apply_mask(champ_logits, champ_mask)

        role_mask = torch.where(
            side == 1,
            b_role_mask,
            r_role_mask,
        )

        role_logits = self.__apply_mask(role_logits, role_mask)

        return champ_logits, role_logits, winrate

    def __init_weights(self):
        # Kaiming for linear layers, normal for embeddings
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                if m.bias is not None:
                    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(m.weight)
                    bound = 1 / math.sqrt(fan_in)
                    nn.init.uniform_(m.bias, -bound, bound)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)

    def __init_embeddings(self):
        self.champ_embedding = nn.Embedding(
            self.num_champions + 1,
            self.embed_size,
            padding_idx=self.num_champions,
        )

        self.step_embedding = nn.Embedding(self.max_steps, self.step_embed_size)
        self.side_embedding = nn.Embedding(2, self.side_embed_size)
        self.phase_embedding = nn.Embedding(2, self.phase_embed_size)

    def _pool_group(self, ids: torch.Tensor) -> torch.Tensor:
        """Compute permutation-invariant sum and mean pooling over non-padding slots."""
        emb = self.champ_embedding(ids)
        valid = (ids != self.num_champions).unsqueeze(-1).float()
        emb = emb * valid
        sum_pool = emb.sum(dim=1)
        counts = valid.sum(dim=1).clamp(min=1.0)
        mean_pool = sum_pool / counts
        return torch.cat([sum_pool, mean_pool], dim=1)

    def __apply_mask(self, logits: torch.Tensor, mask: torch.Tensor):

        unavailable = mask == 0

        logits = logits.masked_fill(unavailable, -1.0e9)

        return logits
