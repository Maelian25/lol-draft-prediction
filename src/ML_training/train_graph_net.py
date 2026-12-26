"""Training and evaluation pipeline for DraftGraphNet.

Evaluates apples-to-apples on the exact held-out validation split (9,941 matches /
198,820 states) used by DraftTransformer v3 (37.49% Top-10, 55.06% Role, 52.45% Late WR)
and DraftMLP v10 (36.74% Top-10, 55.11% Role, 52.57% Late WR).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import time
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from src.ML_models.draft_graph_net import DraftGraphNet
from src.ML_training.graph_data import build_or_load_graph_dataset
from src.utils.logger_config import get_logger

logger = get_logger("TrainGraphNet", "draft_training.log")


def _select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _augment_batch(
    bp: torch.Tensor,
    rp: torch.Tensor,
    bb: torch.Tensor,
    rb: torch.Tensor,
    b_roles: torch.Tensor,
    r_roles: torch.Tensor,
    side: torch.Tensor,
    y_wr: torch.Tensor,
    pad_idx: int,
):
    """Apply slot-permutation invariance + 50% Blue/Red side-swap augmentation on GPU/CPU."""
    device = bp.device
    bsz = bp.size(0)

    def _shuffle_slots(x: torch.Tensor) -> torch.Tensor:
        # Shuffle non-PAD slots while keeping PADs at the right
        noise = torch.rand(bsz, 5, device=device) + (x == pad_idx).float() * 2.0
        order = torch.argsort(noise, dim=1)
        return torch.gather(x, 1, order)

    bp = _shuffle_slots(bp)
    rp = _shuffle_slots(rp)
    bb = _shuffle_slots(bb)
    rb = _shuffle_slots(rb)

    # 50% side-swap augmentation (flips team perspective and Blue win target)
    swap = torch.rand(bsz, device=device) < 0.5
    swap_2d = swap.unsqueeze(-1)
    bp_new = torch.where(swap_2d, rp, bp)
    rp_new = torch.where(swap_2d, bp, rp)
    bb_new = torch.where(swap_2d, rb, bb)
    rb_new = torch.where(swap_2d, bb, rb)
    br_new = torch.where(swap_2d, r_roles, b_roles)
    rr_new = torch.where(swap_2d, b_roles, r_roles)
    side_new = torch.where(swap, 1 - side, side)
    wr_new = torch.where(swap, 1.0 - y_wr, y_wr)
    return bp_new, rp_new, bb_new, rb_new, br_new, rr_new, side_new, wr_new


def _masked_label_smoothed_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    avail_mask: torch.Tensor,
    sample_weights: torch.Tensor,
    smoothing: float = 0.05,
) -> torch.Tensor:
    """Weighted cross-entropy with label smoothing strictly over available champions."""
    log_probs = F.log_softmax(logits, dim=-1)
    nll = -log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

    valid = (avail_mask > 0.5).float()
    n_valid = valid.sum(dim=-1).clamp(min=1.0)
    smooth_loss = -(log_probs.masked_fill(valid < 0.5, 0.0) * valid).sum(dim=-1) / n_valid

    per_sample = (1.0 - smoothing) * nll + smoothing * smooth_loss
    return (per_sample * sample_weights).sum() / sample_weights.sum().clamp(min=1.0)


def _iter_tensor_batches(
    tensors: Dict[str, torch.Tensor],
    batch_size: int,
    device: torch.device,
    shuffle: bool = False,
    drop_last: bool = False,
):
    """Vectorized tensor batch iterator (eliminates Python per-sample DataLoader overhead)."""
    n = tensors["bp"].size(0)
    perm = torch.randperm(n) if shuffle else None
    limit = (n // batch_size) * batch_size if drop_last else n
    for start in range(0, limit, batch_size):
        end = min(start + batch_size, n)
        idx = perm[start:end] if perm is not None else slice(start, end)
        yield (
            tensors["bp"][idx].to(device, dtype=torch.long, non_blocking=True),
            tensors["rp"][idx].to(device, dtype=torch.long, non_blocking=True),
            tensors["bb"][idx].to(device, dtype=torch.long, non_blocking=True),
            tensors["rb"][idx].to(device, dtype=torch.long, non_blocking=True),
            tensors["b_roles"][idx].to(device, dtype=torch.long, non_blocking=True),
            tensors["r_roles"][idx].to(device, dtype=torch.long, non_blocking=True),
            tensors["champ_avail"][idx].to(device, dtype=torch.long, non_blocking=True),
            tensors["step"][idx].to(device, dtype=torch.long, non_blocking=True),
            tensors["side"][idx].to(device, dtype=torch.long, non_blocking=True),
            tensors["phase"][idx].to(device, dtype=torch.long, non_blocking=True),
            tensors["y_champ"][idx].to(device, dtype=torch.long, non_blocking=True),
            tensors["y_role"][idx].to(device, dtype=torch.long, non_blocking=True),
            tensors["y_wr"][idx].to(device, dtype=torch.float32, non_blocking=True),
            tensors["ban_clean"][idx].to(device, dtype=torch.float32, non_blocking=True),
        )


@torch.no_grad()
def evaluate(
    model: DraftGraphNet,
    val_tensors: Dict[str, torch.Tensor],
    batch_size: int,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total = 0
    total_pick = 0
    total_ban = 0
    total_ban_clean = 0
    total_role = 0
    total_late = 0

    top1_hits = 0
    top5_hits = 0
    top10_hits = 0
    pick_top1_hits = 0
    pick_top5_hits = 0
    pick_top10_hits = 0
    ban_top10_hits = 0
    ban_clean_top10_hits = 0
    role_hits = 0

    wr_mae_sum = 0.0
    wr_mae_late_sum = 0.0
    wr_acc_late_hits = 0
    loss_sum = 0.0

    for (
        bp, rp, bb, rb, b_roles, r_roles, champ_avail,
        step, side, phase, y_champ, y_role, y_wr, ban_clean,
    ) in _iter_tensor_batches(val_tensors, batch_size, device, shuffle=False):

        champ_logits, role_logits, wr_logits = model(
            None, bp, rp, bb, rb, champ_avail, b_roles, r_roles, step, side, phase
        )

        bsz = bp.size(0)
        total += bsz

        # Raw unweighted Val CE + Role CE + WR BCE for clean loss tracking
        c_loss = F.cross_entropy(champ_logits, y_champ)
        pick_mask = (phase == 1) & (y_role >= 0)
        r_loss = (
            F.cross_entropy(role_logits[pick_mask], y_role[pick_mask])
            if pick_mask.any()
            else torch.tensor(0.0, device=device)
        )
        w_loss = F.binary_cross_entropy_with_logits(wr_logits.squeeze(-1), y_wr)
        loss_sum += float((c_loss + r_loss + w_loss).item()) * bsz

        top10 = champ_logits.topk(10, dim=-1).indices
        t1 = (top10[:, :1] == y_champ.unsqueeze(-1)).any(dim=-1)
        t5 = (top10[:, :5] == y_champ.unsqueeze(-1)).any(dim=-1)
        t10 = (top10 == y_champ.unsqueeze(-1)).any(dim=-1)

        top1_hits += int(t1.sum().item())
        top5_hits += int(t5.sum().item())
        top10_hits += int(t10.sum().item())

        is_pick = phase == 1
        is_ban = phase == 0
        is_ban_clean = is_ban & (ban_clean > 0.5)

        total_pick += int(is_pick.sum().item())
        total_ban += int(is_ban.sum().item())
        total_ban_clean += int(is_ban_clean.sum().item())

        pick_top1_hits += int((t1 & is_pick).sum().item())
        pick_top5_hits += int((t5 & is_pick).sum().item())
        pick_top10_hits += int((t10 & is_pick).sum().item())
        ban_top10_hits += int((t10 & is_ban).sum().item())
        ban_clean_top10_hits += int((t10 & is_ban_clean).sum().item())

        if pick_mask.any():
            pred_role = role_logits[pick_mask].argmax(dim=-1)
            role_hits += int((pred_role == y_role[pick_mask]).sum().item())
            total_role += int(pick_mask.sum().item())

        wr_prob = torch.sigmoid(wr_logits.squeeze(-1))
        wr_mae_sum += float(torch.abs(wr_prob - y_wr).sum().item())

        late_mask = (phase == 1) & (step >= 16)
        if late_mask.any():
            wr_p_late = wr_prob[late_mask]
            y_wr_late = y_wr[late_mask]
            wr_mae_late_sum += float(torch.abs(wr_p_late - y_wr_late).sum().item())
            wr_acc_late_hits += int(((wr_p_late >= 0.5).float() == y_wr_late).sum().item())
            total_late += int(late_mask.sum().item())

    return {
        "val_loss": loss_sum / max(1, total),
        "val_top1": top1_hits / max(1, total),
        "val_top5": top5_hits / max(1, total),
        "val_top10": top10_hits / max(1, total),
        "val_pick_top1": pick_top1_hits / max(1, total_pick),
        "val_pick_top5": pick_top5_hits / max(1, total_pick),
        "val_pick_top10": pick_top10_hits / max(1, total_pick),
        "val_ban_top10": ban_top10_hits / max(1, total_ban),
        "val_ban_clean_top10": ban_clean_top10_hits / max(1, total_ban_clean),
        "val_role_acc": role_hits / max(1, total_role),
        "val_wr_mae": wr_mae_sum / max(1, total),
        "val_wr_mae_late": wr_mae_late_sum / max(1, total_late),
        "val_wr_acc_late": wr_acc_late_hits / max(1, total_late),
    }


def train_graph_net(
    epochs: int = 24,
    batch_size: int = 512,
    lr: float = 8e-4,
    weight_decay: float = 2e-2,
    d_model: int = 192,
    n_heads: int = 6,
    num_layers: int = 3,
    dropout: float = 0.25,
    patience: int = 6,
    run_name: str = "draft_graphnet_v1",
    device_str: str = "auto",
    rebuild_cache: bool = False,
    export_backend: bool = True,
) -> Dict[str, float]:
    device = _select_device(device_str)
    logger.info("Training DraftGraphNet (%s) on device=%s", run_name, device)

    train_tensors, val_tensors, priors = build_or_load_graph_dataset(rebuild=rebuild_cache)
    n_train = train_tensors["bp"].size(0)
    n_val = val_tensors["bp"].size(0)
    steps_per_epoch = n_train // batch_size

    model = DraftGraphNet(
        num_champions=priors.num_champions,
        num_roles=5,
        static_dim=priors.static_features.size(1),
        d_model=d_model,
        n_heads=n_heads,
        num_layers=num_layers,
        dropout=dropout,
        static_features=priors.static_features,
        synergy_matrix=priors.synergy_matrix,
        counter_matrix=priors.counter_matrix,
        role_prior=priors.role_prior,
        meta_prior=priors.meta_prior,
    ).to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "DraftGraphNet initialized | trainable_params=%s | train_states=%s | val_states=%s",
        f"{trainable_params:,}",
        f"{n_train:,}",
        f"{n_val:,}",
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = epochs * steps_per_epoch
    warmup_steps = min(1000, max(100, total_steps // 12))

    def _lr_lambda(cur_step: int) -> float:
        if cur_step < warmup_steps:
            return float(cur_step + 1) / float(warmup_steps)
        progress = (cur_step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + float(torch.cos(torch.tensor(progress * 3.14159265)).item()))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    writer = SummaryWriter(log_dir=f"runs/{run_name}")
    ckpt_dir = Path("data/GRAPHNET_checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = ckpt_dir / "best_model.pth"

    best_score = -1.0
    best_metrics: Dict[str, float] = {}
    best_epoch = 0
    no_improve = 0

    architecture_info = {
        "d_model": d_model,
        "n_heads": n_heads,
        "num_layers": num_layers,
        "dropout": dropout,
        "static_dim": int(priors.static_features.size(1)),
        "edge_types": 7,
        "winrate_head": "end-to-end antisymmetric",
        "pick_head": "role-gated prototype + pairwise syn/cnt",
    }
    hyperparams_info = {
        "batch_size": batch_size,
        "optimizer": "AdamW",
        "lr": f"{lr:.0e}",
        "weight_decay": f"{weight_decay:.0e}",
        "scheduler": "Warmup + Cosine",
        "label_smoothing": 0.05,
        "noisy_ban_weight": 0.15,
        "augmentation": "slot-shuffle + side-swap",
    }

    for epoch in range(epochs):
        t0 = time.perf_counter()
        model.train()

        tr_loss_sum = 0.0
        tr_total = 0
        tr_top1 = 0
        tr_top5 = 0
        tr_top10 = 0
        tr_role_hits = 0
        tr_role_tot = 0
        tr_wr_mae = 0.0

        for (
            bp, rp, bb, rb, b_roles, r_roles, champ_avail,
            step, side, phase, y_champ, y_role, y_wr, ban_clean,
        ) in _iter_tensor_batches(train_tensors, batch_size, device, shuffle=True, drop_last=True):

            bp, rp, bb, rb, b_roles, r_roles, side, y_wr = _augment_batch(
                bp, rp, bb, rb, b_roles, r_roles, side, y_wr, priors.pad_idx
            )

            optimizer.zero_grad(set_to_none=True)
            champ_logits, role_logits, wr_logits = model(
                None, bp, rp, bb, rb, champ_avail, b_roles, r_roles, step, side, phase
            )

            # Downweight synthetic/random missing_ban steps so clean bans drive learning
            champ_w = torch.where((phase == 0) & (ban_clean < 0.5), 0.15, 1.0)
            loss_champ = _masked_label_smoothed_ce(
                champ_logits, y_champ, champ_avail, champ_w, smoothing=0.05
            )

            pick_mask = (phase == 1) & (y_role >= 0)
            loss_role = (
                F.cross_entropy(role_logits[pick_mask], y_role[pick_mask])
                if pick_mask.any()
                else torch.tensor(0.0, device=device)
            )

            # Emphasize late-draft states for winrate supervision
            wr_w = torch.where(
                step >= 16, 1.8, torch.where(step >= 6, 0.75, 0.25)
            )
            wr_bce = F.binary_cross_entropy_with_logits(
                wr_logits.squeeze(-1), y_wr, reduction="none"
            )
            loss_wr = (wr_bce * wr_w).sum() / wr_w.sum().clamp(min=1.0)

            loss = loss_champ + 0.55 * loss_role + 1.40 * loss_wr
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            bsz = bp.size(0)
            tr_loss_sum += float(loss.item()) * bsz
            tr_total += bsz

            with torch.no_grad():
                top10 = champ_logits.topk(10, dim=-1).indices
                tr_top1 += int((top10[:, :1] == y_champ.unsqueeze(-1)).any(dim=-1).sum().item())
                tr_top5 += int((top10[:, :5] == y_champ.unsqueeze(-1)).any(dim=-1).sum().item())
                tr_top10 += int((top10 == y_champ.unsqueeze(-1)).any(dim=-1).sum().item())
                if pick_mask.any():
                    tr_role_hits += int((role_logits[pick_mask].argmax(dim=-1) == y_role[pick_mask]).sum().item())
                    tr_role_tot += int(pick_mask.sum().item())
                tr_wr_mae += float(torch.abs(torch.sigmoid(wr_logits.squeeze(-1)) - y_wr).sum().item())

        val_m = evaluate(model, val_tensors, batch_size * 2, device)
        elapsed = time.perf_counter() - t0

        tr_loss = tr_loss_sum / max(1, tr_total)
        tr_t1 = tr_top1 / max(1, tr_total)
        tr_t5 = tr_top5 / max(1, tr_total)
        tr_t10 = tr_top10 / max(1, tr_total)
        tr_r = tr_role_hits / max(1, tr_role_tot)
        tr_wm = tr_wr_mae / max(1, tr_total)

        # Log identical TensorBoard tags so /models plots DraftGraphNet alongside Transformer & MLP
        writer.add_scalar("Train/loss", tr_loss, epoch)
        writer.add_scalar("Train/acc_champ_top1", tr_t1, epoch)
        writer.add_scalar("Train/acc_champ_top5", tr_t5, epoch)
        writer.add_scalar("Train/acc_champ_top10", tr_t10, epoch)
        writer.add_scalar("Train/acc_role", tr_r, epoch)
        writer.add_scalar("Train/wr_mae", tr_wm, epoch)

        writer.add_scalar("Val/loss", val_m["val_loss"], epoch)
        writer.add_scalar("Val/acc_champ_top1", val_m["val_top1"], epoch)
        writer.add_scalar("Val/acc_champ_top5", val_m["val_top5"], epoch)
        writer.add_scalar("Val/acc_champ_top10", val_m["val_top10"], epoch)
        writer.add_scalar("Val/acc_pick_top1", val_m["val_pick_top1"], epoch)
        writer.add_scalar("Val/acc_pick_top5", val_m["val_pick_top5"], epoch)
        writer.add_scalar("Val/acc_pick_top10", val_m["val_pick_top10"], epoch)
        writer.add_scalar("Val/acc_ban_top10", val_m["val_ban_top10"], epoch)
        writer.add_scalar("Val/acc_role", val_m["val_role_acc"], epoch)
        writer.add_scalar("Val/wr_mae", val_m["val_wr_mae"], epoch)
        writer.add_scalar("Val/wr_mae_late", val_m["val_wr_mae_late"], epoch)
        writer.add_scalar("Val/wr_acc_late", val_m["val_wr_acc_late"], epoch)
        writer.flush()

        msg = (
            f"Ep {epoch + 1:02d}/{epochs} ({elapsed:.1f}s) | "
            f"Tr Loss={tr_loss:.4f} Top10={tr_t10:.2%} | "
            f"Val Top1/5/10={val_m['val_top1']:.2%}/{val_m['val_top5']:.2%}/{val_m['val_top10']:.2%} "
            f"Pick10={val_m['val_pick_top10']:.2%} Ban10={val_m['val_ban_top10']:.2%} "
            f"(CleanBan10={val_m['val_ban_clean_top10']:.2%}) "
            f"Role={val_m['val_role_acc']:.2%} LateWR={val_m['val_wr_acc_late']:.2%} "
            f"(MAE={val_m['val_wr_mae_late']:.4f})"
        )
        print(msg, flush=True)
        logger.info(msg)

        # Primary selection metric: Val Top-10 (exact benchmark metric) + tiny WR tie-breaker
        score = val_m["val_top10"]
        if score > best_score:
            best_score = score
            best_metrics = dict(val_m)
            best_epoch = epoch
            no_improve = 0
            ckpt_payload = {
                "epoch": epoch,
                "best_val_metric": float(val_m["val_top10"]),
                "best_metrics": {k: round(float(v), 4) for k, v in val_m.items()},
                "architecture": architecture_info,
                "hyperparameters": hyperparams_info,
                "run_name": run_name,
                "model_state_dict": model.state_dict(),
            }
            torch.save(ckpt_payload, best_ckpt_path)
            score_tag = int(round(val_m["val_top10"] * 10000))
            torch.save(ckpt_payload, ckpt_dir / f"best_model_{score_tag}.pth")
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info("Early stopping at epoch %d (best epoch %d: Top10=%.4f)", epoch + 1, best_epoch + 1, best_score)
                break

    writer.close()

    if export_backend and best_ckpt_path.exists():
        backend_path = Path("app/backend/models/graphnet_model.pth")
        backend_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_ckpt_path, backend_path)
        logger.info("Exported best DraftGraphNet checkpoint to %s", backend_path)

    print(
        f"\nBEST {run_name} @ Epoch {best_epoch + 1}: "
        f"Val Top-10={best_metrics.get('val_top10', 0):.2%} | "
        f"Top-5={best_metrics.get('val_top5', 0):.2%} | "
        f"Top-1={best_metrics.get('val_top1', 0):.2%} | "
        f"Role={best_metrics.get('val_role_acc', 0):.2%} | "
        f"Late WR={best_metrics.get('val_wr_acc_late', 0):.2%}",
        flush=True,
    )
    return best_metrics


def calibrate_winrate_head(
    ckpt_path: Path = Path("data/GRAPHNET_checkpoints/best_model.pth"),
    export_path: Path = Path("app/backend/models/graphnet_model.pth"),
    device_str: str = "auto",
    epochs: int = 35,
    lr: float = 1e-3,
    weight_decay: float = 5e-2,
) -> Dict[str, float]:
    """Fine-tune only wr_scorer + blue_side_bias on un-swapped late-draft states (backbone frozen)."""
    device = _select_device(device_str)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ck.get("architecture", {})
    train_tensors, val_tensors, priors = build_or_load_graph_dataset(rebuild=False)

    model = DraftGraphNet(
        num_champions=priors.num_champions,
        num_roles=5,
        static_dim=int(arch.get("static_dim", priors.static_features.size(1))),
        d_model=int(arch.get("d_model", 160)),
        n_heads=int(arch.get("n_heads", 4)),
        num_layers=int(arch.get("num_layers", 3)),
        dropout=float(arch.get("dropout", 0.25)),
    ).to(device)
    model.load_state_dict(ck["model_state_dict"], strict=False)
    model.eval()

    @torch.no_grad()
    def _extract_wr_features(tensors: Dict[str, torch.Tensor], min_step: int):
        mask = (tensors["phase"] == 1) & (tensors["step"] >= min_step)
        sub = {k: v[mask] for k, v in tensors.items()}
        br_list, rb_list, bp_list, rp_list, y_list, st_list = [], [], [], [], [], []
        all_emb = model._encode_all_champions()
        kind_ids = torch.tensor([0] * 10 + [1] * 10, device=device, dtype=torch.long).unsqueeze(0)
        slot_ids = torch.arange(5, device=device).repeat(4).unsqueeze(0)

        for (
            bp, rp, bb, rb, b_roles, r_roles, _avail,
            step, side, phase, _yc, _yr, y_wr, _bc,
        ) in _iter_tensor_batches(sub, 2048, device, shuffle=False):
            nodes = torch.cat([bp, rp, bb, rb], dim=1)
            valid_mask = nodes != model.pad_idx
            h = (all_emb[nodes] + model.node_kind_emb(kind_ids) + model.slot_emb(slot_ids)) * valid_mask.unsqueeze(-1).float()
            is_blue = (side == 1).unsqueeze(-1)
            ally_roles = torch.where(is_blue, b_roles, r_roles).float()
            enemy_roles = torch.where(is_blue, r_roles, b_roles).float()
            cond = model.cond_proj(
                torch.cat([model.step_emb(step.clamp(0, 19)), model.phase_emb(phase), ally_roles, enemy_roles], dim=-1)
            )
            ep = model._build_edge_priors(nodes)
            for layer in model.layers:
                h = layer(h, cond, valid_mask, model.edge_types, ep)
            z_bp = model.pool_pick(h[:, 0:5], valid_mask[:, 0:5])
            z_rp = model.pool_pick(h[:, 5:10], valid_mask[:, 5:10])
            z_bb = model.pool_ban(h[:, 10:15], valid_mask[:, 10:15])
            z_rb = model.pool_ban(h[:, 15:20], valid_mask[:, 15:20])
            s_br, s_rb = model._compute_team_wr_stats(bp, rp)
            br_list.append(torch.cat([z_bp, z_rp, z_bp - z_rp, z_bp * z_rp, z_bb, z_rb, s_br], dim=-1).cpu())
            rb_list.append(torch.cat([z_rp, z_bp, z_rp - z_bp, z_rp * z_bp, z_rb, z_bb, s_rb], dim=-1).cpu())
            bp_list.append(bp.cpu())
            rp_list.append(rp.cpu())
            y_list.append(y_wr.cpu())
            st_list.append(step.cpu())

        return (
            torch.cat(br_list),
            torch.cat(rb_list),
            torch.cat(bp_list),
            torch.cat(rp_list),
            torch.cat(y_list),
            torch.cat(st_list),
        )

    print("Extracting frozen graph readouts for Winrate Head calibration...", flush=True)
    tr_br, tr_rb, tr_bp, tr_rp, tr_y, tr_st = _extract_wr_features(train_tensors, min_step=10)
    va_br, va_rb, va_bp, va_rp, va_y, _ = _extract_wr_features(val_tensors, min_step=16)

    # Freeze backbone; optimize wr_scorer + wr_champ_weight + blue_side_bias
    for p in model.parameters():
        p.requires_grad = False
    for p in model.wr_scorer.parameters():
        p.requires_grad = True
    model.wr_champ_weight.requires_grad = True
    model.blue_side_bias.requires_grad = True

    emp_blue_wr = float(tr_y.mean().item())
    with torch.no_grad():
        model.blue_side_bias.fill_(float(torch.logit(torch.tensor(emp_blue_wr)).item()))
        model.wr_champ_weight.zero_()

    opt = torch.optim.AdamW(
        [
            {"params": list(model.wr_scorer.parameters()), "lr": lr, "weight_decay": weight_decay},
            {"params": [model.wr_champ_weight], "lr": lr * 4.0, "weight_decay": 1e-1},
            {"params": [model.blue_side_bias], "lr": lr, "weight_decay": 0.0},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.05)

    def _wr_forward(br_t, rb_t, bp_t, rp_t):
        w_vec = model.wr_champ_weight.clone()
        w_vec[model.pad_idx] = 0.0
        b_c = (F.embedding(bp_t, w_vec.unsqueeze(-1)).squeeze(-1) * (bp_t != model.pad_idx).float()).sum(dim=1)
        r_c = (F.embedding(rp_t, w_vec.unsqueeze(-1)).squeeze(-1) * (rp_t != model.pad_idx).float()).sum(dim=1)
        return (model.wr_scorer(br_t) - model.wr_scorer(rb_t) + model.blue_side_bias).squeeze(-1) + (b_c - r_c)

    best_wr_acc = -1.0
    best_wr_mae = 1.0
    best_wr_state = None
    bsz = 2048
    n_tr = tr_br.size(0)
    va_br_d, va_rb_d = va_br.to(device), va_rb.to(device)
    va_bp_d, va_rp_d, va_y_d = va_bp.to(device), va_rp.to(device), va_y.to(device)

    for ep in range(epochs):
        model.wr_scorer.train()
        perm = torch.randperm(n_tr)
        for s in range(0, n_tr, bsz):
            idx = perm[s : s + bsz]
            br = tr_br[idx].to(device)
            rb = tr_rb[idx].to(device)
            bp_b = tr_bp[idx].to(device)
            rp_b = tr_rp[idx].to(device)
            yy = tr_y[idx].to(device)
            w = torch.where(tr_st[idx].to(device) >= 16, 1.8, 0.7)
            opt.zero_grad(set_to_none=True)
            logits = _wr_forward(br, rb, bp_b, rp_b)
            loss = (F.binary_cross_entropy_with_logits(logits, yy, reduction="none") * w).sum() / w.sum()
            loss.backward()
            nn.utils.clip_grad_norm_(list(model.wr_scorer.parameters()) + [model.wr_champ_weight], 1.0)
            opt.step()
        sched.step()

        model.wr_scorer.eval()
        with torch.no_grad():
            v_logits = _wr_forward(va_br_d, va_rb_d, va_bp_d, va_rp_d)
            v_prob = torch.sigmoid(v_logits)
            v_acc = float(((v_prob >= 0.5).float() == va_y_d).float().mean().item())
            v_mae = float(torch.abs(v_prob - va_y_d).mean().item())
        if v_acc > best_wr_acc or (abs(v_acc - best_wr_acc) < 1e-4 and v_mae < best_wr_mae):
            best_wr_acc = v_acc
            best_wr_mae = v_mae
            best_wr_state = {
                "wr_scorer": {k: v.detach().cpu().clone() for k, v in model.wr_scorer.state_dict().items()},
                "wr_champ_weight": model.wr_champ_weight.detach().cpu().clone(),
                "blue_side_bias": model.blue_side_bias.detach().cpu().clone(),
            }
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"WR Calib Ep {ep + 1:02d}/{epochs} | Val LateWR={v_acc:.2%} MAE={v_mae:.4f} (best={best_wr_acc:.2%})", flush=True)

    if best_wr_state is not None:
        model.wr_scorer.load_state_dict({k: v.to(device) for k, v in best_wr_state["wr_scorer"].items()})
        with torch.no_grad():
            model.wr_champ_weight.copy_(best_wr_state["wr_champ_weight"].to(device))
            model.blue_side_bias.copy_(best_wr_state["blue_side_bias"].to(device))

    final_m = evaluate(model, val_tensors, 2048, device)
    print(
        f"\nCALIBRATED DraftGraphNet FULL VAL (198,820 states): "
        f"Top1={final_m['val_top1']:.2%} | Top5={final_m['val_top5']:.2%} | Top10={final_m['val_top10']:.2%} | "
        f"Pick10={final_m['val_pick_top10']:.2%} | CleanBan10={final_m['val_ban_clean_top10']:.2%} | "
        f"Role={final_m['val_role_acc']:.2%} | LateWR={final_m['val_wr_acc_late']:.2%} (MAE={final_m['val_wr_mae_late']:.4f})",
        flush=True,
    )

    ck["model_state_dict"] = model.state_dict()
    ck["best_val_metric"] = float(final_m["val_top10"])
    ck["best_metrics"] = {k: round(float(v), 4) for k, v in final_m.items()}
    torch.save(ck, ckpt_path)
    export_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ckpt_path, export_path)
    print(f"Exported calibrated checkpoint -> {export_path}", flush=True)
    return final_m


def main():
    parser = argparse.ArgumentParser(description="Train DraftGraphNet on cleaned LoL draft data.")
    parser.add_argument("--calibrate-wr-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--weight-decay", type=float, default=2e-2)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--n-heads", type=int, default=6)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--run-name", type=str, default="draft_graphnet_v1")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--no-export", action="store_true")
    args = parser.parse_args()

    if args.calibrate_wr_only:
        calibrate_winrate_head(device_str=args.device)
        return

    train_graph_net(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        d_model=args.d_model,
        n_heads=args.n_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
        patience=args.patience,
        run_name=args.run_name,
        device_str=args.device,
        rebuild_cache=args.rebuild,
        export_backend=not args.no_export,
    )


if __name__ == "__main__":
    main()
