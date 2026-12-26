"""Training & evaluation pipeline for DraftOracleNet v2 (Factorized Role-Expert + PMI).

Reports BOTH:
1. Apples-to-apples unconditional metrics on the exact legacy val split (198,820 states):
   - Val Top-1 / Top-5 / Top-10, Pick10, Ban10, CleanBan10, Role Acc, Late WR Acc, Val CE Loss
2. Role-conditioned Champ Select metrics (real-world UX when the player picks a lane):
   - RolePick Top-1 / Top-5 / Top-10 (target = champion given true role!)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import time
from typing import Dict

import numpy as np
from sklearn.linear_model import LogisticRegression
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from src.ML_models.draft_oracle_net import DraftOracleNet
from src.ML_training.oracle_data import build_or_load_oracle_dataset
from src.utils.logger_config import get_logger

logger = get_logger("TrainOracleNet", "draft_training.log")


def _select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _iter_batches(tensors: Dict[str, torch.Tensor], batch_size: int, device: torch.device, shuffle: bool = False):
    n = tensors["bp"].size(0)
    perm = torch.randperm(n) if shuffle else None
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        idx = perm[s:e] if perm is not None else slice(s, e)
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


def _augment(bp, rp, bb, rb, b_roles, r_roles, side, y_wr, pad_idx: int):
    dev = bp.device
    bsz = bp.size(0)

    def _shuf(x):
        noise = torch.rand(bsz, 5, device=dev) + (x == pad_idx).float() * 2.0
        return torch.gather(x, 1, torch.argsort(noise, dim=1))

    bp, rp, bb, rb = _shuf(bp), _shuf(rp), _shuf(bb), _shuf(rb)
    swap = (torch.rand(bsz, device=dev) < 0.5).unsqueeze(-1)
    bp_n = torch.where(swap, rp, bp)
    rp_n = torch.where(swap, bp, rp)
    bb_n = torch.where(swap, rb, bb)
    rb_n = torch.where(swap, bb, rb)
    br_n = torch.where(swap, r_roles, b_roles)
    rr_n = torch.where(swap, b_roles, r_roles)
    s_n = torch.where(swap.squeeze(-1), 1 - side, side)
    wr_n = torch.where(swap.squeeze(-1), 1.0 - y_wr, y_wr)
    return bp_n, rp_n, bb_n, rb_n, br_n, rr_n, s_n, wr_n


@torch.no_grad()
def evaluate_oracle(
    model: DraftOracleNet,
    val_tensors: Dict[str, torch.Tensor],
    batch_size: int,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total = total_pick = total_ban = total_ban_clean = total_role = total_late = 0
    t1_hits = t5_hits = t10_hits = 0
    p10_hits = b10_hits = bc10_hits = 0
    rp1_hits = rp5_hits = rp10_hits = 0
    role_hits = 0
    wr_late_hits = 0
    wr_mae_sum = wr_mae_late_sum = 0.0
    loss_ce_sum = role_ce_sum = wr_bce_sum = 0.0
    role_loss_cnt = 0

    for (
        bp, rp, bb, rb, b_roles, r_roles, champ_avail,
        step, side, phase, y_champ, y_role, y_wr, ban_clean,
    ) in _iter_batches(val_tensors, batch_size, device, shuffle=False):
        pick_by_role, ban_logits, role_logits, wr_logits = model.forward_role_experts(
            bp, rp, bb, rb, champ_avail, b_roles, r_roles, step, side, phase
        )
        bsz = bp.size(0)
        total += bsz

        # Marginalize P(c | draft) = sum_r P(r | draft) * P(c | draft, r)
        role_logp = F.log_softmax(role_logits, dim=-1)
        champ_logp_r = F.log_softmax(pick_by_role, dim=-1)
        pick_logits_c = torch.logsumexp(role_logp.unsqueeze(-1) + champ_logp_r, dim=1)
        is_pick = phase == 1
        is_ban = phase == 0
        champ_logits = torch.where(is_pick.unsqueeze(-1), pick_logits_c, ban_logits)

        loss_ce_sum += float(F.cross_entropy(champ_logits, y_champ).item()) * bsz
        wr_bce_sum += float(F.binary_cross_entropy_with_logits(wr_logits.squeeze(-1), y_wr).item()) * bsz

        top10 = champ_logits.topk(10, dim=-1).indices
        t1 = (top10[:, :1] == y_champ.unsqueeze(-1)).any(dim=-1)
        t5 = (top10[:, :5] == y_champ.unsqueeze(-1)).any(dim=-1)
        t10 = (top10 == y_champ.unsqueeze(-1)).any(dim=-1)
        t1_hits += int(t1.sum().item())
        t5_hits += int(t5.sum().item())
        t10_hits += int(t10.sum().item())

        total_pick += int(is_pick.sum().item())
        total_ban += int(is_ban.sum().item())
        p10_hits += int((t10 & is_pick).sum().item())
        b10_hits += int((t10 & is_ban).sum().item())

        is_bc = is_ban & (ban_clean > 0.5)
        total_ban_clean += int(is_bc.sum().item())
        bc10_hits += int((t10 & is_bc).sum().item())

        # Role-conditioned Pick metrics (real-world Champ Select when user chooses their lane!)
        pm = is_pick & (y_role >= 0) & (y_role < 5)
        if pm.any():
            rl = role_logits[pm]
            yr = y_role[pm]
            role_ce_sum += float(F.cross_entropy(rl, yr).item()) * int(pm.sum().item())
            role_loss_cnt += int(pm.sum().item())
            role_hits += int((rl.argmax(dim=-1) == yr).sum().item())
            total_role += int(pm.sum().item())

            pr_logits = pick_by_role[pm, yr]  # exact expert for true role
            yc_p = y_champ[pm].unsqueeze(-1)
            rpt10 = pr_logits.topk(10, dim=-1).indices
            rp1_hits += int((rpt10[:, :1] == yc_p).any(dim=-1).sum().item())
            rp5_hits += int((rpt10[:, :5] == yc_p).any(dim=-1).sum().item())
            rp10_hits += int((rpt10 == yc_p).any(dim=-1).sum().item())

        wr_p = torch.sigmoid(wr_logits.squeeze(-1))
        wr_mae_sum += float(torch.abs(wr_p - y_wr).sum().item())
        lm = is_pick & (step >= 16)
        if lm.any():
            wp_l = wr_p[lm]
            y_l = y_wr[lm]
            wr_mae_late_sum += float(torch.abs(wp_l - y_l).sum().item())
            wr_late_hits += int(((wp_l >= 0.5).float() == y_l).sum().item())
            total_late += int(lm.sum().item())

    return {
        "val_loss": (loss_ce_sum / max(1, total)) + (role_ce_sum / max(1, role_loss_cnt)) + (wr_bce_sum / max(1, total)),
        "val_champ_ce": loss_ce_sum / max(1, total),
        "val_top1": t1_hits / max(1, total),
        "val_top5": t5_hits / max(1, total),
        "val_top10": t10_hits / max(1, total),
        "val_pick_top10": p10_hits / max(1, total_pick),
        "val_ban_top10": b10_hits / max(1, total_ban),
        "val_ban_clean_top10": bc10_hits / max(1, total_ban_clean),
        "val_role_pick_top1": rp1_hits / max(1, total_role),
        "val_role_pick_top5": rp5_hits / max(1, total_role),
        "val_role_pick_top10": rp10_hits / max(1, total_role),
        "val_role_acc": role_hits / max(1, total_role),
        "val_wr_mae": wr_mae_sum / max(1, total),
        "val_wr_mae_late": wr_mae_late_sum / max(1, total_late),
        "val_wr_acc_late": wr_late_hits / max(1, total_late),
    }


def _fit_calibrated_wr_head(model: DraftOracleNet, train_tensors: Dict[str, torch.Tensor]):
    """Fit exact antisymmetric L2 LogisticRegression on clean train late-draft stats."""
    device_cpu = torch.device("cpu")
    lm = (train_tensors["phase"] == 1) & (train_tensors["step"] >= 16)
    bp = train_tensors["bp"][lm].long()
    rp = train_tensors["rp"][lm].long()
    y = train_tensors["y_wr"][lm].numpy()

    syn = model.synergy_eb.cpu().numpy()
    cnt = model.counter_eb.cpu().numpy()
    wrp = model.champ_eb_wr.cpu().numpy()
    pad = model.pad_idx
    bp_n, rp_n = bp.numpy(), rp.numpy()

    n = len(y)
    X = np.zeros((n, 2), dtype=np.float32)  # [b_syn - r_syn, br_cnt] (no collinear wr_prior)
    for i in range(n):
        b = bp_n[i][bp_n[i] < pad]
        r = rp_n[i][rp_n[i] < pad]
        bs = syn[np.ix_(b, b)].sum() / max(1, len(b) * (len(b) - 1)) if len(b) >= 2 else 0.0
        rs = syn[np.ix_(r, r)].sum() / max(1, len(r) * (len(r) - 1)) if len(r) >= 2 else 0.0
        bc = cnt[np.ix_(b, r)].mean() if (len(b) > 0 and len(r) > 0) else 0.0
        X[i, 0] = bs - rs
        X[i, 1] = bc

    clf = LogisticRegression(C=0.5, max_iter=500).fit(X, y)
    w0, w1 = float(clf.coef_[0][0]), float(clf.coef_[0][1])
    bias = float(clf.intercept_[0])
    with torch.no_grad():
        model.wr_stats_weight.copy_(torch.tensor([w0, w1, 0.0], device=model.wr_stats_weight.device))
        model.blue_side_bias.fill_(bias)
    logger.info("Calibrated Oracle WR head: w_syn=%.3f w_cnt=%.3f bias=%.4f", w0, w1, bias)


def train_oracle_net(
    epochs: int = 20,
    batch_size: int = 1024,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-2,
    d_emb: int = 128,
    hidden_dim: int = 384,
    num_blocks: int = 3,
    dropout: float = 0.28,
    patience: int = 5,
    run_name: str = "draft_oracle_v2",
    device_str: str = "auto",
    rebuild_cache: bool = False,
    export_backend: bool = True,
    select_metric: str = "val_top10",
) -> Dict[str, float]:
    device = _select_device(device_str)
    logger.info("Training DraftOracleNet (%s) on device=%s", run_name, device)

    train_tensors, val_tensors, priors = build_or_load_oracle_dataset(rebuild=rebuild_cache)
    model = DraftOracleNet(
        num_champions=priors.num_champions,
        num_roles=5,
        d_emb=d_emb,
        hidden_dim=hidden_dim,
        num_blocks=num_blocks,
        dropout=dropout,
        priors=priors,
    ).to(device)

    _fit_calibrated_wr_head(model, train_tensors)
    # Keep WR head parameters fixed at their optimal calibrated L2 solution
    model.wr_stats_weight.requires_grad = False
    model.blue_side_bias.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "DraftOracleNet initialized | trainable_params=%s | train=%s | val=%s",
        f"{trainable:,}", f"{train_tensors['bp'].size(0):,}", f"{val_tensors['bp'].size(0):,}",
    )

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    steps_per_ep = (train_tensors["bp"].size(0) + batch_size - 1) // batch_size
    total_steps = epochs * steps_per_ep
    warmup = min(800, max(100, total_steps // 12))

    def _lr_lam(cur: int) -> float:
        if cur < warmup:
            return float(cur + 1) / float(warmup)
        p = (cur - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + float(torch.cos(torch.tensor(p * 3.14159265)).item()))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lam)
    writer = SummaryWriter(log_dir=f"runs/{run_name}")
    ckpt_dir = Path("data/ORACLE_checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_path = ckpt_dir / "best_model.pth"

    arch_info = {
        "d_emb": d_emb,
        "hidden_dim": hidden_dim,
        "num_blocks": num_blocks,
        "dropout": dropout,
        "factorization": "sum_r P(r|draft) * P(c|draft,r)",
        "priors": "Role + Ally/Enemy/Ban PMI + EB Syn/Cnt",
        "winrate_head": "calibrated antisymmetric LogReg",
    }
    hp_info = {
        "batch_size": batch_size,
        "optimizer": "AdamW",
        "lr": f"{lr:.1e}",
        "weight_decay": f"{weight_decay:.0e}",
        "scheduler": "Warmup + Cosine",
        "noisy_ban_weight": 0.15,
        "augmentation": "slot-shuffle + side-swap",
    }

    best_score = -1.0
    best_metrics: Dict[str, float] = {}
    best_epoch = 0
    no_imp = 0

    for ep in range(epochs):
        t0 = time.perf_counter()
        model.train()
        tr_loss = 0.0
        tr_cnt = 0

        for (
            bp, rp, bb, rb, b_roles, r_roles, champ_avail,
            step, side, phase, y_champ, y_role, y_wr, ban_clean,
        ) in _iter_batches(train_tensors, batch_size, device, shuffle=True):
            bp, rp, bb, rb, b_roles, r_roles, side, y_wr = _augment(
                bp, rp, bb, rb, b_roles, r_roles, side, y_wr, priors.pad_idx
            )
            opt.zero_grad(set_to_none=True)
            pick_by_role, ban_logits, role_logits, _ = model.forward_role_experts(
                bp, rp, bb, rb, champ_avail, b_roles, r_roles, step, side, phase
            )

            # 1. Exact role-conditioned pick loss (teaches each lane expert!)
            pm = (phase == 1) & (y_role >= 0) & (y_role < 5)
            if pm.any():
                pr_logits = pick_by_role[pm, y_role[pm]]
                loss_pick_role = F.cross_entropy(pr_logits, y_champ[pm])
                loss_role = F.cross_entropy(role_logits[pm], y_role[pm])
                # Also marginal pick CE for crisp unconditional probabilities
                rl_lp = F.log_softmax(role_logits[pm], dim=-1)
                cl_r = F.log_softmax(pick_by_role[pm], dim=-1)
                marg_logits = torch.logsumexp(rl_lp.unsqueeze(-1) + cl_r, dim=1)
                loss_pick_marg = F.cross_entropy(marg_logits, y_champ[pm])
            else:
                loss_pick_role = loss_role = loss_pick_marg = torch.tensor(0.0, device=device)

            # 2. Clean-weighted ban loss
            bm = phase == 0
            if bm.any():
                bw = torch.where(ban_clean[bm] > 0.5, 1.0, 0.15)
                b_ce = F.cross_entropy(ban_logits[bm], y_champ[bm], reduction="none")
                loss_ban = (b_ce * bw).sum() / bw.sum().clamp(min=1.0)
            else:
                loss_ban = torch.tensor(0.0, device=device)

            loss = 0.7 * loss_pick_role + 0.5 * loss_pick_marg + 0.8 * loss_ban + 0.5 * loss_role
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            tr_loss += float(loss.item()) * bp.size(0)
            tr_cnt += bp.size(0)

        vm = evaluate_oracle(model, val_tensors, batch_size * 2, device)
        dt = time.perf_counter() - t0

        writer.add_scalar("Train/loss", tr_loss / max(1, tr_cnt), ep)
        writer.add_scalar("Val/loss", vm["val_loss"], ep)
        writer.add_scalar("Val/acc_champ_top1", vm["val_top1"], ep)
        writer.add_scalar("Val/acc_champ_top5", vm["val_top5"], ep)
        writer.add_scalar("Val/acc_champ_top10", vm["val_top10"], ep)
        writer.add_scalar("Val/acc_pick_top10", vm["val_pick_top10"], ep)
        writer.add_scalar("Val/acc_ban_top10", vm["val_ban_top10"], ep)
        writer.add_scalar("Val/acc_role_pick_top10", vm["val_role_pick_top10"], ep)
        writer.add_scalar("Val/acc_role", vm["val_role_acc"], ep)
        writer.add_scalar("Val/wr_mae", vm["val_wr_mae"], ep)
        writer.add_scalar("Val/wr_mae_late", vm["val_wr_mae_late"], ep)
        writer.add_scalar("Val/wr_acc_late", vm["val_wr_acc_late"], ep)
        writer.flush()

        msg = (
            f"Ep {ep + 1:02d}/{epochs} ({dt:.1f}s) | TrLoss={tr_loss/max(1,tr_cnt):.4f} | "
            f"ValCE={vm['val_champ_ce']:.3f} Top1/5/10={vm['val_top1']:.2%}/{vm['val_top5']:.2%}/{vm['val_top10']:.2%} | "
            f"Pick10={vm['val_pick_top10']:.2%} RolePick10={vm['val_role_pick_top10']:.2%} (RolePick5={vm['val_role_pick_top5']:.2%}) | "
            f"CleanBan10={vm['val_ban_clean_top10']:.2%} Role={vm['val_role_acc']:.2%} LateWR={vm['val_wr_acc_late']:.2%}"
        )
        print(msg, flush=True)
        logger.info(msg)

        score = vm.get(select_metric, vm["val_top10"])
        if score > best_score:
            best_score = score
            best_metrics = dict(vm)
            best_epoch = ep
            no_imp = 0
            payload = {
                "epoch": ep,
                "best_val_metric": float(vm["val_top10"]),
                "best_metrics": {k: round(float(v), 4) for k, v in vm.items()},
                "architecture": arch_info,
                "hyperparameters": hp_info,
                "run_name": run_name,
                "model_state_dict": model.state_dict(),
            }
            torch.save(payload, best_path)
            torch.save(payload, ckpt_dir / f"best_model_{int(round(vm['val_top10']*10000))}.pth")
        else:
            no_imp += 1
            if no_imp >= patience:
                logger.info("Early stopping @ ep %d (best ep %d: Top10=%.4f)", ep + 1, best_epoch + 1, best_score)
                break

    writer.close()

    if export_backend and best_path.exists():
        dst = Path("app/backend/models/oracle_model.pth")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_path, dst)
        logger.info("Exported best DraftOracleNet checkpoint to %s", dst)

    print(
        f"\nBEST {run_name} @ Epoch {best_epoch + 1}: "
        f"Top1={best_metrics.get('val_top1',0):.2%} | Top5={best_metrics.get('val_top5',0):.2%} | "
        f"Top10={best_metrics.get('val_top10',0):.2%} | Pick10={best_metrics.get('val_pick_top10',0):.2%} | "
        f"RolePick10={best_metrics.get('val_role_pick_top10',0):.2%} | CleanBan10={best_metrics.get('val_ban_clean_top10',0):.2%} | "
        f"Role={best_metrics.get('val_role_acc',0):.2%} | LateWR={best_metrics.get('val_wr_acc_late',0):.2%} | "
        f"ValCE={best_metrics.get('val_champ_ce',0):.4f}",
        flush=True,
    )
    return best_metrics


def main():
    p = argparse.ArgumentParser(description="Train DraftOracleNet v2.")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--weight-decay", type=float, default=2e-2)
    p.add_argument("--d-emb", type=int, default=128)
    p.add_argument("--hidden-dim", type=int, default=384)
    p.add_argument("--num-blocks", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.28)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--run-name", type=str, default="draft_oracle_v2")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--no-export", action="store_true")
    p.add_argument("--select-metric", type=str, default="val_top10", choices=["val_top10", "val_role_pick_top10", "val_pick_top10"])
    args = p.parse_args()
    train_oracle_net(
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        weight_decay=args.weight_decay, d_emb=args.d_emb, hidden_dim=args.hidden_dim,
        num_blocks=args.num_blocks, dropout=args.dropout, patience=args.patience,
        run_name=args.run_name, device_str=args.device, rebuild_cache=args.rebuild,
        export_backend=not args.no_export, select_metric=args.select_metric,
    )


if __name__ == "__main__":
    main()
