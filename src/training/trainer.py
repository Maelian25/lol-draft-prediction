"""Single unified trainer & apples-to-apples benchmarker for all registered draft models.

Replaces duplicated training loops across MLP, Transformer, GraphNet, and DraftV3Net:
- Clean role-slotted dataset (`data/v3/matches_v3.pt` + `data/v3/priors_v3.pt`)
- Strictly clean-ban supervision (`missing_ban == 0`)
- Exact masked cross-entropy (zero `-1e4`/`-1e9` phantom smoothing mass)
- Unified AdamW + warmup + cosine decay + grad clip + TensorBoard + JSON history
- Saves unwrapped `raw_model.state_dict()` compatible with FastAPI `predictor.py`
- `--benchmark` compares every registered model apples-to-apples on the exact same val split
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.tensorboard import SummaryWriter

from src.ML_models.base import BaseDraftModel
from src.training.common import mask_used_champs, masked_label_smoothed_ce, select_device
from src.training.data import (
    DEFAULT_MATCHES_PATH,
    DEFAULT_PRIORS_PATH,
    DraftV3Data,
    sample_ban_batch,
    sample_pick_batch,
    sample_wr_batch,
)
from src.training.registry import ModelContext, build_model, get_model_spec, list_models


def _parse_overrides(pairs: Optional[Sequence[str]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for item in pairs or ():
        if "=" not in item:
            raise ValueError(f"Expected key=value override, got '{item}'")
        k, v = item.split("=", 1)
        k = k.strip()
        v = v.strip()
        if v.lower() in ("true", "false"):
            out[k] = v.lower() == "true"
        else:
            try:
                out[k] = int(v)
            except ValueError:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
    return out


@torch.no_grad()
def evaluate_model(
    model: BaseDraftModel,
    data: DraftV3Data,
    device: torch.device,
    *,
    batch_size: int = 1024,
    seed: int = 123,
    max_val_samples: Optional[int] = None,
) -> Dict[str, float]:
    """Deterministic apples-to-apples evaluation on stratified v3 validation split."""
    model.eval()
    C = data.num_champions
    pad_idx = data.pad_idx

    if max_val_samples and max_val_samples < len(data.val_idx):
        # Stride evenly so quick subsets cover all regions, tiers, and patches
        pick_pos = torch.linspace(0, len(data.val_idx) - 1, steps=max_val_samples).long()
        val_idx = data.val_idx[pick_pos]
    else:
        val_idx = data.val_idx
    bp_all = data.blue_picks[val_idx]
    rp_all = data.red_picks[val_idx]
    bb_all = data.blue_bans[val_idx]
    rb_all = data.red_bans[val_idx]
    reg_all = data.region[val_idx]
    tier_all = data.tier[val_idx]
    patch_all = data.patch[val_idx]
    mb_all = data.missing_ban[val_idx]
    bw_all = data.blue_win[val_idx]

    n = len(val_idx)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    rp_ce, rp_t1, rp_t5, rp_t10, rp_n = 0.0, 0, 0, 0, 0
    ap_ce, ap_t1, ap_t5, ap_t10, ap_n = 0.0, 0, 0, 0, 0
    bn_ce, bn_t1, bn_t5, bn_t10, bn_n = 0.0, 0, 0, 0, 0
    role_ok, role_n = 0, 0
    wr_pf, wr_tf = [], []
    wr_pl, wr_tl = [], []
    antisym_err = 0.0

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        bp_c = bp_all[start:end]
        rp_c = rp_all[start:end]
        bb_c = bb_all[start:end]
        rb_c = rb_all[start:end]
        reg_c = reg_all[start:end]
        tier_c = tier_all[start:end]
        patch_c = patch_all[start:end]
        mb_c = mb_all[start:end]
        bw_c = bw_all[start:end]

        # Deterministic sampling on CPU -> move batch to device
        pick_b = sample_pick_batch(
            bp_c, rp_c, bb_c, rb_c, patch_c, reg_c, tier_c, C, pad_idx,
            any_role_prob=0.0, gen=gen, min_keep_prob=0.5, max_keep_prob=0.9,
            always_full_bans=True,
        )
        pick_d = {k: v.to(device) for k, v in pick_b.items()}
        t_champ = pick_d["target_champ"]
        t_role = pick_d["true_role"]
        used = torch.cat([pick_d["blue_by_role"], pick_d["red_by_role"], pick_d["bans"]], dim=1)

        # 1. Role-conditioned Pick
        p_logits, _ = model.forward_pick_batch(pick_d)
        p_logits = mask_used_champs(p_logits, used, C)
        rp_ce += float(F.cross_entropy(p_logits, t_champ, reduction="sum").item())
        top10 = p_logits.topk(10, dim=-1).indices
        rp_t1 += int((top10[:, :1] == t_champ.unsqueeze(1)).any(dim=1).sum().item())
        rp_t5 += int((top10[:, :5] == t_champ.unsqueeze(1)).any(dim=1).sum().item())
        rp_t10 += int((top10 == t_champ.unsqueeze(1)).any(dim=1).sum().item())
        rp_n += end - start

        # 2. Unconditional Pick (target_role = 5) + Role prediction
        any_d = dict(pick_d)
        any_d["target_role"] = torch.full_like(pick_d["target_role"], 5)
        a_logits, r_logits = model.forward_pick_batch(any_d)
        a_logits = mask_used_champs(a_logits, used, C)
        ap_ce += float(F.cross_entropy(a_logits, t_champ, reduction="sum").item())
        top10_a = a_logits.topk(10, dim=-1).indices
        ap_t1 += int((top10_a[:, :1] == t_champ.unsqueeze(1)).any(dim=1).sum().item())
        ap_t5 += int((top10_a[:, :5] == t_champ.unsqueeze(1)).any(dim=1).sum().item())
        ap_t10 += int((top10_a == t_champ.unsqueeze(1)).any(dim=1).sum().item())
        ap_n += end - start

        self_open = torch.where(
            (pick_d["target_side"] == 1).unsqueeze(1),
            pick_d["blue_roles_available"],
            pick_d["red_roles_available"],
        )
        r_masked = r_logits.masked_fill(self_open < 1, -1e4)
        role_ok += int((r_masked.argmax(dim=-1) == t_role).sum().item())
        role_n += end - start

        # 3. Clean Bans (strictly missing_ban == 0)
        cm = mb_c == 0
        if cm.any():
            ban_b = sample_ban_batch(
                bb_c[cm], rb_c[cm], patch_c[cm], reg_c[cm], tier_c[cm],
                C, pad_idx, gen=gen, min_keep_prob=0.3, max_keep_prob=0.8,
            )
            valid_b = ban_b["target_champ"] < C
            if valid_b.any():
                ban_d = {k: v[valid_b].to(device) for k, v in ban_b.items()}
                tb = ban_d["target_champ"]
                b_logits = model.forward_ban_batch(ban_d)
                b_logits = mask_used_champs(b_logits, ban_d["bans"], C)
                bn_ce += float(F.cross_entropy(b_logits, tb, reduction="sum").item())
                top10_b = b_logits.topk(10, dim=-1).indices
                bn_t1 += int((top10_b[:, :1] == tb.unsqueeze(1)).any(dim=1).sum().item())
                bn_t5 += int((top10_b[:, :5] == tb.unsqueeze(1)).any(dim=1).sum().item())
                bn_t10 += int((top10_b == tb.unsqueeze(1)).any(dim=1).sum().item())
                bn_n += len(tb)

        # 4. Full 10/10 Winrate
        wf_b = sample_wr_batch(
            bp_c, rp_c, bb_c, rb_c, bw_c, patch_c, reg_c, tier_c,
            C, pad_idx, force_full=True, gen=gen,
        )
        wf_d = {k: v.to(device) for k, v in wf_b.items()}
        wl_f = model.forward_wr_batch(wf_d)
        wr_pf.append(torch.sigmoid(wl_f).cpu().numpy())
        wr_tf.append(bw_c.numpy())
        if start == 0:
            antisym_err = model.antisymmetry_error(wf_d)

        # 5. Late 8/10 Winrate
        wla_b = sample_wr_batch(
            bp_c, rp_c, bb_c, rb_c, bw_c, patch_c, reg_c, tier_c,
            C, pad_idx, drop_each=1, gen=gen,
        )
        wla_d = {k: v.to(device) for k, v in wla_b.items()}
        wr_pl.append(torch.sigmoid(model.forward_wr_batch(wla_d)).cpu().numpy())
        wr_tl.append(bw_c.numpy())

    pf = np.concatenate(wr_pf)
    tf = np.concatenate(wr_tf)
    pl = np.concatenate(wr_pl)
    tl = np.concatenate(wr_tl)
    pfc = np.clip(pf, 1e-6, 1.0 - 1e-6)

    def _safe_auc(y: np.ndarray, p: np.ndarray) -> float:
        return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else 0.5

    return {
        "role_pick_ce": rp_ce / max(rp_n, 1),
        "role_pick_top1": rp_t1 / max(rp_n, 1),
        "role_pick_top5": rp_t5 / max(rp_n, 1),
        "role_pick_top10": rp_t10 / max(rp_n, 1),
        "any_pick_ce": ap_ce / max(ap_n, 1),
        "any_pick_top1": ap_t1 / max(ap_n, 1),
        "any_pick_top5": ap_t5 / max(ap_n, 1),
        "any_pick_top10": ap_t10 / max(ap_n, 1),
        "clean_ban_ce": bn_ce / max(bn_n, 1),
        "clean_ban_top1": bn_t1 / max(bn_n, 1),
        "clean_ban_top5": bn_t5 / max(bn_n, 1),
        "clean_ban_top10": bn_t10 / max(bn_n, 1),
        "role_acc": role_ok / max(role_n, 1),
        "wr_full_acc": float(((pf >= 0.5) == (tf >= 0.5)).mean()),
        "wr_full_auc": _safe_auc(tf, pf),
        "wr_full_brier": float(((pf - tf) ** 2).mean()),
        "wr_full_logloss": float(-(tf * np.log(pfc) + (1.0 - tf) * np.log(1.0 - pfc)).mean()),
        "wr_late_acc": float(((pl >= 0.5) == (tl >= 0.5)).mean()),
        "wr_late_auc": _safe_auc(tl, pl),
        "antisym_err": antisym_err,
    }


class UnifiedTrainer:
    """Single reusable trainer for every model registered in `src.training.registry`."""

    def __init__(
        self,
        model_key: str,
        *,
        matches_path: str = DEFAULT_MATCHES_PATH,
        priors_path: str = DEFAULT_PRIORS_PATH,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        lr: Optional[float] = None,
        weight_decay: Optional[float] = None,
        label_smoothing: Optional[float] = None,
        any_role_prob: Optional[float] = None,
        train_wr: Optional[bool] = None,
        ban_weight: float = 0.40,
        role_weight: float = 0.25,
        wr_weight: float = 0.50,
        device: str = "auto",
        run_name: Optional[str] = None,
        out_dir: Optional[str] = None,
        save_name: Optional[str] = None,
        export_backend: bool = False,
        tensorboard: bool = True,
        seed: int = 42,
        max_train_samples: Optional[int] = None,
        max_val_samples: Optional[int] = None,
        model_overrides: Optional[Dict[str, Any]] = None,
    ):
        self.spec = get_model_spec(model_key)
        cfg = self.spec.default_config
        self.model_key = self.spec.name
        self.epochs = int(epochs if epochs is not None else cfg.get("epochs", 12))
        self.batch_size = int(batch_size if batch_size is not None else cfg.get("batch_size", 512))
        self.lr = float(lr if lr is not None else cfg.get("lr", 1e-3))
        self.weight_decay = float(weight_decay if weight_decay is not None else cfg.get("weight_decay", 2e-2))
        self.label_smoothing = float(
            label_smoothing if label_smoothing is not None else cfg.get("label_smoothing", 0.0)
        )
        self.any_role_prob = float(
            any_role_prob if any_role_prob is not None else cfg.get("any_role_prob", 0.20)
        )
        self.train_wr = bool(train_wr if train_wr is not None else cfg.get("train_wr", False))
        self.ban_weight = ban_weight
        self.role_weight = role_weight
        self.wr_weight = wr_weight
        self.seed = seed
        self.run_name = run_name or f"unified_{self.model_key}"
        self.out_dir = Path(out_dir or self.spec.ckpt_dir)
        self.save_name = save_name or f"{self.spec.ckpt_prefix}.pth"
        self.export_backend = export_backend
        self.tensorboard = tensorboard
        self.max_train_samples = max_train_samples
        self.max_val_samples = max_val_samples
        self.model_overrides = dict(model_overrides or {})

        torch.manual_seed(seed)
        np.random.seed(seed)
        self.device = select_device(device)
        self.data = DraftV3Data.load(matches_path, priors_path)
        self.ctx = ModelContext(
            num_champions=self.data.num_champions,
            pad_idx=self.data.pad_idx,
            num_patches=len(self.data.patches),
            num_regions=len(self.data.regions),
            num_tiers=len(self.data.tiers),
            priors=self.data.priors,
        )
        self.model = build_model(self.model_key, self.ctx, **self.model_overrides).to(self.device)
        self.n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

    def evaluate(self, seed: int = 123) -> Dict[str, float]:
        return evaluate_model(
            self.model,
            self.data,
            self.device,
            batch_size=min(1024, max(64, self.batch_size * 2)),
            seed=seed,
            max_val_samples=self.max_val_samples,
        )

    def train(self) -> Dict[str, Any]:
        d = self.data
        C = d.num_champions
        pad_idx = d.pad_idx
        train_idx = d.train_idx[: self.max_train_samples] if self.max_train_samples else d.train_idx
        clean_idx = d.clean_train_idx

        print(
            f"[UnifiedTrainer] model={self.model_key} device={self.device} "
            f"params={self.n_params:,} train={len(train_idx)} val={len(d.val_idx)} "
            f"clean_ban={len(clean_idx)} train_wr={self.train_wr}"
        )

        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        steps_per_epoch = math.ceil(len(train_idx) / self.batch_size)
        total_steps = max(1, steps_per_epoch * self.epochs)
        warmup_steps = min(steps_per_epoch, max(10, int(0.05 * total_steps)))

        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(max(1, warmup_steps))
            prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        best_path = self.out_dir / self.save_name
        writer = SummaryWriter(log_dir=f"runs/{self.run_name}") if self.tensorboard else None

        best_score = -1.0
        best_metrics: Dict[str, float] = {}
        history: List[Dict[str, Any]] = []

        for epoch in range(1, self.epochs + 1):
            t0 = time.time()
            self.model.train()
            perm = train_idx[torch.randperm(len(train_idx))]
            loss_sum = pick_sum = ban_sum = wr_sum = 0.0
            n_steps = 0

            for start in range(0, len(perm), self.batch_size):
                idx = perm[start : start + self.batch_size]
                if len(idx) < 2:
                    continue
                bp = d.blue_picks[idx].to(self.device)
                rp = d.red_picks[idx].to(self.device)
                bb = d.blue_bans[idx].to(self.device)
                rb = d.red_bans[idx].to(self.device)
                reg = d.region[idx].to(self.device)
                tier = d.tier[idx].to(self.device)
                patch = d.patch[idx].to(self.device)
                bw = d.blue_win[idx].to(self.device)
                B = len(idx)

                # Metadata dropout (10%) so context-aware models handle unknown metadata
                reg_in = torch.where(torch.rand(B, device=self.device) < 0.1, torch.full_like(reg, self.ctx.num_regions), reg)
                tier_in = torch.where(torch.rand(B, device=self.device) < 0.1, torch.full_like(tier, self.ctx.num_tiers), tier)
                patch_in = torch.where(torch.rand(B, device=self.device) < 0.1, torch.full_like(patch, self.ctx.num_patches), patch)

                # 1. Pick + Role loss (exact masked CE)
                pick_b = sample_pick_batch(
                    bp, rp, bb, rb, patch_in, reg_in, tier_in, C, pad_idx,
                    any_role_prob=self.any_role_prob,
                )
                p_logits, r_logits = self.model.forward_pick_batch(pick_b)
                p_valid = pick_b["champ_avail"][:, :C] > 0
                p_logits = p_logits.masked_fill(~p_valid, -1e4)
                pick_loss = masked_label_smoothed_ce(
                    p_logits, pick_b["target_champ"], p_valid, smoothing=self.label_smoothing
                )

                role_m = pick_b["target_role"] == 5
                if role_m.any():
                    self_open = torch.where(
                        (pick_b["target_side"] == 1).unsqueeze(1),
                        pick_b["blue_roles_available"],
                        pick_b["red_roles_available"],
                    )[role_m]
                    rm = r_logits[role_m].masked_fill(self_open < 1, -1e4)
                    role_loss = F.cross_entropy(rm, pick_b["true_role"][role_m])
                else:
                    role_loss = torch.tensor(0.0, device=self.device)

                # 2. Clean Ban loss (strictly missing_ban == 0)
                c_idx = clean_idx[torch.randint(0, len(clean_idx), (max(2, B // 2),))]
                ban_b = sample_ban_batch(
                    d.blue_bans[c_idx].to(self.device),
                    d.red_bans[c_idx].to(self.device),
                    d.patch[c_idx].to(self.device),
                    d.region[c_idx].to(self.device),
                    d.tier[c_idx].to(self.device),
                    C, pad_idx,
                )
                valid_b = ban_b["target_champ"] < C
                if valid_b.any():
                    ban_d = {k: v[valid_b] for k, v in ban_b.items()}
                    b_logits = self.model.forward_ban_batch(ban_d)
                    b_valid = ban_d["champ_avail"][:, :C] > 0
                    b_logits = b_logits.masked_fill(~b_valid, -1e4)
                    ban_loss = masked_label_smoothed_ce(
                        b_logits, ban_d["target_champ"], b_valid, smoothing=self.label_smoothing
                    )
                else:
                    ban_loss = torch.tensor(0.0, device=self.device)

                # 3. Optional Winrate loss
                if self.train_wr:
                    wr_b = sample_wr_batch(
                        bp, rp, bb, rb, bw, patch_in, reg_in, tier_in, C, pad_idx
                    )
                    wr_loss = F.binary_cross_entropy_with_logits(self.model.forward_wr_batch(wr_b), bw)
                else:
                    wr_loss = torch.tensor(0.0, device=self.device)

                loss = (
                    pick_loss
                    + self.ban_weight * ban_loss
                    + self.role_weight * role_loss
                    + (self.wr_weight * wr_loss if self.train_wr else 0.0)
                )

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                loss_sum += float(loss.item())
                pick_sum += float(pick_loss.item())
                ban_sum += float(ban_loss.item())
                wr_sum += float(wr_loss.item())
                n_steps += 1

            metrics = self.evaluate(seed=123)
            dt = time.time() - t0
            score = (
                0.55 * metrics["role_pick_top10"]
                + 0.25 * metrics["clean_ban_top10"]
                + 0.20 * metrics["any_pick_top10"]
            )
            tr_l = loss_sum / max(n_steps, 1)
            print(
                f"Ep {epoch:02d}/{self.epochs} ({dt:.1f}s) | TrL={tr_l:.4f} "
                f"(P={pick_sum/max(n_steps,1):.3f} B={ban_sum/max(n_steps,1):.3f} W={wr_sum/max(n_steps,1):.3f}) | "
                f"RolePick@1/5/10={metrics['role_pick_top1']:.2%}/{metrics['role_pick_top5']:.2%}/{metrics['role_pick_top10']:.2%} "
                f"(CE={metrics['role_pick_ce']:.3f}) | CleanBan@10={metrics['clean_ban_top10']:.2%} | "
                f"WR={metrics['wr_full_acc']:.2%} (AUC={metrics['wr_full_auc']:.4f}) | Role={metrics['role_acc']:.2%}"
            )

            if writer is not None:
                writer.add_scalar("Train/loss", tr_l, epoch)
                writer.add_scalar("Val/loss", metrics["role_pick_ce"], epoch)
                writer.add_scalar("Val/acc_champ_top1", metrics["role_pick_top1"], epoch)
                writer.add_scalar("Val/acc_champ_top5", metrics["role_pick_top5"], epoch)
                writer.add_scalar("Val/acc_champ_top10", metrics["role_pick_top10"], epoch)
                writer.add_scalar("Val/acc_ban_top10", metrics["clean_ban_top10"], epoch)
                writer.add_scalar("Val/acc_role", metrics["role_acc"], epoch)
                writer.add_scalar("Val/wr_acc_late", metrics["wr_late_acc"], epoch)

            history.append({"epoch": epoch, "score": score, "train_loss": tr_l, **metrics})
            if score > best_score:
                best_score = score
                best_metrics = dict(metrics)
                ckpt = {
                    "epoch": epoch - 1,
                    "best_val_metric": best_score,
                    "best_metrics": best_metrics,
                    "model_state_dict": self.model.state_dict(),
                    "model_key": self.model_key,
                    "architecture": {
                        "num_champions": C,
                        "static_dim": int(d.priors["static_feats"].size(1)),
                        "meta_dim": int(d.priors["meta_feats"].size(1)),
                        "num_patches": len(d.patches),
                        "num_regions": len(d.regions),
                        "num_tiers": len(d.tiers),
                        **self.model_overrides,
                    },
                    "hyperparameters": {
                        "epochs": self.epochs,
                        "batch_size": self.batch_size,
                        "lr": self.lr,
                        "weight_decay": self.weight_decay,
                        "label_smoothing": self.label_smoothing,
                        "any_role_prob": self.any_role_prob,
                        "train_wr": self.train_wr,
                    },
                    "run_name": self.run_name,
                }
                torch.save(ckpt, best_path)
                if self.export_backend:
                    backend_path = Path("app/backend/models") / self.spec.export_name
                    backend_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(ckpt, backend_path)
                print(f"  -> Saved new best (score={best_score:.5f}) to {best_path}")

        if writer is not None:
            writer.close()
        with open(self.out_dir / f"{self.run_name}_history.json", "w", encoding="utf-8") as f:
            json.dump({"best_score": best_score, "best_metrics": best_metrics, "history": history}, f, indent=2)
        if self.export_backend:
            try:
                from app.backend.telemetry import write_telemetry_snapshot

                snap_path = write_telemetry_snapshot()
                print(f"  -> Updated telemetry snapshot: {snap_path}")
            except Exception as exc:
                print(f"  -> Warning: failed to refresh telemetry snapshot: {exc}")
        return {"best_score": best_score, "best_metrics": best_metrics, "history": history}


def benchmark_models(
    model_keys: Optional[Sequence[str]] = None,
    *,
    models_dir: str = "app/backend/models",
    matches_path: str = DEFAULT_MATCHES_PATH,
    priors_path: str = DEFAULT_PRIORS_PATH,
    device: str = "auto",
    max_val_samples: Optional[int] = None,
) -> Dict[str, Dict[str, float]]:
    """Evaluate all available backend checkpoints apples-to-apples on the exact same v3 val split."""
    dev = select_device(device)
    data = DraftV3Data.load(matches_path, priors_path)
    ctx = ModelContext(
        num_champions=data.num_champions,
        pad_idx=data.pad_idx,
        num_patches=len(data.patches),
        num_regions=len(data.regions),
        num_tiers=len(data.tiers),
        priors=data.priors,
    )
    keys = list(model_keys or list_models())
    results: Dict[str, Dict[str, float]] = {}

    for key in keys:
        spec = get_model_spec(key)
        ckpt_path = Path(models_dir) / spec.export_name
        if not ckpt_path.exists():
            print(f"[skip] {key}: missing {ckpt_path}")
            continue
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck["model_state_dict"] if isinstance(ck, dict) and "model_state_dict" in ck else ck
        overrides: Dict[str, Any] = {}
        if isinstance(ck, dict) and isinstance(ck.get("architecture"), dict):
            arch = ck["architecture"]
            for ak in ("d_model", "n_heads", "nhead", "num_layers", "ffn_dim", "dim_feedforward", "static_dim", "meta_dim", "dropout", "embed_size", "hidden_dim", "num_res_blocks"):
                if ak in arch:
                    overrides[ak] = arch[ak]
        # Pre-v3 legacy checkpoints (mlp, transformer) were trained on left-packed unordered slots
        if key in ("mlp", "transformer"):
            overrides["pack_slots"] = True
        model = build_model(key, ctx, **overrides)
        model.load_state_dict(sd)
        model.to(dev).eval()
        m = evaluate_model(model, data, dev, batch_size=1024, seed=123, max_val_samples=max_val_samples)
        results[key] = m
        print(
            f"{key:12s} | RolePick@1/5/10={m['role_pick_top1']:.2%}/{m['role_pick_top5']:.2%}/{m['role_pick_top10']:.2%} "
            f"(CE={m['role_pick_ce']:.3f}) | CleanBan@10={m['clean_ban_top10']:.2%} | "
            f"Role={m['role_acc']:.2%} | WR={m['wr_full_acc']:.2%} (AUC={m['wr_full_auc']:.4f})"
        )
    return results


def main() -> None:
    p = argparse.ArgumentParser(description="Unified trainer & benchmarker for LoL draft models")
    p.add_argument("--model", default="v3", help=f"Model key ({', '.join(list_models())})")
    p.add_argument("--list-models", action="store_true")
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--matches-path", default=DEFAULT_MATCHES_PATH)
    p.add_argument("--priors-path", default=DEFAULT_PRIORS_PATH)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--label-smoothing", type=float, default=None)
    p.add_argument("--any-role-prob", type=float, default=None)
    p.add_argument("--train-wr", dest="train_wr", action="store_true", default=None)
    p.add_argument("--no-train-wr", dest="train_wr", action="store_false")
    p.add_argument("--device", default="auto")
    p.add_argument("--run-name", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--save-name", default=None)
    p.add_argument("--export-backend", action="store_true")
    p.add_argument("--no-tb", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-val-samples", type=int, default=None)
    p.add_argument("--override", nargs="*", help="Model builder overrides key=val")
    args = p.parse_args()

    if args.list_models:
        for name in list_models():
            spec = get_model_spec(name)
            print(f"  {name:12s} -> {spec.export_name} | defaults={spec.default_config}")
        return

    if args.benchmark:
        benchmark_models(
            matches_path=args.matches_path,
            priors_path=args.priors_path,
            device=args.device,
            max_val_samples=args.max_val_samples,
        )
        return

    trainer = UnifiedTrainer(
        args.model,
        matches_path=args.matches_path,
        priors_path=args.priors_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        any_role_prob=args.any_role_prob,
        train_wr=args.train_wr,
        device=args.device,
        run_name=args.run_name,
        out_dir=args.out_dir,
        save_name=args.save_name,
        export_backend=args.export_backend,
        tensorboard=not args.no_tb,
        seed=args.seed,
        max_val_samples=args.max_val_samples,
        model_overrides=_parse_overrides(args.override),
    )
    out = trainer.train()
    print(f"Done. Best score={out['best_score']:.5f}")
    print(json.dumps(out["best_metrics"], indent=2))


if __name__ == "__main__":
    main()
