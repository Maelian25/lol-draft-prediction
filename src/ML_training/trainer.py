import os
from time import perf_counter
import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, Subset
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
from tqdm import tqdm

from src.ML_models.draft_MLP import DraftMLPModel
from src.ML_models.draft_transformer import DraftTransformer
from src.ML_training.dataset import DraftDataset
from src.ML_training.utils import MultiTaskLossWrapper, calculate_metrics
from src.utils.logger_config import get_logger
from src.utils.constants import (
    DATA_REPRESENTATION_FOLDER,
    DRAFT_STATES_TORCH,
    TRANSFORMER_CHECKPOINTS,
)


class TrainerClass:
    """
    Trainer class

    Give a model to train the data on
    """

    def __init__(
        self,
        model,
        data_folder=DATA_REPRESENTATION_FOLDER,
        data_file=DRAFT_STATES_TORCH,
        num_epochs=25,
        batch_size=512,
        base_lr=1e-3,
        weight_decay=2e-2,
        warmup_steps=[500, 2000],
        loss_weights_init=[-0.8, 0.0, 0.5],
        grads_for_weights=True,
        device=(
            "cuda"
            if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available() else "cpu"
        ),
        experiment_name="draft_v1",
        patience=5,
        save_dir="./data",
        load_from_checkpoint=False,
    ) -> None:

        self.logger = get_logger(self.__class__.__name__, "draft_training.log")
        self.writer = SummaryWriter(log_dir=f"runs/{experiment_name}")

        self.data_file = data_file
        self.data_folder = data_folder

        self.device = device
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.base_lr = base_lr
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        self.loss_weights_init = loss_weights_init
        self.grads_for_weights = grads_for_weights
        self.patience = patience
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)

        self.model: DraftMLPModel | DraftTransformer = model.to(device)
        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        gpu_name = (
            torch.cuda.get_device_name(0)
            if torch.cuda.is_available()
            else ("Apple Silicon MPS" if device == "mps" else "CPU")
        )
        self.logger.info(
            f"Model={self.model.__class__.__name__} ({n_params:,} params) | "
            f"PyTorch={torch.__version__} | Device={device} ({gpu_name})"
        )

        self.__build_dataset()
        self.__training_fns()
        self.__build_early_stopping()

        self.logger.info(
            f"Parameters in use : Batch size = {batch_size} | Device = {device} | "
            f"Num epochs = {num_epochs} | Patience = {patience}"
        )

        if load_from_checkpoint:
            ckpt_files = sorted(
                [
                    os.path.join(self.save_dir, f)
                    for f in os.listdir(self.save_dir)
                    if f.endswith(".pth")
                ],
                key=os.path.getmtime,
            )
            if ckpt_files:
                latest_ckpt = ckpt_files[-1]
                checkpoint = torch.load(
                    latest_ckpt, map_location=self.device, weights_only=False
                )
                self.model.load_state_dict(checkpoint["model_state_dict"])
                self.opt.load_state_dict(checkpoint["optimizer_state_dict"])
                self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                self.best_val_metric = checkpoint["best_val_metric"]
                self.logger.info(f"Checkpoint successfully loaded from {latest_ckpt}!")
            else:
                self.logger.warning(
                    f"load_from_checkpoint=True but no .pth found in {self.save_dir}; starting fresh."
                )

    def train(self):

        self.model.train()

        for epoch in range(self.num_epochs):
            t_ep = perf_counter()
            current_lr = self.opt.param_groups[0]["lr"]
            self.logger.info(
                f"Epoch {epoch + 1:02d}/{self.num_epochs:02d} started (lr={current_lr:.2e})"
            )

            epoch_metrics = {
                "loss": 0.0,
                "loss_c": 0.0,
                "loss_r": 0.0,
                "loss_w": 0.0,
                "acc_c_1": 0.0,  # Champion Accuracy
                "acc_c_5": 0.0,  # Champion Accuracy
                "acc_c_10": 0.0,  # Champion Accuracy
                "acc_r": 0.0,  # Role Accuracy
                "wr_mae": 0.0,  # Winrate Mean Absolute Error
                "count_c": 0,
                "count_r": 0,
                "count_w": 0,
            }

            pbar = tqdm(self.train_loader, desc=f"Train Ep {epoch+1}")

            try:
                for batch in pbar:

                    (
                        X,
                        bp,
                        rp,
                        bb,
                        rb,
                        champ_mask,
                        b_role_mask,
                        r_role_mask,
                        step_idx,
                        side,
                        phase,
                        y_pick,
                        y_ban,
                        y_role,
                        y_wr,
                    ) = [
                        b.to(self.device, non_blocking=(self.device == "cuda"))
                        for b in batch
                    ]

                    self.opt.zero_grad()

                    use_amp = self.device == "cuda"
                    with torch.autocast(
                        device_type="cuda" if use_amp else "cpu",
                        dtype=torch.float16 if use_amp else torch.float32,
                        enabled=use_amp,
                    ):
                        bp, rp, bb, rb = self._augment_draft_batch(
                            bp, rp, bb, rb, step_idx
                        )
                        champ_logits, role_logits, wr_logits = self.model(
                            X,
                            bp,
                            rp,
                            bb,
                            rb,
                            champ_mask,
                            b_role_mask,
                            r_role_mask,
                            step_idx,
                            side,
                            phase,
                        )
                        y_champ, mask, loss_c, loss_r, loss_w, loss = (
                            self._compute_losses(
                                champ_logits,
                                role_logits,
                                wr_logits,
                                y_pick,
                                y_ban,
                                y_role,
                                y_wr,
                                step_idx,
                                phase,
                            )
                        )

                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.opt)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.scaler.step(self.opt)
                    self.scaler.update()
                    self.scheduler.step()
                    torch.cuda.synchronize() if self.device == "cuda" else None
                    if self.model.__class__.__name__ in ("DraftMLPModel", "DraftTransformer"):
                        self.mtl_loss.log_vars.data[0].clamp_(min=-1.2, max=-0.3)
                        self.mtl_loss.log_vars.data[2].clamp_(min=0.2, max=0.8)

                    batch_size = X.size(0)

                    # Champion Accuracy
                    acc_res = calculate_metrics(
                        champ_logits, y_champ, k_list=[1, 5, 10]
                    )
                    epoch_metrics["acc_c_1"] += acc_res[1]
                    epoch_metrics["acc_c_5"] += acc_res[5]
                    epoch_metrics["acc_c_10"] += acc_res[10]
                    epoch_metrics["count_c"] += batch_size

                    # Role Accuracy & Winrate Diff
                    if mask.any():
                        n_picks = mask.sum().item()

                        # Role
                        acc_r_res = calculate_metrics(
                            role_logits[mask], y_role[mask], k_list=[1]
                        )
                        epoch_metrics["acc_r"] += acc_r_res[1]
                        epoch_metrics["count_r"] += n_picks

                        # Winrate: logit conversion
                        probs_wr = torch.sigmoid(wr_logits[mask].squeeze(-1))
                        # MAE: (|pred - real|)
                        mae = torch.abs(probs_wr - y_wr[mask]).sum().item()
                        epoch_metrics["wr_mae"] += mae
                        epoch_metrics["count_w"] += n_picks

                    # Accumulate losses
                    epoch_metrics["loss"] += loss.item() * batch_size
                    epoch_metrics["loss_c"] += loss_c.item() * batch_size
                    epoch_metrics["loss_r"] += (
                        loss_r.item() * batch_size if mask.any() else 0
                    )
                    epoch_metrics["loss_w"] += (
                        loss_w.item() * batch_size if mask.any() else 0
                    )

                    torch.cuda.synchronize() if self.device == "cuda" else None

            except KeyboardInterrupt:
                self.logger.info("KeyboardInterrupt detected. Exiting training loop.")
                if self.device == "cuda":
                    torch.cuda.synchronize()
                    self.scaler = torch.GradScaler(enabled=False)

                self.logger.info("Clean shutdown of training process.")
                os._exit(1)

            avg_metrics = {
                "loss": epoch_metrics["loss"] / epoch_metrics["count_c"],
                "acc_champ_top1": epoch_metrics["acc_c_1"] / epoch_metrics["count_c"],
                "acc_champ_top5": epoch_metrics["acc_c_5"] / epoch_metrics["count_c"],
                "acc_champ_top10": epoch_metrics["acc_c_10"] / epoch_metrics["count_c"],
                "acc_role": epoch_metrics["acc_r"] / max(1, epoch_metrics["count_r"]),
                "wr_mae": epoch_metrics["wr_mae"] / max(1, epoch_metrics["count_w"]),
            }

            for k, v in avg_metrics.items():
                self.writer.add_scalar(f"Train/{k}", v, epoch)

            mtl_w = torch.exp(-self.mtl_loss.log_vars.detach()).tolist()
            self.logger.info(
                f"[Train Ep {epoch + 1:02d}] {perf_counter() - t_ep:.1f}s | "
                f"Loss={avg_metrics['loss']:.4f} | "
                f"Top1={avg_metrics['acc_champ_top1']:.2%} "
                f"Top5={avg_metrics['acc_champ_top5']:.2%} "
                f"Top10={avg_metrics['acc_champ_top10']:.2%} | "
                f"Role={avg_metrics['acc_role']:.2%} | "
                f"WR_MAE={avg_metrics['wr_mae']:.4f} | "
                f"MTL=[{mtl_w[0]:.2f}, {mtl_w[1]:.2f}, {mtl_w[2]:.2f}]"
            )

            # Validation & Early Stopping
            val_top10_acc = self.evaluate(epoch)

            if val_top10_acc > self.best_val_metric:
                self.best_val_metric = val_top10_acc
                self.epochs_no_improve = 0
                self.logger.info(
                    "Validation metric improved! Saving model with top10 Acc: "
                    f"{val_top10_acc:.2%}"
                )
                self.__save_checkpoint(epoch, val_top10_acc)
            else:
                self.epochs_no_improve += 1
                self.logger.info(
                    "No improvement in Val top10 Acc. "
                    f"Patience: {self.epochs_no_improve}/{self.patience}"
                )

            if self.epochs_no_improve == self.patience:
                self.logger.info(
                    f"Early stopping triggered after {self.patience} "
                    "epochs without improvement."
                )
                break

        if os.path.exists(self.model_filename):
            base, ext = os.path.splitext(self.model_filename)
            score_tag = str(int(max(0.0, self.best_val_metric) * 10000)).zfill(4)
            os.rename(self.model_filename, f"{base}_{score_tag}{ext}")
        torch.cuda.synchronize() if self.device == "cuda" else None

    def evaluate(self, epoch):

        self.logger.info(f"Started validation for Epoch {epoch+1}")
        self.model.eval()

        val_metrics = {
            "loss": 0.0,
            "acc_c_1": 0.0,
            "acc_c_5": 0.0,
            "acc_c_10": 0.0,
            "acc_p_1": 0.0,
            "acc_p_5": 0.0,
            "acc_p_10": 0.0,
            "acc_b_10": 0.0,
            "acc_r": 0.0,
            "wr_mae": 0.0,
            "wr_mae_late": 0.0,
            "wr_acc_late": 0.0,
            "count_c": 0,
            "count_p": 0,
            "count_b": 0,
            "count_r": 0,
            "count_w": 0,
            "count_w_late": 0,
        }

        use_amp = self.device == "cuda"
        with torch.no_grad(), torch.autocast(
            device_type="cuda" if use_amp else "cpu",
            dtype=torch.float16 if use_amp else torch.float32,
            enabled=use_amp,
        ):
            for batch in tqdm(self.val_loader, desc=f"Val Ep {epoch+1}"):

                (
                    X,
                    bp,
                    rp,
                    bb,
                    rb,
                    champ_mask,
                    b_role_mask,
                    r_role_mask,
                    step_idx,
                    side,
                    phase,
                    y_pick,
                    y_ban,
                    y_role,
                    y_wr,
                ) = [
                    b.to(self.device, non_blocking=(self.device == "cuda"))
                    for b in batch
                ]

                champ_logits, role_logits, wr_logits = self.model(
                    X,
                    bp,
                    rp,
                    bb,
                    rb,
                    champ_mask,
                    b_role_mask,
                    r_role_mask,
                    step_idx,
                    side,
                    phase,
                )

                y_champ, mask, _, _, _, loss = self._compute_losses(
                    champ_logits,
                    role_logits,
                    wr_logits,
                    y_pick,
                    y_ban,
                    y_role,
                    y_wr,
                    step_idx,
                    phase,
                )

                batch_size = X.size(0)
                val_metrics["loss"] += loss.item() * batch_size
                val_metrics["count_c"] += batch_size

                # Champ Accuracy (overall + split by pick vs ban)
                acc_res = calculate_metrics(champ_logits, y_champ, k_list=[1, 5, 10])
                val_metrics["acc_c_1"] += acc_res[1]
                val_metrics["acc_c_5"] += acc_res[5]
                val_metrics["acc_c_10"] += acc_res[10]

                pick_phase = phase == 1
                if pick_phase.any():
                    p_res = calculate_metrics(
                        champ_logits[pick_phase], y_champ[pick_phase], k_list=[1, 5, 10]
                    )
                    val_metrics["acc_p_1"] += p_res[1]
                    val_metrics["acc_p_5"] += p_res[5]
                    val_metrics["acc_p_10"] += p_res[10]
                    val_metrics["count_p"] += int(pick_phase.sum().item())

                ban_phase = phase == 0
                if ban_phase.any():
                    b_res = calculate_metrics(
                        champ_logits[ban_phase], y_champ[ban_phase], k_list=[10]
                    )
                    val_metrics["acc_b_10"] += b_res[10]
                    val_metrics["count_b"] += int(ban_phase.sum().item())

                # Role Accuracy & Winrate Diff
                if mask.any():
                    n_picks = mask.sum().item()

                    # Role
                    acc_r_res = calculate_metrics(
                        role_logits[mask], y_role[mask], k_list=[1]
                    )
                    val_metrics["acc_r"] += acc_r_res[1]
                    val_metrics["count_r"] += n_picks

                    # Winrate
                    probs_wr = torch.sigmoid(wr_logits[mask].squeeze(-1))
                    mae = torch.abs(probs_wr - y_wr[mask]).sum().item()
                    val_metrics["wr_mae"] += mae
                    val_metrics["count_w"] += n_picks

                    late_mask = (phase == 1) & (step_idx >= 16)
                    if late_mask.any():
                        probs_late = torch.sigmoid(wr_logits[late_mask].squeeze(-1))
                        y_late = y_wr[late_mask]
                        val_metrics["wr_mae_late"] += (
                            torch.abs(probs_late - y_late).sum().item()
                        )
                        val_metrics["wr_acc_late"] += (
                            ((probs_late >= 0.5).float() == y_late).sum().item()
                        )
                        val_metrics["count_w_late"] += int(late_mask.sum().item())

        # Final averages
        avg_val = {
            "loss": val_metrics["loss"] / val_metrics["count_c"],
            "acc_champ_top1": val_metrics["acc_c_1"] / val_metrics["count_c"],
            "acc_champ_top5": val_metrics["acc_c_5"] / val_metrics["count_c"],
            "acc_champ_top10": val_metrics["acc_c_10"] / val_metrics["count_c"],
            "acc_pick_top1": val_metrics["acc_p_1"] / max(1, val_metrics["count_p"]),
            "acc_pick_top5": val_metrics["acc_p_5"] / max(1, val_metrics["count_p"]),
            "acc_pick_top10": val_metrics["acc_p_10"] / max(1, val_metrics["count_p"]),
            "acc_ban_top10": val_metrics["acc_b_10"] / max(1, val_metrics["count_b"]),
            "acc_role": val_metrics["acc_r"] / max(1, val_metrics["count_r"]),
            "wr_mae": val_metrics["wr_mae"] / max(1, val_metrics["count_w"]),
            "wr_mae_late": val_metrics["wr_mae_late"]
            / max(1, val_metrics["count_w_late"]),
            "wr_acc_late": val_metrics["wr_acc_late"]
            / max(1, val_metrics["count_w_late"]),
        }

        for k, v in avg_val.items():
            self.writer.add_scalar(f"Val/{k}", v, epoch)

        self.logger.info(
            f"[Val   Ep {epoch + 1:02d}] "
            f"Loss={avg_val['loss']:.4f} | "
            f"Top1={avg_val['acc_champ_top1']:.2%} "
            f"Top5={avg_val['acc_champ_top5']:.2%} "
            f"Top10={avg_val['acc_champ_top10']:.2%} | "
            f"Pick(1/5/10)={avg_val['acc_pick_top1']:.2%}/{avg_val['acc_pick_top5']:.2%}/{avg_val['acc_pick_top10']:.2%} "
            f"Ban10={avg_val['acc_ban_top10']:.2%} | "
            f"Role={avg_val['acc_role']:.2%} | "
            f"WR_MAE={avg_val['wr_mae']:.4f} | "
            f"LateWR(step>=16): MAE={avg_val['wr_mae_late']:.4f} Acc={avg_val['wr_acc_late']:.2%}"
        )

        self.model.train()
        return avg_val["acc_champ_top10"]

    def sanity_check(self):
        self.logger.info("Started sanity check (Overfitting 1 Batch)")

        # Getting only one batch (batch size 64)
        batch = next(iter(self.train_loader))
        (
            X,
            bp,
            rp,
            bb,
            rb,
            champ_mask,
            b_role_mask,
            r_role_mask,
            step_idx,
            side,
            phase,
            y_pick,
            y_ban,
            y_role,
            y_wr,
        ) = [b.to(self.device) for b in batch]

        self.model.train()

        for i in range(self.num_epochs):
            self.opt.zero_grad()

            use_amp = self.device == "cuda"
            with torch.autocast(
                device_type="cuda" if use_amp else "cpu",
                dtype=torch.float16 if use_amp else torch.float32,
                enabled=use_amp,
            ):
                champ_logits, role_logits, wr_logits = self.model(
                    X,
                    bp,
                    rp,
                    bb,
                    rb,
                    champ_mask,
                    b_role_mask,
                    r_role_mask,
                    step_idx,
                    side,
                    phase,
                )
                y_champ, mask_pick, _, _, _, loss = self._compute_losses(
                    champ_logits,
                    role_logits,
                    wr_logits,
                    y_pick,
                    y_ban,
                    y_role,
                    y_wr,
                    step_idx,
                    phase,
                )

            self.scaler.scale(loss).backward()
            self.scaler.step(self.opt)
            self.scaler.update()

            if i % 100 == 0:
                # Check accuracy
                champ_acc = (champ_logits.argmax(dim=1) == y_champ).float().mean()
                role_acc = (
                    (role_logits[mask_pick].argmax(dim=1) == y_role[mask_pick])
                    .float()
                    .mean()
                )
                probs_wr = torch.sigmoid(wr_logits[mask_pick].squeeze(-1))
                wr_err = torch.abs(probs_wr - y_wr[mask_pick]).mean()

                print(
                    f"Epoch {i}: Loss={loss.item():.4f} | Champ Acc={champ_acc:.2%} "
                    f"| Role Acc={role_acc:.2%}"
                    f"| WR Error={wr_err:.4f}"
                )

                if champ_acc > 0.99 and role_acc > 0.99 and wr_err < 0.01:
                    self.logger.info(
                        "SUCCESS: Model has learned every detail of the dataset!"
                    )
                    return

    @staticmethod
    def _augment_draft_batch(bp, rp, bb, rb, step_idx):
        """Apply symmetric permutations on completed double-picks and phase-1 bans."""
        bp = bp.clone()
        rp = rp.clone()
        bb = bb.clone()
        rb = rb.clone()
        batch_size = bp.size(0)
        device = bp.device

        # Permute first 3 bans once ban phase 1 is finished (step >= 6)
        ban_ready = step_idx >= 6
        if ban_ready.any():
            swap_b01 = ban_ready & (torch.rand(batch_size, device=device) < 0.5)
            if swap_b01.any():
                bb[swap_b01, 0], bb[swap_b01, 1] = bb[swap_b01, 1].clone(), bb[swap_b01, 0].clone()
            swap_b12 = ban_ready & (torch.rand(batch_size, device=device) < 0.5)
            if swap_b12.any():
                bb[swap_b12, 1], bb[swap_b12, 2] = bb[swap_b12, 2].clone(), bb[swap_b12, 1].clone()
            swap_r01 = ban_ready & (torch.rand(batch_size, device=device) < 0.5)
            if swap_r01.any():
                rb[swap_r01, 0], rb[swap_r01, 1] = rb[swap_r01, 1].clone(), rb[swap_r01, 0].clone()
            swap_r12 = ban_ready & (torch.rand(batch_size, device=device) < 0.5)
            if swap_r12.any():
                rb[swap_r12, 1], rb[swap_r12, 2] = rb[swap_r12, 2].clone(), rb[swap_r12, 1].clone()

        # Permute phase-2 bans once finished (step >= 16)
        ban2_ready = step_idx >= 16
        if ban2_ready.any():
            swap_b34 = ban2_ready & (torch.rand(batch_size, device=device) < 0.5)
            if swap_b34.any():
                bb[swap_b34, 3], bb[swap_b34, 4] = bb[swap_b34, 4].clone(), bb[swap_b34, 3].clone()
            swap_r34 = ban2_ready & (torch.rand(batch_size, device=device) < 0.5)
            if swap_r34.any():
                rb[swap_r34, 3], rb[swap_r34, 4] = rb[swap_r34, 4].clone(), rb[swap_r34, 3].clone()

        # Swap symmetric double-pick pairs once both picks in the pair are locked
        r12_ready = (step_idx >= 9) & (torch.rand(batch_size, device=device) < 0.5)
        if r12_ready.any():
            rp[r12_ready, 0], rp[r12_ready, 1] = (
                rp[r12_ready, 1].clone(),
                rp[r12_ready, 0].clone(),
            )

        b23_ready = (step_idx >= 11) & (torch.rand(batch_size, device=device) < 0.5)
        if b23_ready.any():
            bp[b23_ready, 1], bp[b23_ready, 2] = (
                bp[b23_ready, 2].clone(),
                bp[b23_ready, 1].clone(),
            )

        b45_ready = (step_idx >= 19) & (torch.rand(batch_size, device=device) < 0.5)
        if b45_ready.any():
            bp[b45_ready, 3], bp[b45_ready, 4] = (
                bp[b45_ready, 4].clone(),
                bp[b45_ready, 3].clone(),
            )

        return bp, rp, bb, rb

    def _masked_champ_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute label-smoothed cross-entropy strictly over unmasked (available) champions."""
        valid = logits > -1e8
        n_valid = valid.sum(dim=-1, keepdim=True).clamp(min=1)
        smoothing = 0.05
        smooth_val = smoothing / n_valid
        target_dist = torch.where(valid, smooth_val, torch.zeros_like(logits))
        ones = torch.full((targets.size(0), 1), 1.0 - smoothing, dtype=logits.dtype, device=logits.device)
        target_dist.scatter_(1, targets.unsqueeze(1), target_dist.gather(1, targets.unsqueeze(1)) + ones)
        log_probs = F.log_softmax(logits, dim=-1)
        per_sample = -torch.where(valid, target_dist * log_probs, torch.zeros_like(log_probs)).sum(dim=-1)
        return per_sample.mean()

    def _compute_losses(
        self,
        champ_logits,
        role_logits,
        wr_logits,
        y_pick,
        y_ban,
        y_role,
        y_wr,
        step_idx,
        phase,
    ):
        """Compute multi-task losses with masked label smoothing and step-weighted winrate."""
        y_champ = torch.where(phase == 1, y_pick, y_ban)
        loss_c = self._masked_champ_loss(champ_logits, y_champ)

        mask = (phase == 1) & (step_idx >= 6)
        loss_r = torch.tensor(0.0, device=self.device)
        loss_w = torch.tensor(0.0, device=self.device)

        if mask.any():
            loss_r = self.loss_role(role_logits[mask], y_role[mask])
            raw_wr_loss = self.loss_wr(wr_logits[mask].squeeze(-1), y_wr[mask])
            step_weights = (step_idx[mask].float() / 19.0).clamp(min=0.25)
            loss_w = (raw_wr_loss * step_weights).mean()

        loss = self.mtl_loss(loss_c, loss_r, loss_w)
        return y_champ, mask, loss_c, loss_r, loss_w, loss

    def __build_dataset(self):

        dataset = DraftDataset(self.data_folder, self.data_file)
        indices = np.arange(len(dataset))
        if dataset.is_val is not None and len(dataset.is_val) == len(dataset) and dataset.is_val.any():
            val_mask = dataset.is_val.numpy()
            idx_train = indices[~val_mask].tolist()
            idx_val = indices[val_mask].tolist()
            self.logger.info(
                f"Using precomputed match-level split (train={len(idx_train)}, val={len(idx_val)})"
            )
        elif dataset.match_ids is not None and len(dataset.match_ids) == len(dataset):
            splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
            idx_train_arr, idx_val_arr = next(
                splitter.split(indices, groups=dataset.match_ids)
            )
            idx_train = idx_train_arr.tolist()
            idx_val = idx_val_arr.tolist()
            self.logger.info("Using match_id GroupShuffleSplit (no data leakage)")
        else:
            idx_train, idx_val = train_test_split(
                indices.tolist(), test_size=0.2, random_state=42
            )
            self.logger.warning("match_ids missing; falling back to random step split")

        train_subset = Subset(dataset, idx_train)
        val_subset = Subset(dataset, idx_val)

        self.train_loader = DataLoader(
            train_subset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,  # Windows/macOS-compatible: avoid multiprocessing
            pin_memory=(self.device == "cuda"),
            drop_last=True,
        )
        self.val_loader = DataLoader(
            val_subset,
            batch_size=self.batch_size,
            shuffle=False,
            pin_memory=(self.device == "cuda"),
        )

        self.logger.info("Successfully built dataset")

    def __training_fns(self):

        total_steps = self.num_epochs * len(self.train_loader)

        clamped_warmup_steps = min(
            self.warmup_steps[1],
            max(
                self.warmup_steps[0],
                int(self.warmup_steps[0] * (self.batch_size / 256)),
            ),
        )

        self.logger.info(f"Learning rate : {self.base_lr}")
        self.logger.info(f"Warmup steps : {clamped_warmup_steps}")

        self.mtl_loss = MultiTaskLossWrapper(
            vec_init=self.loss_weights_init, requires_grad=self.grads_for_weights
        ).to(self.device)

        self.opt = torch.optim.AdamW(
            list(self.model.parameters()) + list(self.mtl_loss.parameters()),
            lr=self.base_lr,
            weight_decay=self.weight_decay,
        )

        warmup_scheduler = LinearLR(
            self.opt,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=clamped_warmup_steps,
        )

        cosine_scheduler = CosineAnnealingLR(
            self.opt,
            T_max=(total_steps - clamped_warmup_steps),
            eta_min=0.0,
        )

        self.scheduler = SequentialLR(
            self.opt,
            [
                warmup_scheduler,
                cosine_scheduler,
            ],
            milestones=[clamped_warmup_steps],
        )

        use_amp = self.device == "cuda"
        self.scaler = torch.GradScaler("cuda", enabled=use_amp)

        self.loss_champ = nn.CrossEntropyLoss(label_smoothing=0.05)
        self.loss_role = nn.CrossEntropyLoss()
        self.loss_wr = nn.BCEWithLogitsLoss(reduction="none")

    def __save_checkpoint(self, epoch, metric):
        """Save best model (Top-10 Acc)"""
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.opt.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "best_val_metric": metric,
                "mtl_loss_log_vars": self.mtl_loss.log_vars.data,
            },
            self.model_filename,
        )
        self.logger.info(f"Model saved to {self.model_filename}")

    def __build_early_stopping(self):
        """Initialisation des variables pour l'early stopping et le checkpointing"""
        self.best_val_metric = -float("inf")
        self.epochs_no_improve = 0
        self.model_filename = os.path.join(self.save_dir, "best_model.pth")
