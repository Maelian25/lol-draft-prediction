"""Thin wrapper delegating DraftV3Net training to the unified `src.training.trainer`."""

from __future__ import annotations

import argparse
import json

from src.training.trainer import UnifiedTrainer


def train(args: argparse.Namespace) -> None:
    trainer = UnifiedTrainer(
        "v3",
        matches_path=args.matches_path,
        priors_path=args.priors_path,
        out_dir=args.out_dir,
        save_name=args.save_name,
        run_name=args.run_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        any_role_prob=args.any_role_prob,
        train_wr=args.train_wr,
        seed=args.seed,
        export_backend=args.export_backend,
        model_overrides={
            "d_model": args.d_model,
            "n_heads": args.n_heads,
            "num_layers": args.num_layers,
            "ffn_dim": args.ffn_dim,
            "dropout": args.dropout,
        },
    )
    out = trainer.train()
    print(f"Done. Best score={out['best_score']:.5f}")
    print(json.dumps(out["best_metrics"], indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description="Train DraftV3Net via UnifiedTrainer")
    p.add_argument("--matches-path", default="data/v3/matches_v3.pt")
    p.add_argument("--priors-path", default="data/v3/priors_v3.pt")
    p.add_argument("--out-dir", default="data/V3_checkpoints")
    p.add_argument("--save-name", default="best_v3.pth")
    p.add_argument("--run-name", default="draft_v3_clean")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--num-layers", type=int, default=4)
    p.add_argument("--ffn-dim", type=int, default=640)
    p.add_argument("--dropout", type=float, default=0.20)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--weight-decay", type=float, default=2e-2)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--any-role-prob", type=float, default=0.20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-wr", action="store_true")
    p.add_argument("--export-backend", action="store_true")
    train(p.parse_args())


if __name__ == "__main__":
    main()
