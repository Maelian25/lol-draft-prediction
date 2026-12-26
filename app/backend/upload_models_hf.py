"""Upload all trained model weights (.pth) and v3 artifacts to Hugging Face Hub.

Usage:
    python -m app.backend.upload_models_hf --repo-id <username>/<repo-name>
    # Or configure HF_TOKEN and HF_MODEL_REPO in .env and run:
    upload-hf

Uploads:
- v3_model.pth, graphnet_model.pth, transformer_model.pth, mlp_model.pth
- data/v3/wr_ensemble.pt (calibrated leak-free LOO + OneHot-Role winrate ensemble)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from app.backend.src.predictor import get_best_checkpoint

MODEL_SPECS = [
    ("v3", "data/V3_checkpoints", "best_v3"),
    ("graphnet", "data/GRAPHNET_checkpoints", "best_model"),
    ("transformer", "data/TRANSFORMER_checkpoints", "transformer"),
    ("mlp", "data/MLP_checkpoints", "mlp"),
]

EXTRA_ARTIFACTS = [
    ("data/v3/wr_ensemble.pt", "wr_ensemble.pt"),
]


def resolve_model_file(
    model_type: str, models_dir: str, ckpt_dir: str, prefix: str
) -> Path | None:
    direct = Path(models_dir) / f"{model_type}_model.pth"
    if direct.exists():
        return direct
    best = get_best_checkpoint(ckpt_dir, prefix)
    return Path(best) if best and Path(best).exists() else None


def main() -> None:
    load_dotenv("./app/backend/.env")
    load_dotenv("./.env")

    repo_in_env = os.getenv("HF_MODEL_REPO", "").strip() or None
    parser = argparse.ArgumentParser(
        description="Upload all draft models and v3 artifacts to Hugging Face Hub"
    )
    parser.add_argument(
        "--repo-id",
        default=repo_in_env,
        required=repo_in_env is None,
        help="HF repo id, e.g. user/lol-draft-models",
    )
    parser.add_argument(
        "--models-dir", default="./app/backend/models", help="Local models folder"
    )
    parser.add_argument("--private", action="store_true", help="Create repo as private")
    args = parser.parse_args()

    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub is required for uploading: uv pip install huggingface_hub"
        ) from exc

    token = os.getenv("HF_TOKEN", "").strip() or None
    api = HfApi(token=token)
    api.create_repo(
        repo_id=args.repo_id,
        repo_type="model",
        private=args.private,
        exist_ok=True,
    )

    for model_type, ckpt_dir, prefix in MODEL_SPECS:
        path = resolve_model_file(model_type, args.models_dir, ckpt_dir, prefix)
        if not path:
            print(f"[skip] No checkpoint found for {model_type}")
            continue
        target_name = f"{model_type}_model.pth"
        print(f"Uploading {path} -> {args.repo_id}/{target_name} ...")
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=target_name,
            repo_id=args.repo_id,
            repo_type="model",
        )
        print(f"[done] Uploaded {target_name}")

    for local_path, target_name in EXTRA_ARTIFACTS:
        p = Path(local_path)
        if not p.exists():
            print(f"[skip] Missing extra artifact {local_path}")
            continue
        print(f"Uploading {p} -> {args.repo_id}/{target_name} ...")
        api.upload_file(
            path_or_fileobj=str(p),
            path_in_repo=target_name,
            repo_id=args.repo_id,
            repo_type="model",
        )
        print(f"[done] Uploaded {target_name}")


if __name__ == "__main__":
    main()
