"""Helper script to upload trained model weights (.pth) to Hugging Face Hub (free).

Usage:
    uv pip install huggingface_hub
    export HF_TOKEN=hf_...
    python -m app.backend.upload_models_hf --repo-id <username>/<repo-name>

This uploads ``mlp_model.pth`` and ``transformer_model.pth`` from ``./app/backend/models``
(or from the latest checkpoints in ``data/MLP_checkpoints`` and ``data/TRANSFORMER_checkpoints``).
"""

import argparse
import os
from pathlib import Path

from app.backend.src.predictor import get_best_checkpoint


def resolve_model_file(model_type: str, models_dir: str) -> Path | None:
    direct = Path(models_dir) / f"{model_type}_model.pth"
    if direct.exists():
        return direct
    ckpt_dir = (
        "data/MLP_checkpoints"
        if model_type == "mlp"
        else "data/TRANSFORMER_checkpoints"
    )
    best = get_best_checkpoint(ckpt_dir, model_type)
    return Path(best) if best and Path(best).exists() else None


def main() -> None:

    repo_in_env = os.getenv("HF_MODEL_REPO")
    parser = argparse.ArgumentParser(
        description="Upload draft models to Hugging Face Hub"
    )
    parser.add_argument(
        "--repo-id",
        required=repo_in_env == None,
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

    token = os.getenv("HF_TOKEN")
    api = HfApi(token=token)
    api.create_repo(
        repo_id=repo_in_env if repo_in_env != None else args.repo_id,
        repo_type="model",
        private=args.private,
        exist_ok=True,
    )

    for model_type in ("mlp", "transformer"):
        path = resolve_model_file(model_type, args.models_dir)
        if not path:
            print(f"[skip] No checkpoint found for {model_type}")
            continue
        target_name = f"{model_type}_model.pth"
        print(
            f"Uploading {path} -> {repo_in_env if repo_in_env != None else args.repo_id}/{target_name} ..."
        )
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=target_name,
            repo_id=repo_in_env if repo_in_env != None else args.repo_id,
            repo_type="model",
        )
        print(f"[done] Uploaded {target_name}")


if __name__ == "__main__":
    main()
