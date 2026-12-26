"""Upload all registered model checkpoints and v3 artifacts to Hugging Face Hub.

Driven directly by `app.backend.config.MODEL_SPECS` and `EXTRA_HF_ARTIFACTS`.

Usage:
    upload-hf
    python -m app.backend.upload_models_hf --repo-id <user>/<repo>
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from app.backend.config import EXTRA_HF_ARTIFACTS, MODEL_SPECS, MODELS_DIR, load_backend_env
from app.backend.service import find_best_checkpoint


def _resolve_model_file(filename: str, models_dir: str, ckpt_dir: str, prefix: str) -> Path | None:
    direct = Path(models_dir) / filename
    if direct.exists():
        return direct
    best = find_best_checkpoint(ckpt_dir, prefix)
    return Path(best) if best and Path(best).exists() else None


def main() -> None:
    load_backend_env()
    repo_in_env = os.getenv("HF_MODEL_REPO", "").strip() or None
    parser = argparse.ArgumentParser(description="Upload draft models and v3 artifacts to Hugging Face Hub")
    parser.add_argument("--repo-id", default=repo_in_env, required=repo_in_env is None)
    parser.add_argument("--models-dir", default=str(MODELS_DIR))
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit("huggingface_hub is required: uv pip install huggingface_hub") from exc

    api = HfApi(token=os.getenv("HF_TOKEN", "").strip() or None)
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)

    uploads: list[tuple[Path, str]] = []
    for spec in MODEL_SPECS:
        path = _resolve_model_file(spec.filename, args.models_dir, spec.ckpt_dir, spec.ckpt_prefix)
        if path:
            uploads.append((path, spec.filename))
        else:
            print(f"[skip] No checkpoint found for {spec.key}")

    for local_path, target_name in EXTRA_HF_ARTIFACTS:
        if local_path.exists():
            uploads.append((local_path, target_name))
        else:
            print(f"[skip] Missing artifact {local_path}")

    for src, target in uploads:
        print(f"Uploading {src} -> {args.repo_id}/{target} ...")
        api.upload_file(path_or_fileobj=str(src), path_in_repo=target, repo_id=args.repo_id, repo_type="model")
        print(f"[done] Uploaded {target}")


if __name__ == "__main__":
    main()
