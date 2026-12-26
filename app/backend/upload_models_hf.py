"""Upload all registered API model checkpoints and extra artifacts to Hugging Face Hub."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from app.backend.service import EXTRA_HF_ARTIFACTS, MODELS_DIR, find_best_checkpoint, load_backend_env
from src.training.registry import list_api_specs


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
    for spec in list_api_specs():
        filename = spec.export_name or f"{spec.name}_model.pth"
        direct = Path(args.models_dir) / filename
        path: Path | None = direct if direct.exists() else None
        if path is None and spec.ckpt_dir and spec.ckpt_prefix:
            best = find_best_checkpoint(spec.ckpt_dir, spec.ckpt_prefix)
            path = Path(best) if best and Path(best).exists() else None
        if path:
            uploads.append((path, filename))
        else:
            print(f"[skip] No checkpoint found for {spec.name}")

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
