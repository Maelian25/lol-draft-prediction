"""CLI entrypoints for lol-draft-prediction."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
from typing import Iterator, List, Optional, Sequence


def _resolve_project_root() -> Path:
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "pyproject.toml").is_file():
        return candidate
    return Path.cwd()


PROJECT_ROOT: Path = _resolve_project_root()

CLEAN_PATTERNS: tuple[str, ...] = (
    "data/datasets/*",
    "data/representation/game_states.*",
    "data/representation/champion_embeddings.parquet",
    "data/representation/ddragon_champions_cache*.json",
    "data/matrices/counter_matrix.parquet",
    "data/matrices/synergy_matrix.parquet",
    "data/MLP_checkpoints/*",
    "data/TRANSFORMER_checkpoints/*",
    "app/backend/models/*.pth",
)


def _ensure_project_on_sys_path() -> None:
    root_str = str(PROJECT_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def _parse_since(since: Optional[str]) -> Optional[int]:
    if not since:
        return None
    dt = datetime.strptime(since, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


@contextmanager
def _stop_signal_handlers(stop_event: threading.Event) -> Iterator[None]:
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def _handle_signal(_signum: int, _frame: object) -> None:
        stop_event.set()
        print(
            "\nInterruption reçue, sauvegarde du lot en cours...",
            file=sys.stderr,
            flush=True,
        )

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)


def _run_subprocess(cmd: Sequence[str], cwd: Optional[Path] = None) -> None:
    result = subprocess.run(list(cmd), cwd=cwd or PROJECT_ROOT)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def clean_paths(root: Path, dry_run: bool = False) -> List[Path]:
    """Find (and optionally delete) generated datasets, matrices, and checkpoints."""
    seen: set[Path] = set()
    targets: List[Path] = []
    for pattern in CLEAN_PATTERNS:
        for path in sorted(root.glob(pattern)):
            if path.exists() and path not in seen:
                seen.add(path)
                targets.append(path)

    if not dry_run:
        for path in targets:
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)

    return targets


def scrap_cmd(argv: Optional[List[str]] = None) -> None:
    """Scrape ranked SoloQ match data (resumable by default)."""
    parser = argparse.ArgumentParser(
        prog="scrap",
        description="Scrape League of Legends Ranked SoloQ matches (resumable).",
    )
    parser.add_argument(
        "--patches",
        nargs="+",
        default=None,
        help="Patch(es) to scrape (e.g. --patches 16.23 16.24).",
    )
    parser.add_argument(
        "--since",
        type=str,
        default=None,
        help="Only fetch matches created on/after YYYY-MM-DD.",
    )
    parser.add_argument(
        "--game-count",
        type=int,
        default=100,
        help="Number of recent ranked games to fetch per player (default: 100).",
    )
    parser.add_argument(
        "--match-workers",
        type=int,
        default=4,
        help="Concurrent match fetch threads per region (default: 4).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Max concurrent region workers.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore cached scrape state and scrape from scratch.",
    )
    parser.add_argument(
        "--no-scrape",
        action="store_true",
        help="Skip API calls and only load cached datasets.",
    )
    args = parser.parse_args(argv)

    _ensure_project_on_sys_path()
    if PROJECT_ROOT.is_dir():
        os.chdir(PROJECT_ROOT)
    from src.pipeline.scraper import scrape_world_data

    stop_event = threading.Event()
    with _stop_signal_handlers(stop_event):
        scrape_world_data(
            max_workers=args.max_workers,
            no_scrape=args.no_scrape,
            patches=args.patches,
            game_count=args.game_count,
            start_time=_parse_since(args.since),
            match_workers=args.match_workers,
            stop_event=stop_event,
            fresh=args.fresh,
        )


def _add_dataset_source_args(parser: argparse.ArgumentParser) -> None:
    """Add optional Hugging Face / local Parquet dataset loading arguments."""
    parser.add_argument(
        "--from-hf",
        nargs="?",
        const="",
        default=None,
        metavar="REPO_ID",
        help=(
            "Load dataset from Hugging Face Datasets "
            "(uses HF_DATASET_REPO from .env if REPO_ID is omitted)."
        ),
    )
    parser.add_argument(
        "--hf-file",
        default="latest.parquet",
        help="Parquet filename inside the HF dataset repo (default: latest.parquet).",
    )
    parser.add_argument(
        "--dataset-file",
        default=None,
        help="Load dataset directly from a local consolidated .parquet file.",
    )


def _resolve_hf_repo(repo_arg: Optional[str]) -> str:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    repo = repo_arg or os.getenv("HF_DATASET_REPO")
    if not repo:
        raise SystemExit(
            "Aucun repo Hugging Face fourni : passe --repo-id / --from-hf <user/repo> "
            "ou définis HF_DATASET_REPO dans .env."
        )
    return repo


def _load_external_dataset_if_requested(args: argparse.Namespace):
    """Return df_world from local Parquet or HF Datasets if requested, else None."""
    if not args.dataset_file and args.from_hf is None:
        return None
    from src.utils.hf_dataset import load_world_dataset

    hf_repo = _resolve_hf_repo(args.from_hf) if args.from_hf is not None else None
    return load_world_dataset(
        hf_repo=hf_repo,
        hf_file=args.hf_file,
        dataset_file=args.dataset_file,
        patches=args.patches,
    )


def analyze_cmd(argv: Optional[List[str]] = None) -> None:
    """Run dataset analysis, compute synergy/counter matrices, and build game states."""
    parser = argparse.ArgumentParser(
        prog="analyze",
        description="Analyze cached datasets and build matrices/game states.",
    )
    parser.add_argument(
        "--patches",
        nargs="+",
        default=None,
        help="Patch(es) to analyze (defaults to most frequent patch in data).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Disable matplotlib plots during analysis.",
    )
    parser.add_argument(
        "--no-analysis",
        action="store_true",
        help="Skip statistical plots/logs and only build match states.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuild of embeddings and match states.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Max concurrent region loaders.",
    )
    _add_dataset_source_args(parser)
    args = parser.parse_args(argv)

    _ensure_project_on_sys_path()
    if PROJECT_ROOT.is_dir():
        os.chdir(PROJECT_ROOT)
    from src.pipeline.analysis import run_analysis
    from src.pipeline.scraper import scrape_world_data

    if args.model == "graphnet":
        run_training(
            None,
            rebuild=args.rebuild,
            model_choice="graphnet",
            load_from_checkpoint=args.load_from_checkpoint,
        )
        return

    df_world = _load_external_dataset_if_requested(args)
    if df_world is None:
        df_world = scrape_world_data(
            max_workers=args.max_workers,
            no_scrape=True,
            patches=args.patches,
        )
    run_analysis(
        df_world,
        patches=args.patches,
        no_analysis=args.no_analysis,
        plot=not args.no_plots,
        rebuild=args.rebuild,
    )


def train_cmd(argv: Optional[List[str]] = None) -> None:
    """Train DraftTransformer and/or DraftMLP models on cached or HF match data."""
    parser = argparse.ArgumentParser(
        prog="train",
        description="Train draft prediction models on cached match datasets.",
    )
    parser.add_argument(
        "--model",
        choices=["graphnet", "transformer", "mlp", "both", "all"],
        default="graphnet",
        help="Model to train: 'graphnet' (default), 'transformer', 'mlp', 'both' (mlp+transformer), or 'all'.",
    )
    parser.add_argument(
        "--patches",
        nargs="+",
        default=None,
        help="Patch(es) to include (defaults to most frequent patch in data).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuild of game_states.pt before training.",
    )
    parser.add_argument(
        "--load-from-checkpoint",
        action="store_true",
        help="Resume training from the latest saved checkpoint.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Max concurrent region loaders.",
    )
    _add_dataset_source_args(parser)
    args = parser.parse_args(argv)

    _ensure_project_on_sys_path()
    if PROJECT_ROOT.is_dir():
        os.chdir(PROJECT_ROOT)
    from src.pipeline.analysis import run_analysis
    from src.pipeline.scraper import scrape_world_data
    from src.pipeline.training import run_training

    if args.model == "graphnet":
        run_training(
            None,
            rebuild=args.rebuild,
            model_choice="graphnet",
            load_from_checkpoint=args.load_from_checkpoint,
        )
        return

    df_world = _load_external_dataset_if_requested(args)
    if df_world is None:
        df_world = scrape_world_data(
            max_workers=args.max_workers,
            no_scrape=True,
            patches=args.patches,
        )
    matches_states = run_analysis(
        df_world,
        patches=args.patches,
        no_analysis=True,
        plot=False,
        rebuild=args.rebuild,
    )
    if args.model in ("both", "all"):
        run_training(
            matches_states,
            rebuild=args.rebuild,
            model_choice="mlp",
            load_from_checkpoint=args.load_from_checkpoint,
        )
        run_training(
            matches_states,
            rebuild=False,
            model_choice="transformer",
            load_from_checkpoint=args.load_from_checkpoint,
        )
        if args.model == "all":
            run_training(
                None,
                rebuild=args.rebuild,
                model_choice="graphnet",
                load_from_checkpoint=args.load_from_checkpoint,
            )
    else:
        run_training(
            matches_states,
            rebuild=args.rebuild,
            model_choice=args.model,
            load_from_checkpoint=args.load_from_checkpoint,
        )


def pipeline_cmd(argv: Optional[List[str]] = None) -> None:
    """Run the full scraping, analysis, and training pipeline."""
    parser = argparse.ArgumentParser(
        prog="pipeline",
        description="Run scraping, analysis, and training pipelines end-to-end.",
    )
    parser.add_argument(
        "--no-scrape",
        action="store_true",
        help="Skip scraping and use cached datasets.",
    )
    parser.add_argument("--no-analysis", action="store_true", help="Skip analysis.")
    parser.add_argument("--no-train", action="store_true", help="Skip training.")
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Disable matplotlib plots during analysis.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuild of preprocessed datasets before training.",
    )
    parser.add_argument(
        "--model",
        choices=["graphnet", "transformer", "mlp", "both", "all"],
        default="graphnet",
        help="Model to train: 'graphnet' (default), 'transformer', 'mlp', 'both' (mlp+transformer), or 'all'.",
    )
    parser.add_argument(
        "--patches",
        nargs="+",
        default=None,
        help="Patch(es) to scrape and analyze.",
    )
    parser.add_argument(
        "--since",
        type=str,
        default=None,
        help="Only fetch matches created on/after YYYY-MM-DD.",
    )
    parser.add_argument(
        "--game-count",
        type=int,
        default=100,
        help="Number of recent ranked games per player (default: 100).",
    )
    parser.add_argument(
        "--match-workers",
        type=int,
        default=4,
        help="Concurrent match fetch threads per region (default: 4).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Max concurrent region workers.",
    )
    parser.add_argument(
        "--fresh",
        "--fresh-scrape",
        dest="fresh",
        action="store_true",
        help="Ignore cached scrape state and scrape from scratch.",
    )
    parser.add_argument(
        "--load-from-checkpoint",
        action="store_true",
        help="Resume training from the latest saved checkpoint.",
    )
    _add_dataset_source_args(parser)
    args = parser.parse_args(argv)

    _ensure_project_on_sys_path()
    if PROJECT_ROOT.is_dir():
        os.chdir(PROJECT_ROOT)
    from src.pipeline.analysis import run_analysis
    from src.pipeline.scraper import scrape_world_data
    from src.pipeline.training import run_training

    if args.model == "graphnet":
        run_training(
            None,
            rebuild=args.rebuild,
            model_choice="graphnet",
            load_from_checkpoint=args.load_from_checkpoint,
        )
        return

    df_world = _load_external_dataset_if_requested(args)
    if df_world is None:
        stop_event = threading.Event()
        with _stop_signal_handlers(stop_event):
            df_world = scrape_world_data(
                max_workers=args.max_workers,
                no_scrape=args.no_scrape,
                patches=args.patches,
                game_count=args.game_count,
                start_time=_parse_since(args.since),
                match_workers=args.match_workers,
                stop_event=stop_event,
                fresh=args.fresh,
            )

        if stop_event.is_set():
            print("Scraping interrompu proprement ; analyse et entraînement ignorés.")
            return

    matches_states = run_analysis(
        df_world,
        patches=args.patches,
        no_analysis=args.no_analysis,
        plot=not args.no_plots,
        rebuild=args.rebuild,
    )

    if not args.no_train:
        if args.model == "both":
            run_training(
                matches_states,
                rebuild=args.rebuild,
                model_choice="mlp",
                load_from_checkpoint=args.load_from_checkpoint,
            )
            run_training(
                matches_states,
                rebuild=False,
                model_choice="transformer",
                load_from_checkpoint=args.load_from_checkpoint,
            )
        else:
            run_training(
                matches_states,
                rebuild=args.rebuild,
                model_choice=args.model,
                load_from_checkpoint=args.load_from_checkpoint,
            )


def backend_cmd(argv: Optional[List[str]] = None) -> None:
    """Start the FastAPI backend server with Uvicorn."""
    parser = argparse.ArgumentParser(
        prog="backend",
        description="Start the FastAPI backend server.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind port (default: 8000).",
    )
    parser.add_argument(
        "--no-reload",
        action="store_true",
        help="Disable Uvicorn auto-reload.",
    )
    args = parser.parse_args(argv)

    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "app.backend.app:fastapi_app",
        "--host",
        args.host,
        "--port",
        str(args.port),
    ]
    if not args.no_reload:
        cmd.append("--reload")
    _run_subprocess(cmd, cwd=PROJECT_ROOT)


def frontend_cmd(argv: Optional[List[str]] = None) -> None:
    """Start the React/Vite frontend development server."""
    parser = argparse.ArgumentParser(
        prog="frontend",
        description="Start the React/Vite frontend dev server.",
    )
    _, extra = parser.parse_known_args(argv)
    cmd = ["npm", "run", "dev", *extra]
    _run_subprocess(cmd, cwd=PROJECT_ROOT / "app" / "frontend")


def _signal_process(proc: subprocess.Popen[bytes], sig: int) -> None:
    pid = getattr(proc, "pid", None)
    if isinstance(pid, int) and pid > 0 and hasattr(os, "killpg"):
        try:
            os.killpg(os.getpgid(pid), sig)
            return
        except (ProcessLookupError, PermissionError, OSError, TypeError):
            pass
    if sig == signal.SIGKILL:
        proc.kill()
    else:
        proc.terminate()


def _terminate_process(proc: Optional[subprocess.Popen[bytes]]) -> None:
    if proc is None or proc.poll() is not None:
        return
    _signal_process(proc, signal.SIGTERM)
    try:
        proc.wait(timeout=5)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        _signal_process(proc, signal.SIGKILL)
        try:
            proc.wait(timeout=2)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            pass


def dev_cmd(argv: Optional[List[str]] = None) -> None:
    """Start both FastAPI backend and React/Vite frontend concurrently."""
    parser = argparse.ArgumentParser(
        prog="dev",
        description="Run backend and frontend development servers together.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Backend host (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Backend port (default: 8000).",
    )
    parser.add_argument(
        "--no-reload",
        action="store_true",
        help="Disable Uvicorn auto-reload.",
    )
    args = parser.parse_args(argv)

    backend_args = [
        sys.executable,
        "-m",
        "uvicorn",
        "app.backend.app:fastapi_app",
        "--host",
        args.host,
        "--port",
        str(args.port),
    ]
    if not args.no_reload:
        backend_args.append("--reload")

    frontend_args = ["npm", "run", "dev"]

    backend_proc: Optional[subprocess.Popen[bytes]] = None
    frontend_proc: Optional[subprocess.Popen[bytes]] = None

    prev_sigterm = None
    is_main = threading.current_thread() is threading.main_thread()
    if is_main:
        prev_sigterm = signal.getsignal(signal.SIGTERM)

        def _handle_sigterm(_signum: int, _frame: object) -> None:
            raise KeyboardInterrupt()

        signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        backend_proc = subprocess.Popen(
            backend_args, cwd=PROJECT_ROOT, start_new_session=True
        )
        frontend_proc = subprocess.Popen(
            frontend_args, cwd=PROJECT_ROOT / "app" / "frontend", start_new_session=True
        )

        while True:
            if backend_proc.poll() is not None or frontend_proc.poll() is not None:
                break
            try:
                backend_proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                continue
    except KeyboardInterrupt:
        pass
    finally:
        _terminate_process(backend_proc)
        _terminate_process(frontend_proc)
        if is_main and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)


def test_cmd(argv: Optional[List[str]] = None) -> None:
    """Run the pytest test suite."""
    extra = sys.argv[1:] if argv is None else argv
    _run_subprocess([sys.executable, "-m", "pytest", *extra], cwd=PROJECT_ROOT)


def lint_cmd(argv: Optional[List[str]] = None) -> None:
    """Run flake8 and black formatting checks (or format with --fix)."""
    parser = argparse.ArgumentParser(
        prog="lint",
        description="Run flake8 and black checks on Python sources.",
    )
    parser.add_argument(
        "--fix",
        action="store_true",
        help="Auto-format code with black before running flake8.",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        default=["src", "app/backend"],
        help="Paths to lint (default: src app/backend).",
    )
    args = parser.parse_args(argv)

    if args.fix:
        _run_subprocess([sys.executable, "-m", "black", *args.paths], cwd=PROJECT_ROOT)
    else:
        _run_subprocess(
            [sys.executable, "-m", "black", "--check", *args.paths], cwd=PROJECT_ROOT
        )
    _run_subprocess([sys.executable, "-m", "flake8", *args.paths], cwd=PROJECT_ROOT)


def clean_cmd(argv: Optional[List[str]] = None) -> None:
    """Remove generated datasets, matrices, and model checkpoints."""
    parser = argparse.ArgumentParser(
        prog="clean",
        description="Clean scraped datasets, matrices, and trained model checkpoints.",
    )
    parser.add_argument(
        "-y",
        "--yes",
        action="store_true",
        help="Delete files without interactive confirmation.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show files that would be deleted without removing them.",
    )
    args = parser.parse_args(argv)

    targets = clean_paths(PROJECT_ROOT, dry_run=True)
    if not targets:
        print("Aucun fichier à nettoyer.")
        return

    print("Éléments ciblés pour suppression :")
    for target in targets:
        try:
            display = target.relative_to(PROJECT_ROOT)
        except ValueError:
            display = target
        print(f"  - {display}")

    if args.dry_run:
        print(f"(dry-run) {len(targets)} élément(s) seraient supprimés.")
        return

    if not args.yes:
        reply = input("Confirmer la suppression ? [y/N] ").strip().lower()
        if reply not in {"y", "yes", "o", "oui"}:
            print("Nettoyage annulé.")
            return

    removed = clean_paths(PROJECT_ROOT, dry_run=False)
    print(f"{len(removed)} élément(s) supprimé(s).")


def upload_hf_cmd(argv: Optional[List[str]] = None) -> None:
    """Upload trained model weights to Hugging Face Hub."""
    extra = sys.argv[1:] if argv is None else argv
    _run_subprocess(
        [sys.executable, "-m", "app.backend.upload_models_hf", *extra],
        cwd=PROJECT_ROOT,
    )


def upload_dataset_cmd(argv: Optional[List[str]] = None) -> None:
    """Consolidate scraped JSON batches to Parquet and upload to HF Datasets."""
    parser = argparse.ArgumentParser(
        prog="upload-dataset",
        description="Export scraped matches to Parquet and upload to Hugging Face.",
    )
    parser.add_argument(
        "--repo-id",
        default=None,
        help="HF dataset repo id (defaults to HF_DATASET_REPO in .env).",
    )
    parser.add_argument(
        "--patches",
        nargs="+",
        default=None,
        help="Optional patch filter (e.g. --patches 16.23 16.24).",
    )
    parser.add_argument(
        "--file",
        dest="filename",
        default=None,
        help="Target Parquet filename in the HF repo.",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Create the HF dataset repo as public (default: private).",
    )
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Only export the consolidated .parquet locally without uploading.",
    )
    parser.add_argument(
        "--dataset-file",
        default=None,
        help="Upload an existing local .parquet file directly without re-exporting.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force re-exporting from JSONs even if the .parquet already exists.",
    )
    args = parser.parse_args(argv)

    _ensure_project_on_sys_path()
    if PROJECT_ROOT.is_dir():
        os.chdir(PROJECT_ROOT)
    from src.utils.hf_dataset import export_dataset_parquet, upload_dataset_hf

    if args.local_only:
        out = export_dataset_parquet(patches=args.patches)
        print(f"Dataset exporté localement : {out}")
        return

    repo_id = _resolve_hf_repo(args.repo_id)
    local_pq = upload_dataset_hf(
        repo_id=repo_id,
        filename=args.filename,
        patches=args.patches,
        private=not args.public,
        dataset_file=args.dataset_file,
        rebuild=args.rebuild,
    )
    print(f"Dataset uploadé : {local_pq} -> hf://datasets/{repo_id}")


def download_dataset_cmd(argv: Optional[List[str]] = None) -> None:
    """Download a consolidated Parquet dataset from Hugging Face Datasets."""
    parser = argparse.ArgumentParser(
        prog="download-dataset",
        description="Download a Parquet dataset from Hugging Face Datasets.",
    )
    parser.add_argument(
        "--repo-id",
        default=None,
        help="HF dataset repo id (defaults to HF_DATASET_REPO in .env).",
    )
    parser.add_argument(
        "--file",
        dest="filename",
        default="latest.parquet",
        help="Parquet filename inside the HF repo (default: latest.parquet).",
    )
    parser.add_argument(
        "--output-dir",
        default="./data/processed",
        help="Local destination folder (default: ./data/processed).",
    )
    args = parser.parse_args(argv)

    _ensure_project_on_sys_path()
    if PROJECT_ROOT.is_dir():
        os.chdir(PROJECT_ROOT)
    from src.utils.hf_dataset import download_dataset_hf

    repo_id = _resolve_hf_repo(args.repo_id)
    dest = download_dataset_hf(
        repo_id=repo_id,
        filename=args.filename,
        output_dir=args.output_dir,
    )
    print(f"Dataset téléchargé : {dest}")


def help_cmd(argv: Optional[List[str]] = None) -> None:
    """Display all available project CLI commands."""
    parser = argparse.ArgumentParser(
        prog="lol-draft-prediction",
        description="Commandes CLI disponibles pour lol-draft-prediction.",
    )
    parser.parse_args(argv)

    commands = [
        ("lol-draft-prediction", "Affiche cette aide et la liste des commandes"),
        ("scrap", "Scrape les matchs Ranked SoloQ (reprise automatique)"),
        ("analyze", "Calcule matrices & game_states (local ou --from-hf)"),
        ("train", "Entraîne Transformer et/ou MLP (local ou --from-hf)"),
        ("pipeline", "Lance le pipeline complet (scrap -> analyze -> train)"),
        ("backend", "Démarre le serveur FastAPI (Uvicorn)"),
        ("frontend", "Démarre le serveur de dev React/Vite"),
        ("dev", "Démarre backend + frontend simultanément"),
        ("test", "Exécute la suite de tests pytest"),
        ("lint", "Vérifie le style avec black et flake8 (--fix pour formater)"),
        ("clean", "Supprime datasets, matrices et checkpoints (--yes / --dry-run)"),
        ("upload-hf", "Publie les poids .pth sur Hugging Face Hub"),
        ("upload-dataset", "Consolide en Parquet et publie sur HF Datasets"),
        ("download-dataset", "Télécharge un dataset Parquet depuis HF Datasets"),
    ]
    print("Commandes disponibles (via `uv run <commande> --help`) :\n")
    for name, desc in commands:
        print(f"  {name:<22} {desc}")
