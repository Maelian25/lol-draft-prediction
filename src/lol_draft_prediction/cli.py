"""Compact, unified CLI entrypoints for lol-draft-prediction."""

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
    return candidate if (candidate / "pyproject.toml").is_file() else Path.cwd()


PROJECT_ROOT: Path = _resolve_project_root()
MODEL_CHOICES = ("v3", "oracle", "graphnet", "transformer", "mlp", "both", "all")

CLEAN_PATTERNS: tuple[str, ...] = (
    "data/datasets/*",
    "data/v3/*",
    "data/representation/game_states.*",
    "data/representation/champion_embeddings.parquet",
    "data/representation/ddragon_champions_cache*.json",
    "data/matrices/counter_matrix.parquet",
    "data/matrices/synergy_matrix.parquet",
    "data/V3_checkpoints/*",
    "data/ORACLE_checkpoints/*",
    "data/GRAPHNET_checkpoints/*",
    "data/MLP_checkpoints/*",
    "data/TRANSFORMER_checkpoints/*",
    "app/backend/models/*.pth",
)


def _activate_root() -> None:
    root_str = str(PROJECT_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    if PROJECT_ROOT.is_dir():
        os.chdir(PROJECT_ROOT)


def _parse_since(since: Optional[str]) -> Optional[int]:
    if not since:
        return None
    return int(datetime.strptime(since, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp())


@contextmanager
def _stop_signal_handlers(stop_event: threading.Event) -> Iterator[None]:
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def _on_sig(_signum: int, _frame: object) -> None:
        stop_event.set()
        print("\nInterruption reçue, sauvegarde du lot en cours...", file=sys.stderr, flush=True)

    prev_int, prev_term = signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)


def _run_subprocess(cmd: Sequence[str], cwd: Optional[Path] = None) -> None:
    res = subprocess.run(list(cmd), cwd=cwd or PROJECT_ROOT)
    if res.returncode != 0:
        raise SystemExit(res.returncode)


def clean_paths(root: Path, dry_run: bool = False) -> List[Path]:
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


def _add_scrape_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--patches", nargs="+", default=None, help="Patch(es) to include (e.g. 16.23 16.24).")
    p.add_argument("--since", type=str, default=None, help="Only fetch matches on/after YYYY-MM-DD.")
    p.add_argument("--game-count", type=int, default=100, help="Recent ranked games per player.")
    p.add_argument("--match-workers", type=int, default=4, help="Concurrent match fetch threads per region.")
    p.add_argument("--max-workers", type=int, default=None, help="Max concurrent region workers.")
    p.add_argument("--fresh", "--fresh-scrape", dest="fresh", action="store_true", help="Scrape from scratch.")


def _add_dataset_source_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--from-hf", nargs="?", const="", default=None, metavar="REPO_ID")
    p.add_argument("--hf-file", default="latest.parquet")
    p.add_argument("--dataset-file", default=None)


def _resolve_hf_repo(repo_arg: Optional[str]) -> str:
    from dotenv import load_dotenv

    load_dotenv()
    repo = repo_arg or os.getenv("HF_DATASET_REPO")
    if not repo:
        raise SystemExit("Aucun repo HF fourni : passe --repo-id / --from-hf <user/repo> ou définis HF_DATASET_REPO.")
    return repo


def _load_external_dataset_if_requested(args: argparse.Namespace):
    if not args.dataset_file and args.from_hf is None:
        return None
    from src.utils.hf_dataset import load_world_dataset

    hf_repo = _resolve_hf_repo(args.from_hf) if args.from_hf is not None else None
    return load_world_dataset(
        hf_repo=hf_repo, hf_file=args.hf_file, dataset_file=args.dataset_file, patches=args.patches
    )


def _expand_model_targets(choice: str) -> List[str]:
    if choice == "both":
        return ["mlp", "transformer"]
    if choice == "all":
        return ["mlp", "transformer", "graphnet", "v3", "oracle"]
    return [choice]


def scrap_cmd(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(prog="scrap", description="Scrape Ranked SoloQ matches (resumable).")
    _add_scrape_args(p)
    p.add_argument("--no-scrape", action="store_true", help="Only load cached datasets.")
    args = p.parse_args(argv)

    _activate_root()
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


def analyze_cmd(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(prog="analyze", description="Analyze datasets and build matrices/states.")
    p.add_argument("--patches", nargs="+", default=None)
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--no-analysis", action="store_true")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--max-workers", type=int, default=None)
    _add_dataset_source_args(p)
    args = p.parse_args(argv)

    _activate_root()
    from src.pipeline.analysis import run_analysis
    from src.pipeline.scraper import scrape_world_data

    df_world = _load_external_dataset_if_requested(args)
    if df_world is None:
        df_world = scrape_world_data(max_workers=args.max_workers, no_scrape=True, patches=args.patches)
    run_analysis(
        df_world, patches=args.patches, no_analysis=args.no_analysis, plot=not args.no_plots, rebuild=args.rebuild
    )


def train_cmd(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(prog="train", description="Train registered draft prediction models.")
    p.add_argument("--model", choices=MODEL_CHOICES, default="v3")
    p.add_argument("--patches", nargs="+", default=None)
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--load-from-checkpoint", action="store_true")
    p.add_argument("--max-workers", type=int, default=None)
    _add_dataset_source_args(p)
    args = p.parse_args(argv)

    _activate_root()
    from src.pipeline.analysis import run_analysis
    from src.pipeline.scraper import scrape_world_data
    from src.pipeline.training import run_training

    targets = _expand_model_targets(args.model)
    matches_states = None
    if args.dataset_file or args.from_hf is not None or any(m in ("mlp", "transformer") for m in targets):
        df_world = _load_external_dataset_if_requested(args)
        if df_world is None:
            df_world = scrape_world_data(max_workers=args.max_workers, no_scrape=True, patches=args.patches)
        matches_states = run_analysis(
            df_world, patches=args.patches, no_analysis=True, plot=False, rebuild=args.rebuild
        )

    for idx, target in enumerate(targets):
        run_training(
            matches_states,
            rebuild=(args.rebuild if idx == 0 else False),
            model_choice=target,
            load_from_checkpoint=args.load_from_checkpoint,
        )


def pipeline_cmd(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(prog="pipeline", description="Run scraping, analysis, and training end-to-end.")
    p.add_argument("--no-scrape", action="store_true")
    p.add_argument("--no-analysis", action="store_true")
    p.add_argument("--no-train", action="store_true")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--model", choices=MODEL_CHOICES, default="v3")
    p.add_argument("--load-from-checkpoint", action="store_true")
    _add_scrape_args(p)
    _add_dataset_source_args(p)
    args = p.parse_args(argv)

    _activate_root()
    from src.pipeline.analysis import run_analysis
    from src.pipeline.scraper import scrape_world_data
    from src.pipeline.training import run_training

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
        df_world, patches=args.patches, no_analysis=args.no_analysis, plot=not args.no_plots, rebuild=args.rebuild
    )

    if not args.no_train:
        for idx, target in enumerate(_expand_model_targets(args.model)):
            run_training(
                matches_states,
                rebuild=(args.rebuild if idx == 0 else False),
                model_choice=target,
                load_from_checkpoint=args.load_from_checkpoint,
            )


def _uvicorn_args(host: str, port: int, no_reload: bool) -> List[str]:
    cmd = [sys.executable, "-m", "uvicorn", "app.backend.app:fastapi_app", "--host", host, "--port", str(port)]
    if not no_reload:
        cmd.append("--reload")
    return cmd


def backend_cmd(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(prog="backend", description="Start FastAPI backend server.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-reload", action="store_true")
    args = p.parse_args(argv)
    _run_subprocess(_uvicorn_args(args.host, args.port, args.no_reload), cwd=PROJECT_ROOT)


def frontend_cmd(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(prog="frontend", description="Start React/Vite dev server.")
    _, extra = p.parse_known_args(argv)
    _run_subprocess(["npm", "run", "dev", *extra], cwd=PROJECT_ROOT / "app" / "frontend")


def _signal_process(proc: subprocess.Popen[bytes], sig: int) -> None:
    pid = getattr(proc, "pid", None)
    if isinstance(pid, int) and pid > 0 and hasattr(os, "killpg"):
        try:
            os.killpg(os.getpgid(pid), sig)
            return
        except (ProcessLookupError, PermissionError, OSError, TypeError):
            pass
    proc.kill() if sig == signal.SIGKILL else proc.terminate()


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
    p = argparse.ArgumentParser(prog="dev", description="Run backend and frontend dev servers together.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-reload", action="store_true")
    args = p.parse_args(argv)

    backend_proc: Optional[subprocess.Popen[bytes]] = None
    frontend_proc: Optional[subprocess.Popen[bytes]] = None
    is_main = threading.current_thread() is threading.main_thread()
    prev_sigterm = signal.getsignal(signal.SIGTERM) if is_main else None
    if is_main:
        signal.signal(signal.SIGTERM, lambda _s, _f: (_ for _ in ()).throw(KeyboardInterrupt()))

    try:
        backend_proc = subprocess.Popen(
            _uvicorn_args(args.host, args.port, args.no_reload), cwd=PROJECT_ROOT, start_new_session=True
        )
        frontend_proc = subprocess.Popen(
            ["npm", "run", "dev"], cwd=PROJECT_ROOT / "app" / "frontend", start_new_session=True
        )
        while backend_proc.poll() is None and frontend_proc.poll() is None:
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
    extra = sys.argv[1:] if argv is None else argv
    _run_subprocess([sys.executable, "-m", "pytest", *extra], cwd=PROJECT_ROOT)


def lint_cmd(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(prog="lint", description="Run black and flake8 checks.")
    p.add_argument("--fix", action="store_true")
    p.add_argument("paths", nargs="*", default=["src", "app/backend"])
    args = p.parse_args(argv)
    black_cmd = [sys.executable, "-m", "black", *([] if args.fix else ["--check"]), *args.paths]
    _run_subprocess(black_cmd, cwd=PROJECT_ROOT)
    _run_subprocess([sys.executable, "-m", "flake8", *args.paths], cwd=PROJECT_ROOT)


def clean_cmd(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(prog="clean", description="Clean generated datasets, matrices, and checkpoints.")
    p.add_argument("-y", "--yes", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)

    targets = clean_paths(PROJECT_ROOT, dry_run=True)
    if not targets:
        print("Aucun fichier à nettoyer.")
        return
    print("Éléments ciblés pour suppression :")
    for t in targets:
        print(f"  - {t.relative_to(PROJECT_ROOT) if t.is_relative_to(PROJECT_ROOT) else t}")
    if args.dry_run:
        print(f"(dry-run) {len(targets)} élément(s) seraient supprimés.")
        return
    if not args.yes and input("Confirmer la suppression ? [y/N] ").strip().lower() not in {"y", "yes", "o", "oui"}:
        print("Nettoyage annulé.")
        return
    print(f"{len(clean_paths(PROJECT_ROOT, dry_run=False))} élément(s) supprimé(s).")


def upload_hf_cmd(argv: Optional[List[str]] = None) -> None:
    extra = sys.argv[1:] if argv is None else argv
    _run_subprocess([sys.executable, "-m", "app.backend.upload_models_hf", *extra], cwd=PROJECT_ROOT)


def upload_dataset_cmd(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(prog="upload-dataset", description="Export Parquet dataset and upload to HF.")
    p.add_argument("--repo-id", default=None)
    p.add_argument("--patches", nargs="+", default=None)
    p.add_argument("--file", dest="filename", default=None)
    p.add_argument("--public", action="store_true")
    p.add_argument("--local-only", action="store_true")
    p.add_argument("--dataset-file", default=None)
    p.add_argument("--rebuild", action="store_true")
    args = p.parse_args(argv)

    _activate_root()
    from src.utils.hf_dataset import export_dataset_parquet, upload_dataset_hf

    if args.local_only:
        print(f"Dataset exporté localement : {export_dataset_parquet(patches=args.patches)}")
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
    p = argparse.ArgumentParser(prog="download-dataset", description="Download Parquet dataset from HF.")
    p.add_argument("--repo-id", default=None)
    p.add_argument("--file", dest="filename", default="latest.parquet")
    p.add_argument("--output-dir", default="./data/processed")
    args = p.parse_args(argv)

    _activate_root()
    from src.utils.hf_dataset import download_dataset_hf

    print(f"Dataset téléchargé : {download_dataset_hf(repo_id=_resolve_hf_repo(args.repo_id), filename=args.filename, output_dir=args.output_dir)}")


def help_cmd(argv: Optional[List[str]] = None) -> None:
    argparse.ArgumentParser(prog="lol-draft-prediction").parse_args(argv)
    commands = [
        ("lol-draft-prediction", "Affiche cette aide et la liste des commandes"),
        ("scrap", "Scrape les matchs Ranked SoloQ (reprise automatique)"),
        ("analyze", "Calcule matrices & game_states (local ou --from-hf)"),
        ("train", "Entraîne v3, oracle, graphnet, transformer, mlp ou all via UnifiedTrainer"),
        ("pipeline", "Lance le pipeline complet (scrap -> analyze -> train)"),
        ("backend", "Démarre le serveur FastAPI (Uvicorn)"),
        ("frontend", "Démarre le serveur de dev React/Vite"),
        ("dev", "Démarre backend + frontend simultanément"),
        ("test", "Exécute la suite de tests pytest"),
        ("lint", "Vérifie le style avec black et flake8 (--fix pour formater)"),
        ("clean", "Supprime datasets, matrices et checkpoints (--yes / --dry-run)"),
        ("upload-hf", "Publie les poids .pth et wr_ensemble.pt sur Hugging Face Hub"),
        ("upload-dataset", "Consolide en Parquet et publie sur HF Datasets"),
        ("download-dataset", "Télécharge un dataset Parquet depuis HF Datasets"),
    ]
    print("Commandes disponibles (via `uv run <commande> --help`) :\n")
    for name, desc in commands:
        print(f"  {name:<22} {desc}")
