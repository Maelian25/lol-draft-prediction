import argparse
from datetime import datetime, timezone
import signal
import threading
from time import perf_counter

from src.pipeline import *
from src.utils import *
from src.utils.logger_config import log_section

logger = get_logger("Main", "main_file.log")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run scraping, analysis and training pipelines."
    )
    parser.add_argument(
        "--no-scrape",
        action="store_true",
        help="Skip scraping/loading datasets (use existing data).",
    )
    parser.add_argument("--no-train", action="store_true", help="Skip training phase.")
    parser.add_argument("--no-analysis", action="store_true", help="Skip analysis.")
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Max workers for scraping threads.",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuild of preprocessed datasets before training.",
    )
    parser.add_argument(
        "--model",
        choices=["transformer", "mlp", "both"],
        default="transformer",
        help="Model to train: 'transformer' (default), 'mlp', or 'both'.",
    )
    parser.add_argument(
        "--patches",
        nargs="+",
        default=None,
        help=(
            "Patch(es) to scrape and analyze (e.g. --patches 16.24 or 16.23 16.24). "
            "Defaults to latest patch in data."
        ),
    )
    parser.add_argument(
        "--game-count",
        type=int,
        default=100,
        help="Number of recent ranked games to fetch per player (default: 100).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Disable matplotlib plots during analysis.",
    )
    parser.add_argument(
        "--since",
        type=str,
        default=None,
        help="Only fetch match IDs created on/after this date (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--match-workers",
        type=int,
        default=4,
        help="Concurrent match fetch threads per region (default: 4).",
    )
    parser.add_argument(
        "--fresh-scrape",
        action="store_true",
        help="Ignore cached scrape state and scrape from scratch.",
    )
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
    return parser.parse_args()


def main():
    args = parse_args()

    stop_event = threading.Event()

    def _handle_signal(signum, _frame):
        stop_event.set()
        logger.warning(
            f"Received signal {signum}; flushing pending batches "
            "and stopping gracefully..."
        )

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    start_time = None
    if args.since:
        dt = datetime.strptime(args.since, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        start_time = int(dt.timestamp())

    t_pipeline_start = perf_counter()
    try:
        log_section(logger, "Pipeline Start")
        logger.info(
            f"Config: model={args.model} | patches={args.patches or 'auto'} | "
            f"since={args.since or 'none'} | game_count={args.game_count} | "
            f"match_workers={args.match_workers} | no_scrape={args.no_scrape} | "
            f"fresh_scrape={args.fresh_scrape} | no_analysis={args.no_analysis} | "
            f"no_train={args.no_train} | rebuild={args.rebuild}"
        )

        log_section(logger, "Stage 1: Scraping / Loading")
        t0 = perf_counter()
        if args.dataset_file or args.from_hf is not None:
            import os
            from src.utils.hf_dataset import load_world_dataset

            hf_repo = None
            if args.from_hf is not None:
                hf_repo = args.from_hf or os.getenv("HF_DATASET_REPO")
                if not hf_repo:
                    raise SystemExit(
                        "Pass --from-hf <user/repo> or set HF_DATASET_REPO in .env."
                    )
            df_world = load_world_dataset(
                hf_repo=hf_repo,
                hf_file=args.hf_file,
                dataset_file=args.dataset_file,
                patches=args.patches,
            )
        else:
            df_world = scrape_world_data(
                max_workers=args.max_workers,
                no_scrape=args.no_scrape,
                patches=args.patches,
                game_count=args.game_count,
                start_time=start_time,
                match_workers=args.match_workers,
                stop_event=stop_event,
                fresh=args.fresh_scrape,
            )
        logger.info(
            f"Stage 1 finished in {perf_counter() - t0:.1f}s ({len(df_world)} matches)"
        )

        if stop_event.is_set():
            logger.info(
                "Scraping interrupted gracefully; skipping analysis and training."
            )
            return

        log_section(logger, "Stage 2: Analysis & Matrices")
        t1 = perf_counter()
        matches_states = run_analysis(
            df_world,
            patches=args.patches,
            no_analysis=args.no_analysis,
            plot=not args.no_plots,
            rebuild=args.rebuild,
        )
        logger.info(
            f"Stage 2 finished in {perf_counter() - t1:.1f}s "
            f"({len(matches_states)} draft states)"
        )

        if not args.no_train:
            log_section(logger, f"Stage 3: Training ({args.model})")
            t2 = perf_counter()
            if args.model == "both":
                run_training(matches_states, rebuild=args.rebuild, model_choice="mlp")
                run_training(matches_states, rebuild=False, model_choice="transformer")
            else:
                run_training(
                    matches_states, rebuild=args.rebuild, model_choice=args.model
                )
            logger.info(f"Stage 3 finished in {perf_counter() - t2:.1f}s")
        else:
            logger.info("Training skipped (--no-train)")

    except Exception as e:
        logger.critical(f"Fatal error: {e}", exc_info=True)
        raise

    finally:
        logger.info(f"Pipeline finished in {perf_counter() - t_pipeline_start:.1f}s")


if __name__ == "__main__":
    main()
