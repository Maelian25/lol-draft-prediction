import argparse
from datetime import datetime, timezone
import os

from src.pipeline import *
from src.utils import *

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
        help="Patch(es) to scrape and analyze (e.g. --patches 16.24 or 16.23 16.24). Defaults to latest patch in data.",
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
    return parser.parse_args()


def main():
    args = parse_args()

    start_time = None
    if args.since:
        dt = datetime.strptime(args.since, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        start_time = int(dt.timestamp())

    try:
        logger.info("Starting pipeline")

        df_world = scrape_world_data(
            max_workers=args.max_workers,
            no_scrape=args.no_scrape,
            patches=args.patches,
            game_count=args.game_count,
            start_time=start_time,
            match_workers=args.match_workers,
        )

        matches_states = run_analysis(
            df_world,
            patches=args.patches,
            no_analysis=args.no_analysis,
            plot=not args.no_plots,
            rebuild=args.rebuild,
        )

        if not args.no_train:
            if args.model == "both":
                run_training(matches_states, rebuild=args.rebuild, model_choice="mlp")
                run_training(matches_states, rebuild=False, model_choice="transformer")
            else:
                run_training(matches_states, rebuild=args.rebuild, model_choice=args.model)
        else:
            logger.info("Training skipped (--no-train)")

    except Exception as e:
        logger.critical(f"Fatal error: {e}", exc_info=True)
        raise

    finally:
        logger.info("Pipeline finished")
        os._exit(0)


if __name__ == "__main__":
    main()
