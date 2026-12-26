"""Classic CLI pipeline entrypoint delegating to `src.lol_draft_prediction.cli.pipeline_cmd`."""

from src.lol_draft_prediction.cli import pipeline_cmd

if __name__ == "__main__":
    pipeline_cmd()
