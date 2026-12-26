# CLI Commands & VS Code Tasks

All project commands are registered under `[project.scripts]` in `pyproject.toml` and implemented in `src/lol_draft_prediction/cli.py`.

## How to Invoke Commands

- **With `.venv` activated** (`source .venv/bin/activate`, automatic in VS Code's integrated terminal):
  ```bash
  scrap --patches 16.23 16.24 --since 2026-11-18
  ```
- **Without activating `.venv`**:
  ```bash
  uv run scrap --patches 16.23 16.24 --since 2026-11-18
  ```
- **Inspect options for any command**:
  ```bash
  scrap --help
  train --help
  upload-dataset --help
  ```

---

## Command Reference

| Command | Purpose | Common Examples |
|---|---|---|
| `lol-draft-prediction` | Print help and list all available commands | `lol-draft-prediction` |
| `scrap` | Scrape Ranked SoloQ matches (EU, KR, US) with automatic resume | `scrap --patches 16.23 16.24 --since 2026-11-18` |
| `analyze` | Compute stats, synergy/counter matrices, and `game_states` | `analyze --no-plots`, `analyze --from-hf --no-plots` |
| `train` | Train `v3` (default), `oracle`, `graphnet`, `transformer`, `mlp`, `both`, or `all` via `UnifiedTrainer` | `train --model v3 --rebuild`, `train --model all` |
| `pipeline` | Run the full pipeline (`scrap` → `analyze` → `train`) | `pipeline --patches 16.23 16.24 --no-plots --model all --rebuild` |
| `dev` | Start FastAPI backend **and** Vite frontend together (`Ctrl+C` stops both cleanly) | `dev`, `dev --port 8000` |
| `backend` | Start only the FastAPI backend (Uvicorn) | `backend`, `backend --port 8080 --no-reload` |
| `frontend` | Start only the React/Vite dev server (`app/frontend`) | `frontend` |
| `test` | Run `pytest` (use `uv run test` if your shell resolves the `test` builtin) | `uv run test -v` |
| `lint` | Check formatting (`black --check`) and style (`flake8`) | `lint`, `lint --fix` |
| `clean` | Remove datasets, matrices, caches, and checkpoints (prompts for confirmation) | `clean --dry-run`, `clean --yes` |
| `upload-hf` | Upload all registered `.pth` model checkpoints (`draftpilot_v3_model.pth`, `oracle_model.pth`, `synergy_graphnet_model.pth`, `sequence_transformer_model.pth`, `baseline_mlp_model.pth`) and `wr_ensemble.pt` to Hugging Face Hub | `upload-hf --repo-id user/lol-draft-models` |
| `upload-dataset` | Consolidate JSON batches to Parquet and upload to HF Datasets | `upload-dataset --patches 16.23 16.24` |
| `download-dataset` | Download a `.parquet` dataset from HF Datasets | `download-dataset --file latest.parquet` |

> **Shell builtin note (`test`)**: In `zsh`/`bash`, bare `test` resolves to the shell builtin instead of `.venv/bin/test`. Use `uv run test`, `.venv/bin/test`, or the VS Code `test` task.

---

## Running from VS Code

Tasks are defined in `.vscode/tasks.json` and call `${workspaceFolder}/.venv/bin/<command>` directly, so they work even if your default shell has not activated `.venv`.

1. Open the Command Palette: **`Cmd+Shift+P`** (macOS) or **`Ctrl+Shift+P`** (Windows/Linux).
2. Run **`Tasks: Run Task`**.
3. Pick any task:
   - `scrap` / `scrap (fresh)`
   - `analyze` / `analyze (from HF)`
   - `train (transformer)` / `train (both + rebuild)` / `train (from HF)`
   - `pipeline`
   - `dev (backend + frontend)` / `backend` / `frontend`
   - `test` / `lint` / `clean`
   - `upload-hf` / `upload-dataset` / `download-dataset`

If you add or modify entrypoints in `pyproject.toml`, run `uv sync --offline` to refresh `.venv/bin/`.
