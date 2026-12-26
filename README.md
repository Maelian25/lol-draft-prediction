# League of Legends Draft Prediction

A machine learning pipeline and web application to predict optimal champion picks, bans, and win probabilities during League of Legends Ranked SoloQ drafts.

The project collects high-ELO match data (Challenger, Grandmaster, Master across EU, KR, and US), computes champion synergy/counter/PMI matrices and draft states, trains four PyTorch architectures (**DraftOracleNet v2**, **DraftGraphNet**, **DraftTransformer**, and **DraftMLP**), and serves live recommendations through a **FastAPI** backend and **React + Vite** 5-page frontend (`DraftPilot`).

---

## Project Layout

```text
main.py                        # Classic CLI pipeline entrypoint
pyproject.toml                 # Dependencies, pytest config, and [project.scripts] CLI commands
documentation/                 # Detailed guides (CLI, scraping, Hugging Face, retraining)
src/
  lol_draft_prediction/cli.py  # Short CLI commands (scrap, analyze, train, dev, clean, ...)
  pipeline/                    # Scraping, analysis, and training orchestration
  data_scrapping/              # Riot API dataset extractor & atomic resume state
  analysis/                    # EDA, champion stats, synergy/counter matrices
  ML_models/                   # DraftOracleNet v2, DraftGraphNet (GNN), DraftTransformer, DraftMLP
  ML_training/                 # oracle_data/train_oracle_net, graph_data/train_graph_net, TrainerClass
  utils/                       # Riot rate limiter, Data Dragon helper, HF Parquet sync
app/
  backend/                     # FastAPI inference API, tests, and HF model uploader
  frontend/                    # React + TypeScript + Vite web interface
tests/                         # Unit tests for resumable scraping, CLI, and HF datasets
data/                          # Local datasets, matrices, representations, checkpoints
```

---

## Quickstart

### 1. Install dependencies (`uv`)

```bash
uv sync
source .venv/bin/activate
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Set `RIOT_API_KEY` in `.env` for scraping (and optionally `HF_TOKEN` / `HF_DATASET_REPO` for Hugging Face sync).

### 3. Run the web app

```bash
dev
```

Opens FastAPI on `http://127.0.0.1:8000` and Vite on `http://localhost:5173` (`Ctrl+C` stops both cleanly).

---

## Short CLI Commands

Once `.venv` is activated (or prefixed with `uv run <cmd>`), you can run any workflow with a single command — or from VS Code via **`Cmd+Shift+P` → Tasks: Run Task**:

| Command | Description |
|---|---|
| `lol-draft-prediction` | List all available commands |
| `scrap` | Scrape Ranked SoloQ matches (resumable after `Ctrl+C`) |
| `analyze` | Build synergy/counter matrices and `game_states` (local or `--from-hf`) |
| `train` | Train `graphnet` (default), `transformer`, `mlp`, `both`, or `all` |
| `pipeline` | Run scraping → analysis → training end-to-end |
| `dev` / `backend` / `frontend` | Start FastAPI + React/Vite together or separately |
| `upload-dataset` / `download-dataset` | Export/sync consolidated `.parquet` datasets with Hugging Face Datasets |
| `upload-hf` | Upload trained `.pth` model weights to Hugging Face Hub |
| `uv run test` / `lint` / `clean` | Run pytest suite, check `black`/`flake8`, or clean local data/checkpoints |

### Common Examples

```bash
# Scrape the latest 2 patches (resumable if interrupted)
scrap --patches 16.23 16.24 --since 2026-11-18

# Consolidate scraped JSONs into Parquet and upload to Hugging Face Datasets
upload-dataset --patches 16.23 16.24

# Train both models directly from Hugging Face Datasets
train --from-hf --model both --rebuild

# Run tests & linters
uv run test -v
lint
```

---

## Documentation

For detailed guides and options, see the [`documentation/`](documentation/README.md) folder:

- [Quickstart & Index](documentation/README.md)
- [CLI Commands & VS Code Tasks](documentation/CLI_AND_VSCODE.md)
- [Scraping & Automatic Resume](documentation/SCRAPING_AND_RESUME.md)
- [Parquet Datasets & Hugging Face Hub](documentation/HUGGINGFACE_DATASETS.md)
- [New Patch Retraining & Web App Guide](documentation/RETRAINING_GUIDE.md)
- [Docker & Server Deployment](documentation/DEPLOYMENT_DOCKER.md)
