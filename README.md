# League of Legends Draft Prediction

A machine learning pipeline and web app for predicting picks, bans, and win probabilities during League of Legends Ranked SoloQ drafts.

The project collects high-ELO match data (Challenger, Grandmaster, and Master across EU, KR, and US), builds role-aware matchup and synergy tables, trains four PyTorch/statistical models (**DraftV3Net**, **DraftGraphNet**, **DraftTransformer**, and **DraftMLP**), and serves live recommendations through a FastAPI backend and React + Vite frontend (`DraftPilot`).

## Models

| ID | Key | Architecture | Role-aware | Winrate | Notes |
|---|---|---|---|---|---|
| 4 | `v3` | `DraftV3Net` + LOO/OneHot-Role ensemble | Yes (per-pick role slots) | Exact antisymmetric LOO + OneHot-Role (`54.55%` Acc, `0.5592` AUC, `0.2471` Brier) | Default model. Trained from raw JSONs (`152,496` matches, patches `16.23` and `16.24`), clean bans only, `RolePick@10 = 51.65%`, `Role = 57.47%`. |
| 3 | `graphnet` | `DraftGraphNet` | Aggregate mask only | End-to-end antisymmetric (`52.91%`) | Pairwise interaction GNN (`Top-10 = 37.50%` on legacy `16.23` split). |
| 2 | `transformer` | `DraftTransformer` | Aggregate mask only | Side-embedded head (`52.45%`) | Legacy baseline (`Top-10 = 37.49%`). |
| 1 | `mlp` | `DraftMLPModel` | Aggregate mask only | Side-embedded head (`52.57%`) | Legacy baseline (`Top-10 = 36.74%`). |

## Project layout

```text
main.py                        # Classic CLI pipeline entrypoint
pyproject.toml                 # Dependencies, pytest config, and [project.scripts] CLI commands
documentation/                 # Guides (CLI, scraping, Hugging Face, retraining, Docker)
src/
  v3/                          # Zero-scratch v3 pipeline (dataset, features, model, train, wr_ensemble, inference)
  lol_draft_prediction/cli.py  # Short CLI commands (scrap, analyze, train, dev, clean, ...)
  pipeline/                    # Legacy scraping, analysis, and training orchestration
  data_scrapping/              # Riot API dataset extractor & atomic resume state
  analysis/                    # EDA, champion stats, synergy/counter matrices
  ML_models/                   # DraftGraphNet, DraftTransformer, DraftMLP, Bradley-Terry
  ML_training/                 # Legacy datasets, graph_data, train_graph_net, TrainerClass
  utils/                       # Riot rate limiter, Data Dragon helper, HF Parquet sync
app/
  backend/                     # FastAPI inference API, tests, and HF model/artifact uploader
  frontend/                    # React + TypeScript + Vite 5-page web interface
tests/                         # Unit tests (v3, graphnet, scraper, CLI, HF datasets)
data/                          # Local datasets, v3 caches, matrices, checkpoints
```

## Quickstart

### 1. Install dependencies

```bash
uv sync
source .venv/bin/activate
```

### 2. Configure `.env`

```bash
cp .env.example .env
```

Set `RIOT_API_KEY` for scraping. For remote deployment or syncing from another machine, set `HF_TOKEN`, `HF_DATASET_REPO`, and `HF_MODEL_REPO` (and `HF_MODEL_REPO` in `app/backend/.env`).

### 3. Run the web app

```bash
dev
```

FastAPI runs on `http://127.0.0.1:8000` and Vite runs on `http://localhost:5173`. Press `Ctrl+C` to stop both.

## DraftV3 pipeline (from raw JSONs)

```bash
# 1. Extract 152k+ clean role-slotted matches with stratified split
.venv/bin/python -m src.v3.dataset

# 2. Compute leak-free matchup, duo-synergy, and anti-OTP priors (train split only)
.venv/bin/python -m src.v3.features

# 3. Train the calibrated antisymmetric Winrate ensemble (exact LOO + OneHot-Role)
.venv/bin/python -m src.v3.winrate_ensemble

# 4. Train DraftV3Net on MPS/CUDA/CPU and export to app/backend/models/v3_model.pth
.venv/bin/python -m src.v3.train --epochs 12 --batch-size 1024 --export-backend
```

## CLI commands

| Command | Description |
|---|---|
| `lol-draft-prediction` | List available commands |
| `scrap` | Scrape Ranked SoloQ matches (resumable after `Ctrl+C`) |
| `analyze` | Build legacy synergy/counter matrices and `game_states` (local or `--from-hf`) |
| `train` | Train `graphnet`, `transformer`, `mlp`, `both`, or `all` |
| `pipeline` | Run scraping, analysis, and training end-to-end |
| `dev` / `backend` / `frontend` | Start FastAPI and React/Vite together or separately |
| `upload-dataset` / `download-dataset` | Sync consolidated `.parquet` datasets with Hugging Face Datasets |
| `upload-hf` | Upload trained `.pth` model weights and v3 artifacts to Hugging Face Hub |
| `uv run test` / `lint` / `clean` | Run pytest, check `black`/`flake8`, or clean local data/checkpoints |

## Documentation

- [Quickstart & Index](documentation/README.md)
- [CLI Commands & VS Code Tasks](documentation/CLI_AND_VSCODE.md)
- [Scraping & Automatic Resume](documentation/SCRAPING_AND_RESUME.md)
- [Parquet Datasets & Hugging Face Hub](documentation/HUGGINGFACE_DATASETS.md)
- [New Patch Retraining & Web App Guide](documentation/RETRAINING_GUIDE.md)
- [Docker & Server Deployment](documentation/DEPLOYMENT_DOCKER.md)
