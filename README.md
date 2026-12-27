# League of Legends Draft Prediction

A machine learning pipeline and web app for predicting picks, bans, and win probabilities during League of Legends Ranked SoloQ drafts.

The project collects high-ELO match data (Challenger, Grandmaster, and Master across EU, KR, and US), builds role-aware matchup and synergy tables, trains five PyTorch/statistical models (**DraftPilot V3**, **Role Experts / Oracle**, **Synergy GraphNet**, **Sequence Transformer**, and **Baseline MLP**), and serves live recommendations through a FastAPI backend and React + Vite frontend (`DraftPilot`).

## Models

| ID | Key | Architecture | Export filename | Role-aware | Winrate | Notes |
|---|---|---|---|---|---|---|
| 4 | `v3` | `DraftV3Net` + LOO/OneHot-Role ensemble | `draftpilot_v3_model.pth` | Yes (per-pick role slots) | Exact antisymmetric LOO + OneHot-Role (`54.55%` Acc, `0.5592` AUC, `0.2471` Brier) | Default model. Trained from raw JSONs (`152,496` matches, patches `16.23` and `16.24`), clean bans only, `RolePick@10 = 51.65%`, `Role = 57.47%`. |
| 5 | `oracle` | `DraftOracleNet` (role experts) | `oracle_model.pth` | Yes (role-expert heads) | End-to-end head | Registered in `src/training/registry.py` and supported in `cli.py`. |
| 3 | `graphnet` | `DraftGraphNet` | `synergy_graphnet_model.pth` | Aggregate mask only | End-to-end antisymmetric (`52.91%`) | Pairwise interaction GNN (`Top-10 = 37.50%` on legacy `16.23` split). |
| 2 | `transformer` | `DraftTransformer` | `sequence_transformer_model.pth` | Aggregate mask only | Side-embedded head (`52.45%`) | Legacy baseline (`Top-10 = 37.49%`). |
| 1 | `mlp` | `DraftMLPModel` | `baseline_mlp_model.pth` | Aggregate mask only | Side-embedded head (`52.57%`) | Legacy baseline (`Top-10 = 36.74%`). |

## Project layout

```text
main.py                        # Classic CLI pipeline entrypoint
pyproject.toml                 # Dependencies, pytest config, and [project.scripts] CLI commands
documentation/                 # Guides (CLI, scraping, Hugging Face, retraining, Docker)
src/
  training/                      # UnifiedTrainer, model registry, shared dataset & leak-free priors
  ML_models/                     # BaseDraftModel, DraftV3Net (+ inference & WR ensemble), DraftOracleNet, DraftGraphNet, DraftTransformer, DraftMLP, Bradley-Terry
  lol_draft_prediction/cli.py    # CLI commands (scrap, analyze, train, dev, upload-hf, clean, ...)
  pipeline/                      # Scraping, analysis, and training orchestration
  data_scrapping/                # Riot API dataset extractor & atomic resume state
  analysis/                      # EDA, champion stats, synergy/counter matrices
  utils/                         # Riot rate limiter, Data Dragon helper, HF Parquet sync
app/
  backend/                       # FastAPI inference API, auth & saved drafts (SQLAlchemy + Alembic), telemetry
  frontend/                      # React + TypeScript + Vite web interface
tests/                           # Unit tests (unified trainer, v3, oracle, graphnet, scraper, CLI, HF)
data/                          # Local datasets, SQLite DB (data/app.db, git-ignored), v3 caches, matrices, checkpoints
```

> Branch note: `master` is the main full-stack branch (web app + ML pipeline). `legacy/ml-only` preserves the historical pre-frontend snapshot (`5d24b34`).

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

Set `RIOT_API_KEY` for scraping. `DATABASE_URL` defaults to local SQLite (`sqlite:///./data/app.db`, ignored by Git). For remote deployment or syncing from another machine, set `HF_TOKEN`, `HF_DATASET_REPO`, and `HF_MODEL_REPO` (and `HF_MODEL_REPO` in `app/backend/.env`).

### 3. Initialize the local database

```bash
alembic upgrade head
```

Creates/migrates `data/app.db` (Git-ignored) for account authentication, user preferences, and saved drafts.

### 4. Run the web app

```bash
dev
```

FastAPI runs on `http://127.0.0.1:8000` and Vite runs on `http://localhost:5173` (proxying `/api/*` same-origin to FastAPI). Press `Ctrl+C` to stop both.

### Production & Free-Tier Hosting Summary

For hosted deployments (e.g. Render/Railway/Fly.io + free-tier Neon/Supabase PostgreSQL):

- Point `DATABASE_URL` at external PostgreSQL (`postgres://` and `postgresql://` normalize automatically to `postgresql+psycopg://`) and run `alembic upgrade head` on deploy. (Default SQLite inside Docker Compose is container-ephemeral unless `/app/data` is volume-mounted or external Postgres is used.)
- Set `ENV=production`, `AUTH_COOKIE_SECURE=true`, `AUTH_COOKIE_SAMESITE=lax`, `TRUSTED_PROXY_HOPS=1`, `UVICORN_PROXY_ARGS="--proxy-headers --forwarded-allow-ips=*"`, and optional `INVITE_CODE` to gate registration.
- Keep `/api/*` proxied same-origin (Nginx in Docker Compose or a Vercel rewrite) so `HttpOnly` `SameSite=lax` session cookies remain first-party. See [Docker & Server Deployment](documentation/DEPLOYMENT_DOCKER.md) for full configuration.

## Unified trainer (`src/training/`)

All five models (`v3`, `oracle`, `graphnet`, `transformer`, `mlp`) and any new architecture share one trainer, one clean dataset (`data/v3/matches_v3.pt`), exact masked cross-entropy, clean-ban supervision, and deterministic apples-to-apples evaluation:

```bash
# List registered models and defaults
.venv/bin/python -m src.training --list-models

# Train any registered model (saves unwrapped state_dict compatible with FastAPI)
.venv/bin/python -m src.training --model v3 --epochs 12 --export-backend
.venv/bin/python -m src.training --model oracle --epochs 14 --train-wr --export-backend
.venv/bin/python -m src.training --model graphnet --epochs 12 --train-wr --export-backend
.venv/bin/python -m src.training --model transformer --epochs 14 --train-wr --export-backend
.venv/bin/python -m src.training --model mlp --epochs 14 --train-wr --export-backend

# Benchmark all available backend models on the same stratified val split
.venv/bin/python -m src.training --benchmark
```

To add a new model, subclass `BaseDraftModel` (or `LegacyTupleDraftModel`) in `src/ML_models/base.py`, register it with `@register_model("my_model")` in `src/training/registry.py`, and run `.venv/bin/python -m src.training --model my_model --export-backend`.

## Shared clean data pipeline (from raw JSONs)

```bash
# 1. Extract 152k+ clean role-slotted matches with stratified split
.venv/bin/python -m src.training.dataset

# 2. Compute leak-free matchup, duo-synergy, and anti-OTP priors (train split only)
.venv/bin/python -m src.training.features

# 3. Train the calibrated antisymmetric Winrate ensemble (exact LOO + OneHot-Role)
.venv/bin/python -m src.ML_models.winrate_ensemble

# 4. Train DraftV3Net via UnifiedTrainer and export to app/backend/models/draftpilot_v3_model.pth
.venv/bin/python -m src.training --model v3 --epochs 12 --export-backend
```

## CLI commands

| Command | Description |
|---|---|
| `lol-draft-prediction` | List available commands |
| `scrap` | Scrape Ranked SoloQ matches (resumable after `Ctrl+C`) |
| `analyze` | Build legacy synergy/counter matrices and `game_states` (local or `--from-hf`) |
| `train` | Train `v3` (default), `oracle`, `graphnet`, `transformer`, `mlp`, `both`, or `all` |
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
