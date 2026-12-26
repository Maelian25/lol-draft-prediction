# Documentation — LoL Draft Prediction

Welcome to the **League of Legends Draft Prediction** documentation.  
All common workflows are exposed as short CLI commands runnable from your terminal (with `.venv` activated or via `uv run <command>`) and from VS Code (`Cmd+Shift+P` → **Tasks: Run Task**).

## Table of Contents

1. [**CLI Commands & VS Code Tasks**](CLI_AND_VSCODE.md) — Full reference for all 14 commands (`scrap`, `analyze`, `train`, `dev`, `clean`, etc.) and VS Code integration.
2. [**Scraping & Automatic Resume**](SCRAPING_AND_RESUME.md) — Multi-region Riot API scraping, graceful `Ctrl+C` interruption, `.scrape_state.json` checkpoints, and `--fresh` runs.
3. [**Parquet Datasets & Hugging Face Hub**](HUGGINGFACE_DATASETS.md) — Consolidate JSON batches into Parquet, upload/download via Hugging Face Datasets (`upload-dataset`, `download-dataset`), train directly from HF (`--from-hf`), and publish model weights (`upload-hf`).
4. [**New Patch Retraining & Web App Guide**](RETRAINING_GUIDE.md) — End-to-end guide for cleaning old artifacts, retraining on a new League patch, monitoring with TensorBoard, running the FastAPI + React app, and running tests/linters.
5. [**Docker & Server Deployment**](DEPLOYMENT_DOCKER.md) — Production Dockerfiles (`backend` + `frontend` Nginx), `docker-compose.yml`, and cloud/VPS deployment.

---

## 5-Minute Quickstart

### 1. Sync the environment

```bash
uv sync
source .venv/bin/activate
```

Verify that the CLI commands are installed:

```bash
lol-draft-prediction
```

### 2. Configure `.env`

```bash
cp .env.example .env
```

Fill in the variables you need in `.env`:

```env
# Required for Riot API scraping (renew every 24h for Riot dev keys)
RIOT_API_KEY=RGAPI-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx

# Optional: pin a specific Data Dragon version (e.g. 16.24.1); leave empty for latest
DDRAGON_VERSION=

# Optional: Hugging Face Hub credentials for dataset & model sync
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxx
HF_DATASET_REPO=your-user/lol-draft-dataset
```

### 3. Most common commands

```bash
# Start Backend (FastAPI) + Frontend (React/Vite) together
dev

# Scrape the latest 2 patches (resumable after Ctrl+C)
scrap --patches 16.23 16.24 --since 2026-11-18

# Consolidate JSONs to Parquet and upload to Hugging Face Datasets
upload-dataset --patches 16.23 16.24

# Build clean role-slotted data and train models (local data or directly from Hugging Face)
train --model v3 --rebuild
train --model all
# or legacy matrices / analysis directly from Hugging Face:
analyze --from-hf --no-plots --rebuild
train --from-hf --model all --rebuild
```
