# New Patch Retraining & Web App Guide

This guide walks through refreshing datasets, rebuilding matrices, retraining models on a new League of Legends patch, and running the web application.

> **Important (model & pipeline compatibility):**  
> `game_states.pt` stores `match_ids` (used by `GroupShuffleSplit` to prevent data leakage) and `target_winrate` normalized from Blue Side perspective, while `DraftTransformer` (`segment_embedding`, `ban_head`, `stats_proj`) and `DraftMLPModel` require matching feature shapes. Whenever you switch patches or update the architecture, **clean old checkpoints / `game_states.pt`** and pass **`--rebuild`**.

---

## 1. Prepare Environment & `.env`

```bash
uv sync
source .venv/bin/activate
cp .env.example .env
```

Set `RIOT_API_KEY` in `.env` (renew every 24h for Riot Developer keys). Leave `DDRAGON_VERSION` empty to auto-fetch the latest Data Dragon patch, or pin a specific version (e.g. `16.24.1`).

---

## 2. Clean Old Data & Checkpoints

Avoid mixing matches, matrices, or incompatible checkpoints from old patches:

```bash
# Preview what will be deleted
clean --dry-run

# Delete with interactive confirmation (or pass --yes)
clean
```

This cleans `data/datasets/*`, `data/representation/game_states.*`, `data/representation/champion_embeddings.parquet`, `data/representation/ddragon_champions_cache*.json`, `data/matrices/{counter,synergy}_matrix.parquet`, `data/MLP_checkpoints/*`, `data/TRANSFORMER_checkpoints/*`, and `app/backend/models/*.pth`.

---

## 3. Scrape, Analyze & Retrain

> **Multi-patch tip:** Combining **2 to 3 consecutive patches** (e.g. `16.23 16.24`) gives 2–3× more matches without diluting the current meta. Avoid mixing patches across major season changes or reworks.

### Option A — One-command full pipeline

```bash
# Multi-patch (recommended)
pipeline --patches 16.23 16.24 --since 2026-11-18 --no-plots --rebuild --model both

# Single patch
pipeline --patches 16.24 --since 2026-12-09 --no-plots --rebuild --model both
```

### Option B — Step-by-step (recommended for long scrapes)

```bash
# 1. Scrape matches (resumable if interrupted with Ctrl+C)
scrap --patches 16.23 16.24 --since 2026-11-18

# 2. (Optional) Export to Parquet & back up to Hugging Face Datasets
upload-dataset --patches 16.23 16.24

# 3. Build synergy/counter matrices & game_states
analyze --patches 16.23 16.24 --no-plots --rebuild

# 4. Train DraftGraphNet (recommended), Transformer, or MLP (CUDA, Apple Silicon MPS, or CPU)
train --model graphnet --rebuild
# or train all three architectures
train --patches 16.23 16.24 --model all --rebuild
```

*(You can also skip steps 1–2 on another machine and run `train --from-hf --model both --rebuild` directly from Hugging Face.)*

At the end of training, the best validation checkpoints (evaluated with leakage-free match-level split on `match_id`) are automatically exported to:
- `app/backend/models/oracle_model.pth` (DraftOracleNet v2 — factorized role experts + PMI + calibrated antisymmetric WR)
- `app/backend/models/graphnet_model.pth` (DraftGraphNet — self-contained with Empirical-Bayes synergy/counter/role/anti-OTP buffers)
- `app/backend/models/transformer_model.pth`
- `app/backend/models/mlp_model.pth`

### Monitor Training with TensorBoard

```bash
.venv/bin/tensorboard --logdir runs
```

---

## 4. Publish Weights to Hugging Face Hub (Optional)

```bash
uv pip install huggingface_hub
upload-hf --repo-id <your-user>/lol-draft-models
```

Then configure `HF_MODEL_REPO=<your-user>/lol-draft-models` in `app/backend/.env` (see `app/backend/.env.example`).

---

## 5. Run the Web Application (Backend + Frontend)

### All-in-one (recommended)

```bash
dev
```

- Starts FastAPI backend on `http://127.0.0.1:8000` (`--reload`).
- Starts React/Vite frontend on `http://localhost:5173`.
- Press `Ctrl+C` once to cleanly shut down both servers and their child processes.

### Separately

```bash
# Terminal 1 — FastAPI backend
backend --port 8000

# Terminal 2 — React/Vite frontend
frontend
```

Open `http://localhost:5173` in your browser.

---

## 6. Tests & Code Quality

```bash
# Run full test suite (backend + scraper + CLI + Hugging Face)
uv run test -v

# Check formatting (black) and linting (flake8)
lint

# Auto-format with black then check flake8
lint --fix
```
