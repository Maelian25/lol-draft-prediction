# New Patch Retraining & Web App Guide

How to refresh match data, rebuild priors and matrices, retrain DraftV3 and legacy models on a new patch, and start the web app.

## 1. Environment setup

```bash
uv sync
source .venv/bin/activate
cp .env.example .env
```

Set `RIOT_API_KEY` in `.env` (Riot developer keys expire every 24h). Leave `DDRAGON_VERSION` empty to pull the latest Data Dragon patch automatically, or pin a specific version such as `16.24.1`.

## 2. Clean old caches (optional when switching patches)

```bash
clean --dry-run
clean
```

This removes old `data/datasets/*`, legacy `data/representation/game_states.*`, matrices, checkpoints, and `app/backend/models/*.pth`. Avoid mixing patches across major season changes or reworks.

## 3. Scrape matches

Combining 2 to 3 consecutive patches (for example `16.23` and `16.24`) gives 2-3x more matches without diluting the meta.

```bash
scrap --patches 16.23 16.24 --since 2026-11-18
```

Scraping is resumable after `Ctrl+C`. You can back up the consolidated Parquet snapshot to Hugging Face Datasets:

```bash
upload-dataset --patches 16.23 16.24
```

## 4. Train DraftV3 (recommended default model)

`src/training/dataset.py` and `src/training/features.py` read raw JSONs directly from `data/datasets/{EU,KR,US}/` and keep exact per-pick roles, region, tier, patch, and clean-ban flags. They power **all** registered models (`v3`, `oracle`, `graphnet`, `transformer`, `mlp`) and do not use legacy `game_states.parquet` or `TOURNAMENT_STEPS`.

```bash
# Build data/v3/matches_v3.pt (stratified split, remakes <10min removed)
.venv/bin/python -m src.training.dataset

# Compute train-only priors, lane counters, role-pair synergies, and DDragon features
.venv/bin/python -m src.training.features

# Fit calibrated antisymmetric winrate ensemble (exact Leave-One-Out + OneHot-Role)
.venv/bin/python -m src.ML_models.winrate_ensemble

# Train DraftV3Net via UnifiedTrainer (MPS, CUDA, or CPU) and export to app/backend/models/draftpilot_v3_model.pth
.venv/bin/python -m src.training --model v3 --epochs 12 --batch-size 1024 --export-backend
```

Important training notes:
- `src/training/common.py` uses `masked_label_smoothed_ce` so any label smoothing stays restricted to available champions instead of leaking loss onto `-1e4` masked logits.
- Keep winrate evaluation on `data/v3/wr_ensemble.pt` (exact Leave-One-Out target encoding prevents rare-pair overfitting that inflates in-sample logloss).

## 5. Retrain all registered models (`oracle`, `graphnet`, `transformer`, `mlp`)

All five models share `UnifiedTrainer` (`src/training/trainer.py`) and run side-by-side in the backend and UI.

```bash
# Optional: rebuild legacy synergy/counter matrices for telemetry and draft scores
analyze --patches 16.23 16.24 --no-plots --rebuild

# Train any model or all 5 through UnifiedTrainer
train --model v3
train --model oracle
train --model graphnet
train --model transformer
train --model mlp
train --model all
```

Exported checkpoints land in:
- `app/backend/models/draftpilot_v3_model.pth` (plus `data/v3/wr_ensemble.pt`)
- `app/backend/models/oracle_model.pth`
- `app/backend/models/synergy_graphnet_model.pth`
- `app/backend/models/sequence_transformer_model.pth`
- `app/backend/models/baseline_mlp_model.pth`

## 6. Publish models and datasets to Hugging Face Hub

```bash
# Upload all available models (v3, oracle, graphnet, transformer, mlp) and wr_ensemble.pt
upload-hf --repo-id <your-user>/lol-draft-models

# Upload consolidated dataset Parquet
upload-dataset --repo-id <your-user>/lol-draft-dataset --patches 16.23 16.24
```

Then set `HF_MODEL_REPO=<your-user>/lol-draft-models` in `app/backend/.env` so any fresh machine or deployment downloads weights and `wr_ensemble.pt` automatically on startup.

## 7. Run the web app and tests

```bash
dev
```

Run tests and linters:

```bash
.venv/bin/pytest tests/ app/backend/tests/ -v
npm --prefix app/frontend run build
lint
```
