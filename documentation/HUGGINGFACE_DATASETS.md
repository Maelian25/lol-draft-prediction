# Parquet Datasets & Hugging Face Hub

Raw scraped matches sit as JSON batch files under `data/datasets/{EU,KR,US}/`. To archive clean snapshots and deploy or retrain from another machine without re-scraping, the project syncs datasets and model artifacts through Hugging Face Hub.

## Setup

`huggingface_hub` is required for uploading:

```bash
uv pip install huggingface_hub
```

Configure `.env` at the repo root (and `app/backend/.env` for the API server):

```env
HF_TOKEN=hf_your_write_token
HF_DATASET_REPO=your-user/lol-draft-dataset
HF_MODEL_REPO=your-user/lol-draft-models
```

## 1. Upload and download datasets

`upload-dataset` deduplicates all JSON files under `data/datasets/`, writes a `.parquet` snapshot to `data/processed/`, and uploads it to Hugging Face (`repo_type="dataset"`, private by default). It also updates `latest.parquet`.

```bash
# Export and upload patches 16.23 & 16.24
upload-dataset --patches 16.23 16.24

# Public repo
upload-dataset --repo-id your-user/lol-draft-dataset --patches 16.23 16.24 --public

# Local Parquet export only
upload-dataset --local-only --patches 16.23 16.24

# Download latest.parquet into data/processed/
download-dataset
download-dataset --repo-id your-user/lol-draft-dataset --file matches_16.23_16.24.parquet
```

You can also load directly from Hugging Face during legacy analysis and training:

```bash
analyze --from-hf --no-plots
train --from-hf your-user/lol-draft-dataset --model all --rebuild
```

## 2. Upload all models and artifacts (`upload-hf`)

`app/backend/upload_models_hf.py` uploads every available checkpoint registered in `src/training/registry.py` (`draftpilot_v3_model.pth`, `oracle_model.pth`, `synergy_graphnet_model.pth`, `sequence_transformer_model.pth`, `baseline_mlp_model.pth`) plus `data/v3/wr_ensemble.pt` to your Hugging Face model repo:

```bash
upload-hf --repo-id your-user/lol-draft-models
# Add --private for a private repo
```

## 3. Automatic download on another machine

When `HF_MODEL_REPO` is set in `app/backend/.env` (or as an environment variable), the FastAPI backend automatically downloads missing checkpoints (`draftpilot_v3_model.pth`, `oracle_model.pth`, `synergy_graphnet_model.pth`, `sequence_transformer_model.pth`, `baseline_mlp_model.pth`) and `wr_ensemble.pt` on startup into `app/backend/models/` and `data/v3/`.

For private repos, set `HF_TOKEN` alongside `HF_MODEL_REPO`. You can also point `MODEL_BASE_URL` at any direct HTTP mirror instead of Hugging Face.
