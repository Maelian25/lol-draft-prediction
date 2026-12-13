# Parquet Datasets & Hugging Face Hub

Raw scraped matches are stored as JSON batch files under `data/datasets/{EU,KR,US}/`.  
To archive clean per-patch snapshots, reduce disk/load overhead, or train on another machine (Colab, Kaggle, cloud GPU) without re-scraping, the project provides a **Parquet + Hugging Face Datasets** workflow (`src/utils/hf_dataset.py`).

## Prerequisites (One-Time Setup)

```bash
uv pip install huggingface_hub
```

Set your credentials in `.env` (or export them in your shell):

```env
HF_TOKEN=hf_your_write_token
HF_DATASET_REPO=your-user/lol-draft-dataset
```

---

## 1. Consolidate & Upload a Dataset (`upload-dataset`)

`upload-dataset` reads all JSON files under `data/datasets/`, deduplicates by `match_id`, writes an atomic `.parquet` file to `data/processed/`, and uploads it to Hugging Face (`repo_type="dataset"`, **private by default**). It also updates `latest.parquet` in the repo for convenient downloading.

```bash
# Uses HF_DATASET_REPO from .env, filters to patches 16.23 & 16.24 (private repo)
upload-dataset --patches 16.23 16.24

# Explicit repo id
upload-dataset --repo-id your-user/lol-draft-dataset --patches 16.23 16.24

# Create / publish as a public dataset repo
upload-dataset --repo-id your-user/lol-draft-dataset --patches 16.23 16.24 --public

# Export locally to data/processed/ without uploading
upload-dataset --local-only --patches 16.23 16.24
```

### `upload-dataset` Options

| Option | Description |
|---|---|
| `--repo-id USER/REPO` | HF Datasets repo id (optional when `HF_DATASET_REPO` is set in `.env`). |
| `--patches P1 [P2 ...]` | Filter matches by patch and name output `matches_<patches>.parquet`. |
| `--file NAME.parquet` | Override the target filename in the HF repo. |
| `--dataset-file PATH` | Upload an existing `.parquet` file directly without re-exporting. |
| `--rebuild` | Force re-exporting from JSONs even if the `.parquet` already exists in `data/processed/`. |
| `--public` | Make the HF dataset repo public (default: private). |
| `--local-only` | Write the consolidated `.parquet` locally without uploading. |

*(By default, if the matching `.parquet` already exists in `data/processed/`, `upload-dataset` uploads it directly without rebuilding it.)*

---

## 2. Download a Dataset (`download-dataset`)

```bash
# Download latest.parquet from HF_DATASET_REPO into data/processed/
download-dataset

# Download a specific snapshot
download-dataset --repo-id your-user/lol-draft-dataset --file matches_16.23_16.24.parquet
```

---

## 3. Load Directly from Hugging Face in `analyze`, `train`, `pipeline`, and `main.py`

You do not need local JSON files to analyze or train: `analyze`, `train`, `pipeline`, and `main.py` all support `--from-hf`, `--hf-file`, and `--dataset-file`.  
When loading Parquet files, `picks` and `bans` are automatically converted back to plain Python `list[dict]` objects expected by `DatasetAnalysis` and `TrainerClass`.

```bash
# Analyze directly from Hugging Face (uses HF_DATASET_REPO from .env)
analyze --from-hf --no-plots

# Train both models directly from an explicit HF dataset repo
train --from-hf your-user/lol-draft-dataset --model both --rebuild

# Pin a specific Parquet snapshot from HF
train --from-hf your-user/lol-draft-dataset --hf-file matches_16.23_16.24.parquet --model transformer --rebuild

# Train from a local consolidated Parquet file
train --dataset-file data/processed/matches_16.23_16.24.parquet --model both --rebuild

# Also supported via main.py
uv run main.py --from-hf your-user/lol-draft-dataset --no-plots --rebuild --model both
```

---

## 4. Upload Trained Model Weights (`upload-hf`)

At the end of training, the best checkpoints are exported to `app/backend/models/transformer_model.pth` and `app/backend/models/mlp_model.pth`. Publish them to a Hugging Face **model** repo:

```bash
upload-hf --repo-id your-user/lol-draft-models
# Add --private for a private repo
```

Then set `HF_MODEL_REPO=your-user/lol-draft-models` in `app/backend/.env` so the backend can fetch weights automatically in any environment.
