# Datasets Parquet & Hugging Face Hub

Les matchs scrapés sont enregistrés par lots JSON dans `data/datasets/{EU,KR,US}/`.  
Pour archiver un snapshot propre par patch, gagner en taille/vitesse ou entraîner sur une autre machine (Colab, Kaggle, serveur GPU), le projet fournit un workflow complet **Parquet + Hugging Face Datasets** (implémenté dans `src/utils/hf_dataset.py`).

## Prérequis (une seule fois)

```bash
uv pip install huggingface_hub
```

Dans `.env` (ou en variable d'environnement) :

```env
HF_TOKEN=hf_ton_token_avec_droit_write
HF_DATASET_REPO=ton-user/lol-draft-dataset
```

---

## 1. Consolider & uploader le dataset (`upload-dataset`)

`upload-dataset` lit tous les JSON de `data/datasets/`, déduplique par `match_id`, écrit un fichier `.parquet` atomique dans `data/processed/`, puis l'envoie sur ton repo Hugging Face (`repo_type="dataset"`, **privé par défaut**). Il met également à jour `latest.parquet` dans le repo pour simplifier les téléchargements.

```bash
# Utilise HF_DATASET_REPO du .env, filtre sur les patchs 16.23 et 16.24 (repo privé)
upload-dataset --patches 16.23 16.24

# Ou en précisant explicitement le repo
upload-dataset --repo-id ton-user/lol-draft-dataset --patches 16.23 16.24

# Créer / publier en public
upload-dataset --repo-id ton-user/lol-draft-dataset --patches 16.23 16.24 --public

# Exporter uniquement en local dans data/processed/ sans uploader
upload-dataset --local-only --patches 16.23 16.24
```

### Options de `upload-dataset`

| Option | Description |
|---|---|
| `--repo-id USER/REPO` | Identifiant du repo HF Datasets (optionnel si `HF_DATASET_REPO` est dans `.env`). |
| `--patches P1 [P2 ...]` | Filtre les matchs sur ces patchs et nomme le fichier `matches_<patches>.parquet`. |
| `--file NOM.parquet` | Force un nom de fichier précis dans le repo HF. |
| `--public` | Rend le repo public (par défaut : privé). |
| `--local-only` | Génère uniquement le `.parquet` dans `data/processed/` sans appel réseau. |

---

## 2. Télécharger un dataset (`download-dataset`)

```bash
# Télécharge latest.parquet depuis HF_DATASET_REPO vers data/processed/
download-dataset

# Ou un fichier / repo précis
download-dataset --repo-id ton-user/lol-draft-dataset --file matches_16.23_16.24.parquet
```

---

## 3. Charger directement depuis Hugging Face pour `analyze`, `train` et `pipeline`

Pas besoin d'avoir les JSON locaux : `analyze`, `train`, `pipeline` et `main.py` acceptent tous `--from-hf`, `--hf-file` et `--dataset-file`.  
À la lecture du Parquet, les colonnes `picks` et `bans` sont automatiquement reconverties en listes Python compatibles avec `DatasetAnalysis` et `TrainerClass`.

```bash
# Analyse directement depuis Hugging Face (utilise HF_DATASET_REPO du .env)
analyze --from-hf --no-plots

# Entraînement des deux modèles directement depuis un repo HF précis
train --from-hf ton-user/lol-draft-dataset --model both --rebuild

# Choisir un snapshot de patch précis sur HF
train --from-hf ton-user/lol-draft-dataset --hf-file matches_16.23_16.24.parquet --model transformer --rebuild

# Charger depuis un fichier .parquet déjà sur ton disque
train --dataset-file data/processed/matches_16.23_16.24.parquet --model both --rebuild

# Aussi disponible via main.py
uv run main.py --from-hf ton-user/lol-draft-dataset --no-plots --rebuild --model both
```

---

## 4. Publier les poids des modèles (`upload-hf`)

Une fois l'entraînement terminé, les meilleurs checkpoints sont exportés dans `app/backend/models/transformer_model.pth` et `app/backend/models/mlp_model.pth`. Tu peux les publier sur un repo HF de type **model** :

```bash
upload-hf --repo-id ton-user/lol-draft-models
# Ajouter --private si tu veux un repo privé
```

Puis renseigne `HF_MODEL_REPO=ton-user/lol-draft-models` dans `app/backend/.env` pour que le backend puisse les télécharger automatiquement ailleurs.
