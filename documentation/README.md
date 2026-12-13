# Documentation — LoL Draft Prediction

Bienvenue dans la documentation du projet **League of Legends Draft Prediction**.  
Tout est organisé autour de commandes courtes utilisables directement depuis ton terminal (avec `.venv` activé ou via `uv run <commande>`) ou depuis la palette de tâches VS Code (`Cmd+Shift+P` → **Tasks: Run Task**).

## Sommaire

1. [**Commandes CLI & tâches VS Code**](CLI_ET_VSCODE.md) — Liste complète des 14 commandes (`scrap`, `analyze`, `train`, `dev`, `clean`, etc.) et intégration VS Code.
2. [**Scraping & reprise automatique**](SCRAPING_ET_REPRISE.md) — Scraper plusieurs patchs, interrompre proprement avec `Ctrl+C`, reprendre sans rien perdre, et forcer un run neuf (`--fresh`).
3. [**Datasets Parquet & Hugging Face**](HUGGINGFACE_DATASETS.md) — Consolider les JSON en `.parquet`, publier/télécharger sur Hugging Face Datasets (`upload-dataset`, `download-dataset`), et entraîner directement depuis Hugging Face (`--from-hf`).
4. [**Entraînement & application Web**](APPLICATION_ET_ENTRAINEMENT.md) — Lancer l'analyse, entraîner le Transformer et/ou le MLP, démarrer le backend FastAPI + frontend React, lancer les tests et nettoyer le projet.

---

## Démarrage rapide (5 minutes)

### 1. Installer / synchroniser l'environnement

```bash
uv sync
source .venv/bin/activate
```

Vérifie que les commandes sont prêtes :

```bash
lol-draft-prediction
```

### 2. Configurer `.env`

```bash
cp .env.example .env
```

Renseigne les variables utiles dans `.env` :

```env
# Obligatoire pour scraper (clé Riot Developer, renouvelable toutes les 24h)
RIOT_API_KEY=RGAPI-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx

# Optionnel : forcer une version Data Dragon précise (ex. 16.24.1)
DDRAGON_VERSION=

# Optionnel : pour uploader/télécharger datasets et modèles sur Hugging Face
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxx
HF_DATASET_REPO=ton-user/lol-draft-dataset
```

### 3. Commandes les plus fréquentes

```bash
# Lancer l'app (Backend FastAPI + Frontend React)
dev

# Scraper les 2 derniers patchs (reprenable après Ctrl+C)
scrap --patches 16.23 16.24 --since 2026-11-18

# Exporter le dataset en Parquet et l'envoyer sur Hugging Face
upload-dataset --patches 16.23 16.24

# Analyser et entraîner les deux modèles (local ou directement depuis HF)
analyze --patches 16.23 16.24 --no-plots
train --model both --rebuild
# ou depuis Hugging Face :
train --from-hf --model both --rebuild
```
