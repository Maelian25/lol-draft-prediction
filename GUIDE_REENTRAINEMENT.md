# Guide de remise à jour & ré-entraînement (Nouveau Patch)

Ce guide explique comment repartir proprement sur un nouveau patch League of Legends quand tu reprends le projet après plusieurs mois.

---

## 1. Préparer l'environnement & la clé Riot

1. Active l'environnement Python (`uv` ou `.venv`) :
   ```bash
   source .venv/bin/activate
   ```
2. Mets à jour ta clé API Riot dans `.env` à la racine du projet :
   ```env
   RIOT_API_KEY=RGAPI-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
   ```
3. Vérifie le dernier patch officiel sur Data Dragon (le code récupère automatiquement le dernier patch via `https://ddragon.leagueoflegends.com/api/versions.json`, mais tu peux aussi le forcer avec `DDRAGON_VERSION=16.24.1`).

---

## 2. Nettoyer les anciennes données (recommandé pour un nouveau patch)

Pour éviter de mélanger des matchs d'anciens patchs ou d'anciennes matrices (et si de nouveaux champions sont sortis) :

```bash
rm -rf data/datasets/*
rm -f data/representation/game_states.*
rm -f data/representation/champion_embeddings.parquet
rm -f data/representation/ddragon_champions_cache.json
rm -f data/matrices/counter_matrix.parquet
rm -f data/matrices/synergy_matrix.parquet
rm -rf data/MLP_checkpoints/*
rm -rf data/TRANSFORMER_checkpoints/*
```

---

## 3. Rescraper un patch précis, régénérer les matrices & ré-entraîner

### Option A — Tout en une commande (Scraping + Analyse/Matrices + Entraînement)

Exemple pour scraper uniquement le patch `16.24`, générer les embeddings & matrices (`synergy_matrix`, `counter_matrix`, `game_states`), puis entraîner **les deux modèles** (`mlp` et `transformer`) :

```bash
uv run main.py --patches 16.24 --game-count 100 --no-plots --rebuild --model both
```

Options utiles de `main.py` :

- `--patches 16.24` (ou `--patches 16.23 16.24`) : ne garde que les matchs Ranked SoloQ (`queue=420`) de ce(s) patch(s) et ignore les remakes (`< 5 min`).
- `--game-count 100` : nombre de parties récentes récupérées par joueur.
- `--no-scrape` : saute le scraping et recharge les JSON déjà présents dans `data/datasets/`.
- `--no-analysis` : saute les stats/graphes et construit directement `game_states`.
- `--no-train` : génère uniquement les données & matrices sans lancer l'entraînement.
- `--no-plots` : évite l'ouverture de fenêtres matplotlib pendant l'analyse.
- `--rebuild` : force la reconstruction des tenseurs `game_states.pt`.
- `--model {transformer,mlp,both}` : choisit le modèle à entraîner.

### Option B — Étape par étape

```bash
# 1. Scraper + générer les matrices & game_states (sans entraîner)
uv run main.py --patches 16.24 --no-plots --no-train

# 2. Entraîner le Transformer (utilise CUDA ou Apple Silicon MPS automatiquement)
uv run main.py --no-scrape --no-analysis --rebuild --model transformer

# 3. Entraîner le MLP
uv run main.py --no-scrape --no-analysis --model mlp
```

À la fin de chaque entraînement, le meilleur checkpoint est automatiquement copié dans :

- `app/backend/models/transformer_model.pth`
- `app/backend/models/mlp_model.pth`

---

## 4. Publier les poids gratuitement sur Hugging Face Hub (optionnel)

Pour héberger tes poids gratuitement (sans AWS S3) pour pouvoir les retélécharger depuis n'importe quel serveur :

```bash
uv pip install huggingface_hub
export HF_TOKEN=hf_ton_token
.venv/bin/python -m app.backend.upload_models_hf --repo-id <ton-user>/lol-draft-prediction
```

Puis configurer `HF_MODEL_REPO=<ton-user>/lol-draft-prediction` dans `app/backend/.env`.

---

## 5. Lancer l'application (Backend + Frontend)

Terminal 1 (Backend FastAPI) :

```bash
.venv/bin/uvicorn app.backend.app:fastapi_app --reload --port 8000
```

Terminal 2 (Frontend React/Vite) :

```bash
cd app/frontend && npm run dev
```

Puis ouvre `http://localhost:5173`.
