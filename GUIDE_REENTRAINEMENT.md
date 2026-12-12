# Guide de remise à jour & ré-entraînement (Nouveau Patch)

Ce guide explique comment repartir proprement sur un nouveau patch League of Legends quand tu reprends le projet après plusieurs mois.

> **Important (après mise à jour du modèle / pipeline)** :
> La structure de `game_states.pt` (`match_ids` pour le split sans data leakage, `target_winrate` toujours exprimé côté Blue Side) ainsi que l'architecture de `DraftTransformer` (`segment_embedding`, `ban_head`, `stats_proj`) et `DraftMLPModel` ont changé.
> Il est donc **indispensable de supprimer les anciens checkpoints / `game_states.pt`** et de lancer avec `--rebuild` pour repartir sur des poids propres.

---

## 1. Préparer l'environnement & le `.env`

1. Active l'environnement Python (`uv` ou `.venv`) :
   ```bash
   source .venv/bin/activate
   ```
2. Copie `.env.example` vers `.env` (aucun dossier `secrets/` n'est nécessaire) et renseigne ta clé Riot Developer :
   ```bash
   cp .env.example .env
   ```
   Contenu de `.env` :
   ```env
   RIOT_API_KEY=RGAPI-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
   DDRAGON_VERSION=
   ```

   - `RIOT_API_KEY` : à renouveler toutes les 24h pour une clé de développement.
   - `DDRAGON_VERSION` _(optionnel)_ : laisse vide pour récupérer automatiquement le dernier patch Data Dragon (ex. `16.24.1`), ou force une version précise.

---

## 2. Nettoyer les anciennes données & anciens poids

Pour éviter de mélanger des matchs d'anciens patchs, d'anciennes matrices ou d'anciens poids incompatibles :

```bash
rm -rf data/datasets/*
rm -f data/representation/game_states.*
rm -f data/representation/champion_embeddings.parquet
rm -f data/representation/ddragon_champions_cache.json
rm -f data/matrices/counter_matrix.parquet
rm -f data/matrices/synergy_matrix.parquet
rm -rf data/MLP_checkpoints/*
rm -rf data/TRANSFORMER_checkpoints/*
rm -f app/backend/models/*.pth
```

---

## 3. Rescraper un patch précis, régénérer les matrices & ré-entraîner

Le scraper utilise :

- Un **rate limiter par région/hôte** (`EUROPE`, `AMERICA`, `KOREA` tournent en parallèle à pleine vitesse, 18 req/1s et 95 req/120s par hôte) avec **4 workers concurrents par région** (`--match-workers`).
- Une **déduplication sur disque & inter-ELO** : si le scraping est interrompu, le relancer ignore automatiquement les `match_id` déjà sauvegardés dans `data/datasets/`.
- Un **filtrage Ranked SoloQ (`queue=420`)**, par patch (`--patches`), par date (`--since YYYY-MM-DD`) et sans remakes (`< 5 min`).

### Option A — Tout en une commande (Scraping + Analyse/Matrices + Entraînement)

Exemple pour scraper et entraîner sur **un seul patch** (`16.24`) ou sur **plusieurs patchs récents** (`16.23 16.24`, recommandé pour avoir 2–3× plus de matchs sans diluer la méta) :

```bash
# Multi-patch (recommandé : 2 à 3 patchs consécutifs, avec filtre date optionnel)
uv run main.py --patches 16.23 16.24 --since 2026-11-20 --game-count 100 --no-plots --rebuild --model both

# Ou un seul patch
uv run main.py --patches 16.24 --game-count 100 --no-plots --rebuild --model both
```

Options utiles de `main.py` :

- `--patches 16.23 16.24` : ne garde que les matchs Ranked SoloQ de ce(s) patch(s). Sans `--patches`, le scraper récupère les matchs récents et l'analyse ne retient automatiquement que le patch le plus fréquent du dataset.
- `--since 2026-11-20` : ignore les matchs plus anciens que cette date directement au niveau de l'API Riot (`startTime`).
- `--match-workers 4` : threads concurrents par région pour télécharger les matchs plus vite.
- `--game-count 100` : nombre de parties récentes récupérées par joueur (100 parties couvrent généralement les 2 à 4 derniers patchs).
- `--no-scrape` : saute le scraping et recharge les JSON déjà présents dans `data/datasets/`.
- `--no-analysis` : saute les stats/graphes et construit uniquement `game_states`.
- `--no-train` : génère uniquement les données & matrices sans lancer l'entraînement.
- `--no-plots` : évite l'ouverture de fenêtres matplotlib pendant l'analyse.
- `--rebuild` : **obligatoire** la première fois pour reconstruire `game_states.pt` (avec `match_ids`, `target_winrate` Blue Side et les nouveaux champions).
- `--model {transformer,mlp,both}` : choisit le modèle à entraîner.

> **Note multi-patch** : évite de mélanger des patchs trop anciens (gros reworks / changements de saison). Rester sur **2 à 3 patchs consécutifs** donne le meilleur équilibre volume / méta, et les champions récents restent compatibles via Data Dragon.

### Option B — Étape par étape

```bash
# 1. Scraper + générer les matrices & game_states (sans entraîner)
uv run main.py --patches 16.23 16.24 --no-plots --no-train

# 2. Reconstruire game_states.pt et entraîner le Transformer (CUDA, Apple Silicon MPS ou CPU auto-détecté)
uv run main.py --patches 16.23 16.24 --no-scrape --no-analysis --rebuild --model transformer

# 3. Entraîner le MLP (game_states.pt déjà reconstruit à l'étape 2)
uv run main.py --patches 16.23 16.24 --no-scrape --no-analysis --model mlp
```

À la fin de chaque entraînement, le meilleur checkpoint (évalué sans data leakage via `GroupShuffleSplit` sur `match_id`) est automatiquement copié dans :

- `app/backend/models/transformer_model.pth`
- `app/backend/models/mlp_model.pth`

---

## 4. Publier les poids gratuitement sur Hugging Face Hub (optionnel)

Pour héberger les poids gratuitement (sans AWS S3) et pouvoir les retélécharger depuis n'importe quel environnement :

```bash
uv pip install huggingface_hub
export HF_TOKEN=hf_ton_token
.venv/bin/python -m app.backend.upload_models_hf --repo-id <ton-user>/lol-draft-prediction
```

Puis configure `HF_MODEL_REPO=<ton-user>/lol-draft-prediction` dans `app/backend/.env` (voir `app/backend/.env.example`).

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
