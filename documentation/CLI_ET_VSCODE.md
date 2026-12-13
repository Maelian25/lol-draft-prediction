# Commandes CLI & tâches VS Code

Toutes les commandes sont déclarées dans `[project.scripts]` de `pyproject.toml` et implémentées dans `src/lol_draft_prediction/cli.py`.

## Comment les appeler

- **Avec le venv activé** (`source .venv/bin/activate`, automatique dans le terminal intégré VS Code) :
  ```bash
  scrap --patches 16.23 16.24 --since 2026-11-18
  ```
- **Sans activer le venv** :
  ```bash
  uv run scrap --patches 16.23 16.24 --since 2026-11-18
  ```
- **Afficher les options d'une commande** :
  ```bash
  scrap --help
  train --help
  upload-dataset --help
  ```

---

## Liste complète des commandes

| Commande | Rôle | Exemples utiles |
|---|---|---|
| `lol-draft-prediction` | Affiche le résumé des commandes disponibles | `lol-draft-prediction` |
| `scrap` | Scrape les matchs Ranked SoloQ (EU, KR, US) avec reprise automatique | `scrap --patches 16.23 16.24 --since 2026-11-18` |
| `analyze` | Calcule les stats, matrices synergie/counter et `game_states` | `analyze --no-plots`, `analyze --from-hf --no-plots` |
| `train` | Entraîne le `DraftTransformer` et/ou `DraftMLPModel` | `train --model both --rebuild`, `train --from-hf --rebuild` |
| `pipeline` | Exécute la chaîne complète (`scrap` → `analyze` → `train`) | `pipeline --patches 16.23 16.24 --no-plots --model both --rebuild` |
| `dev` | Lance le backend FastAPI **et** le frontend Vite ensemble (`Ctrl+C` coupe les deux proprement) | `dev`, `dev --port 8000` |
| `backend` | Lance uniquement FastAPI (Uvicorn) | `backend`, `backend --port 8080 --no-reload` |
| `frontend` | Lance uniquement le serveur de dev React/Vite (`app/frontend`) | `frontend` |
| `test` | Lance `pytest` (utilise `uv run test` si ton shell résout le builtin `test`) | `uv run test -v` |
| `lint` | Vérifie le formatage (`black --check`) et le style (`flake8`) | `lint`, `lint --fix` |
| `clean` | Supprime datasets, matrices, caches et checkpoints (avec confirmation) | `clean --dry-run`, `clean --yes` |
| `upload-hf` | Publie `mlp_model.pth` et `transformer_model.pth` sur Hugging Face Hub | `upload-hf --repo-id user/lol-draft-models` |
| `upload-dataset` | Consolide les JSON en Parquet et les publie sur Hugging Face Datasets | `upload-dataset --patches 16.23 16.24` |
| `download-dataset` | Télécharge un dataset `.parquet` depuis Hugging Face Datasets | `download-dataset --file latest.parquet` |

> **Note sur `test` dans zsh/bash** : `test` est un mot-clé interne du shell. Si tu tapes juste `test` sans chemin, le shell exécute son builtin au lieu de `.venv/bin/test`. Utilise `uv run test` ou `.venv/bin/test` (ou la tâche VS Code `test`).

---

## Utilisation depuis VS Code

Les tâches sont configurées dans `.vscode/tasks.json` et appellent directement `${workspaceFolder}/.venv/bin/<commande>`, donc elles fonctionnent même si ton shell n'a pas activé `.venv`.

1. Ouvre la palette de commandes : **`Cmd+Shift+P`** (macOS) ou **`Ctrl+Shift+P`** (Windows/Linux).
2. Tape **`Tasks: Run Task`**.
3. Choisis la tâche voulue :
   - `scrap` / `scrap (fresh)`
   - `analyze` / `analyze (from HF)`
   - `train (transformer)` / `train (both + rebuild)` / `train (from HF)`
   - `pipeline`
   - `dev (backend + frontend)` / `backend` / `frontend`
   - `test` / `lint` / `clean`
   - `upload-hf` / `upload-dataset` / `download-dataset`

Si tu ajoutes ou modifies une commande dans `pyproject.toml`, relance simplement `uv sync --offline` pour mettre à jour `.venv/bin/`.
