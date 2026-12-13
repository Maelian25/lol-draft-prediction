# Entraînement des modèles & application Web

## 1. Workflow complet sur un nouveau patch

```bash
# 1. Nettoyer les anciens datasets / matrices / checkpoints (demande confirmation)
clean --dry-run    # prévisualiser d'abord
clean              # confirmer la suppression

# 2. Scraper les 2 derniers patchs
scrap --patches 16.23 16.24 --since 2026-11-18

# 3. (Optionnel) Archiver le dataset consolidé sur Hugging Face
upload-dataset --patches 16.23 16.24

# 4. Générer les matrices (synergie, counter) et game_states
analyze --patches 16.23 16.24 --no-plots --rebuild

# 5. Entraîner le MLP et le Transformer
train --patches 16.23 16.24 --model both --rebuild

# 6. (Optionnel) Publier les poids entraînés sur Hugging Face
upload-hf --repo-id ton-user/lol-draft-models
```

Ou tout en une seule commande :

```bash
pipeline --patches 16.23 16.24 --since 2026-11-18 --no-plots --rebuild --model both
```

À la fin de l'entraînement, les meilleurs poids (split par `match_id` via `GroupShuffleSplit`, sans data leakage) sont automatiquement copiés dans :
- `app/backend/models/transformer_model.pth`
- `app/backend/models/mlp_model.pth`

### Suivre l'entraînement avec TensorBoard

Les runs sont enregistrés dans `runs/` :

```bash
.venv/bin/tensorboard --logdir runs
```

---

## 2. Lancer l'application Web (Backend + Frontend)

### Tout-en-un (recommandé)

```bash
dev
```

- Démarre le backend **FastAPI** sur `http://127.0.0.1:8000` (avec `--reload`).
- Démarre le frontend **React / Vite** sur `http://localhost:5173`.
- Un seul `Ctrl+C` arrête proprement les deux serveurs (y compris leurs sous-processus).

### Séparément

```bash
# Terminal 1 — Backend FastAPI
backend --port 8000

# Terminal 2 — Frontend React/Vite
frontend
```

---

## 3. Tests, qualité de code & nettoyage

```bash
# Lancer toute la suite de tests (backend + scraper + CLI + Hugging Face)
uv run test -v

# Vérifier le formatage (black) et le linting (flake8)
lint

# Formater automatiquement avec black puis vérifier flake8
lint --fix

# Nettoyer datasets, matrices, caches Data Dragon et checkpoints
clean --dry-run    # voir ce qui serait supprimé
clean              # suppression avec confirmation interactive
clean --yes        # suppression sans confirmation
```
