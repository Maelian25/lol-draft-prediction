# Docker & Server Deployment Guide

The project ships with a production-ready Docker setup supporting both **full-stack VPS deployment** (FastAPI + React/Nginx via `docker compose`) and **standalone backend deployment** (Render, Railway, Fly.io, Cloud Run).

## Files Overview

- `Dockerfile` — Lightweight Python `3.14-slim` + `uv` backend image with CPU-only PyTorch, non-root `appuser`, `$PORT` support, and `/health` healthcheck.
- `app/frontend/Dockerfile` + `app/frontend/nginx.conf` — Multi-stage Node `22-alpine` → Nginx `1.27-alpine` build serving the React SPA and proxying `/api/*` to `http://backend:8000/`.
- `docker-compose.yml` — Orchestrates `backend` + `frontend` with persistent model volume mounts and health-checked startup order.
- `.dockerignore` — Excludes `.venv/`, raw datasets, checkpoints, logs, tests, and `.env` secrets from build contexts.

---

## 1. Full-Stack Deployment (`docker compose`)

### Prepare environment variables

On your server, configure `.env` (or export variables) with your Hugging Face model repo (or place the exported `.pth` checkpoints — e.g. `draftpilot_v3_model.pth`, `oracle_model.pth`, `synergy_graphnet_model.pth`, `sequence_transformer_model.pth`, `baseline_mlp_model.pth` — in `app/backend/models/`):

```env
# Automatically download weights at container startup (recommended)
HF_MODEL_REPO=your-user/lol-draft-models
HF_MODEL_REVISION=main
# Only required if the HF model repo is private
HF_TOKEN=

# Optional port overrides (defaults: frontend=80, backend=8000)
FRONTEND_PORT=80
BACKEND_PORT=8000
```

### Build and start

```bash
docker compose up -d --build
```

- Frontend (via Nginx): `http://<server-ip>` (proxies `/api/*` to the backend automatically — no CORS issues).
- Backend health check: `http://<server-ip>:8000/health`.

### Useful commands

```bash
# View logs
docker compose logs -f

# Rebuild and restart after git pull
git pull && docker compose up -d --build

# Stop containers
docker compose down
```

---

## 2. Standalone Backend Deployment (Render / Railway / Fly.io)

Point the platform at the root `Dockerfile`:

- **Port**: automatically reads `$PORT` (defaults to `8000`).
- **Healthcheck endpoint**: `GET /health`.
- **Required environment variables**:
  - `HF_MODEL_REPO=<your-user>/lol-draft-models` (or `MODEL_BASE_URL=...`)
  - `CORS_ORIGINS=https://your-frontend-domain.com` (comma-separated if hosting the frontend separately on Vercel/Netlify/Cloudflare Pages)
  - `HF_TOKEN=...` *(only if your HF model repo is private)*

When hosting the frontend separately (e.g. Vercel), set `VITE_API_URL=https://your-backend-domain.com` at frontend build time.
