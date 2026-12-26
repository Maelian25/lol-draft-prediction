# Docker & Server Deployment Guide

The project ships with a production-ready Docker setup supporting both **full-stack VPS deployment** (FastAPI + React/Nginx via `docker compose`) and **standalone backend deployment** (Render, Railway, Fly.io, Cloud Run).

## Files Overview

- `Dockerfile` — Lightweight Python `3.14-slim` + `uv` backend image with CPU-only PyTorch, SQLAlchemy/Alembic + `psycopg` v3 + Argon2id auth dependencies, non-root `appuser`, `$PORT` + `$UVICORN_PROXY_ARGS` support, and `/health` healthcheck.
- `app/frontend/Dockerfile` + `app/frontend/nginx.conf` — Multi-stage Node `22-alpine` → Nginx `1.27-alpine` build serving the React SPA and proxying `/api/*` same-origin to `http://backend:8000/`.
- `docker-compose.yml` — Orchestrates `backend` + `frontend` with model volume mounts, auth/proxy environment forwarding, and health-checked startup order.
- `.dockerignore` — Excludes `.venv/`, raw datasets, local SQLite databases (`*.db`, `*.sqlite*`, WAL/SHM files), checkpoints, logs, tests, and `.env` secrets from build contexts.

---

## 1. Full-Stack Deployment (`docker compose`)

### Database persistence caveat (SQLite vs. PostgreSQL)

- By default, `docker-compose.yml` sets `DATABASE_URL=sqlite:///./data/app.db` (`ENV=development`). Because `/app/data` is **not** bind-mounted as a read-write host volume by default (only `./data/matrices` is mounted `:ro`), **default SQLite inside Docker Compose is container-ephemeral** — rebuilding or recreating the backend container resets users, sessions, and saved drafts.
- To persist data:
  - **Recommended for production / online hosting**: use an external PostgreSQL database (`DATABASE_URL=postgresql://...`) and run `alembic upgrade head`.
  - **Single-VPS SQLite persistence**: mount a writable volume on `/app/data` (or `/app/data/db` with `DATABASE_URL=sqlite:///./data/db/app.db`) and initialize migrations inside the container (`docker compose exec backend alembic upgrade head`). Note that `ENV=production` refuses SQLite unless `ALLOW_INSECURE_LOCAL_DEFAULTS=1` is explicitly set.

### Prepare environment variables

On your server, configure `.env` (or export variables) with your Hugging Face model repo (or place exported `.pth` checkpoints in `app/backend/models/`) and database/auth settings:

```env
# Automatically download weights at container startup (recommended)
HF_MODEL_REPO=your-user/lol-draft-models
HF_MODEL_REVISION=main
# Only required if the HF model repo is private
HF_TOKEN=

# Optional port overrides (defaults: frontend=80, backend=8000)
FRONTEND_PORT=80
BACKEND_PORT=8000

# Production database, cookie auth & reverse-proxy settings (behind HTTPS proxy)
ENV=production
DATABASE_URL=postgresql://user:password@ep-example.region.aws.neon.tech/neondb?sslmode=require
AUTH_COOKIE_SECURE=true
AUTH_COOKIE_SAMESITE=lax
TRUSTED_PROXY_HOPS=1
UVICORN_PROXY_ARGS=--proxy-headers --forwarded-allow-ips=*
# Optional: require an invite code to register accounts
INVITE_CODE=
```

*(For local plain-HTTP `docker compose` smoke testing without TLS or external Postgres, leave `ENV=development` and `AUTH_COOKIE_SECURE=false`.)*

### Build, migrate, and start

```bash
docker compose up -d --build
docker compose exec backend alembic upgrade head
```

- Frontend (via Nginx): `http://<server-ip>` (proxies `/api/*` same-origin to `http://backend:8000/`, forwarding `X-Forwarded-For` and `X-Forwarded-Proto`).
- Backend health check: `http://<server-ip>:8000/health`.

### Useful commands

```bash
# View logs
docker compose logs -f

# Rebuild, restart, and apply any new DB migrations after git pull
git pull && docker compose up -d --build && docker compose exec backend alembic upgrade head

# Stop containers
docker compose down
```

---

## 2. Free Online Hosting (Render / Railway / Fly.io + Free-Tier Postgres + Vercel)

### Backend + External PostgreSQL

1. Create a free-tier PostgreSQL database (e.g. **Neon** or **Supabase**). `postgres://` and `postgresql://` URLs are automatically normalized to `postgresql+psycopg://`.
2. Deploy the root `Dockerfile` on Render, Railway, or Fly.io:
   - **Port**: reads `$PORT` automatically (defaults to `8000`).
   - **Healthcheck endpoint**: `GET /health`.
   - **Release / pre-deploy migration command**: `alembic upgrade head`.
   - **Environment variables**:
     - `HF_MODEL_REPO=<your-user>/lol-draft-models` (plus `HF_TOKEN` if private)
     - `DATABASE_URL=postgresql://...`
     - `ENV=production`
     - `AUTH_COOKIE_SECURE=true`
     - `AUTH_COOKIE_SAMESITE=lax`
     - `TRUSTED_PROXY_HOPS=1` *(number of trusted reverse proxies appending to `X-Forwarded-For`, used for accurate client IP rate-limiting)*
     - `UVICORN_PROXY_ARGS="--proxy-headers --forwarded-allow-ips=*"` *(restrict `--forwarded-allow-ips` to proxy IPs if static)*
     - `INVITE_CODE=<optional-secret>` *(gates `/auth/register` when non-empty)*

> **Startup safety guardrails**: When `ENV=production` (and `ALLOW_INSECURE_LOCAL_DEFAULTS` is not enabled), FastAPI fails fast at startup if `AUTH_COOKIE_SECURE` is `false` or if `DATABASE_URL` points to SQLite.

### Frontend & Same-Origin `/api/*` Rewrite (First-Party Cookies)

Keep `VITE_API_URL=/api` (the default) and proxy `/api/*` from your frontend host to your backend so `HttpOnly` `SameSite=lax` session cookies stay **first-party** on the frontend domain (avoiding third-party cookie blocking and cross-site `SameSite=none` issues):

- **Nginx / Docker Compose**: already configured in `app/frontend/nginx.conf` (`location /api/ { proxy_pass http://backend:8000/; }`).
- **Vercel (`vercel.json` in `app/frontend/`)**:
  ```json
  {
    "rewrites": [
      {
        "source": "/api/:path*",
        "destination": "https://your-backend.onrender.com/:path*"
      },
      {
        "source": "/(.*)",
        "destination": "/index.html"
      }
    ]
  }
  ```

> **CSRF `Origin` check (`CORS_ORIGINS`) behind proxies**:
> - **Same-host Nginx Docker Compose** (`proxy_set_header Host $http_host;` in `app/frontend/nginx.conf`) keeps `Origin` and `Host` identical and does **not** need `CORS_ORIGINS`.
> - **Cross-host rewrites like Vercel** (`vercel.json` `/api/:path*` → Render/Railway backend) rewrite `Host` to the backend domain while the browser keeps `Origin: https://your-frontend-domain.com`, so you **must** set `CORS_ORIGINS=https://your-frontend-domain.com` on the backend (as well as for direct cross-origin API calls) or mutating `/auth/*` and `/me/*` requests fail with `403 CSRF origin rejected`.
