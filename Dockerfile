# syntax=docker/dockerfile:1

FROM python:3.14-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    PYTHONPATH=/app

WORKDIR /app

# Install uv for fast, reproducible package installation
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

# Install CPU-only PyTorch and lean runtime dependencies for FastAPI inference
RUN uv pip install --system --no-cache \
      --index-url https://download.pytorch.org/whl/cpu \
      "torch" && \
    uv pip install --system --no-cache \
      "fastapi>=0.122.0" \
      "uvicorn[standard]>=0.38.0" \
      "pydantic[email]>=2.12.0" \
      "numpy>=2.3.0" \
      "pandas>=2.3.0" \
      "pyarrow>=22.0.0" \
      "requests>=2.32.0" \
      "python-dotenv>=1.1.0" \
      "huggingface_hub>=0.28.0" \
      "sqlalchemy>=2.0.36" \
      "alembic>=1.14.0" \
      "argon2-cffi>=23.1.0" \
      "psycopg[binary]>=3.2.0" \
      "scikit-learn"

# Copy application code
COPY pyproject.toml ./
COPY alembic.ini ./
COPY src ./src
COPY app/backend ./app/backend

# Create non-root user and writable runtime directories
RUN useradd --create-home --shell /bin/bash appuser && \
    mkdir -p /app/logs /app/app/backend/models /app/data/representation /app/data/matrices && \
    chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/health', timeout=4)" || exit 1

CMD ["sh", "-c", "uvicorn app.backend.app:fastapi_app --host 0.0.0.0 --port ${PORT:-8000} ${UVICORN_PROXY_ARGS:-}"]
