# syntax=docker/dockerfile:1
#
# CPU-only image. Two deliberate choices:
#   1. torch comes from PyTorch's CPU index first, because the default PyPI wheel bundles
#      ~2.5 GB of CUDA libraries this project can never use on a laptop or in CI.
#   2. dependencies are installed from requirements.linux.txt (resolved by uv for
#      x86_64-linux), not from the Windows freeze, which contains Windows-only wheels.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/hf \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

# libgomp1: torch's OpenMP runtime. curl: container healthcheck.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

RUN pip install "torch==2.15.0" --index-url https://download.pytorch.org/whl/cpu

COPY requirements.linux.txt requirements.txt ./
RUN pip install -r requirements.linux.txt

COPY app ./app
COPY scripts ./scripts
COPY evaluation ./evaluation

# models are fetched on first use; mount a volume at /app/.cache/hf to persist them
RUN mkdir -p /app/.cache/hf /app/data/processed \
    && useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
