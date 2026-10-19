FROM python:3.11-slim

WORKDIR /ml

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock* ./
RUN uv sync --frozen 2>/dev/null || uv sync

COPY src/ src/

ENV PATH="/ml/.venv/bin:$PATH" \
    ML_DATA_DIR=/ml/data \
    ML_EXPERIMENTS_DIR=/ml/experiments \
    PYTHONUNBUFFERED=1

# Data and experiments are mounted volumes (see docker-compose.yml: ml-preprocess, ml-train).
#   python -m src.preprocess          raw JSON -> split manifests + (N,20,3) tensors + channel_scale
#   python -m src.train               baselines + final 1D CNN, writes experiments/<run>/
CMD ["python", "-m", "src.train", "--help"]
