FROM python:3.11-slim

WORKDIR /ml

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock* ./
RUN uv sync --frozen 2>/dev/null || uv sync

COPY src/ src/
COPY modeling/ modeling/

ENV PATH="/ml/.venv/bin:$PATH" \
    ML_DATA_DIR=/ml/data \
    ML_EXPERIMENTS_DIR=/ml/experiments \
    PYTHONUNBUFFERED=1

# Data, experiments and the trained model are mounted volumes (see docker-compose.yml).
#   python -m src.preprocess                            raw JSON -> split -> (N,20,3) tensors
#   python modeling/train_baselines.py --data-dir data/processed --output modeling/baseline_results.json
#   python modeling/train_final_cnn.py --data-dir data/processed
#   python modeling/inference.py --input <wave.json> --output <ctx.json> --model data/processed/final_cnn_k5_alpha040.keras --scale data/processed/channel_scale.npy
CMD ["python", "-m", "src.preprocess", "--help"]
