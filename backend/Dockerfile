# ConverterIQ API image for docker compose and CI. Serves the same CNN as Cloud Run.
# Build context is the REPO ROOT (see docker-compose.yml and the root .dockerignore),
# because the image also needs ml/modeling/ (CNN inference code) and models/cnn/ (the model).
FROM python:3.11-slim

WORKDIR /srv

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
RUN pip install uv

COPY backend/pyproject.toml backend/uv.lock ./
RUN uv sync --frozen --no-dev

# CNN runtime, pinned to the versions the model was trained with (same as mlops/Dockerfile.cloudrun).
ARG TF_VERSION=2.21.0
ARG KERAS_VERSION=3.15.1
RUN uv pip install --python /srv/.venv/bin/python --no-cache \
      "tensorflow-cpu==${TF_VERSION}" "keras==${KERAS_VERSION}"

COPY backend/app/ app/
COPY backend/rag_data/ rag_data/
COPY ml/modeling/inference.py ml/modeling/fault_mapping.py ml/modeling/fault_mapping.json ml_modeling/
COPY models/cnn/ model/

# Where serving.py finds the CNN code and files. MODEL_BACKEND is set in docker-compose.yml.
ENV PATH="/srv/.venv/bin:$PATH" \
    RAG_DATA_DIR=/srv/rag_data \
    PYTHONPATH=/srv/ml_modeling \
    MODEL_PATH=/srv/model/final_cnn_k5_alpha040.keras \
    SCALE_PATH=/srv/model/channel_scale.npy \
    TEMPERATURE_PATH=/srv/model/temperature.json \
    MAPPING_PATH=/srv/ml_modeling/fault_mapping.json \
    TF_CPP_MIN_LOG_LEVEL=2

EXPOSE 8000

# Same image serves the API (default) and runs the RAG indexing job:
#   docker compose run --rm rag-index
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
