FROM python:3.11-slim

WORKDIR /srv

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
RUN pip install --upgrade pip uv

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen

COPY app/ app/
COPY rag_data/ rag_data/

ENV PATH="/srv/.venv/bin:$PATH" \
    RAG_DATA_DIR=/srv/rag_data \
    MODEL_VERSION=cnn-deploy-v0 \
    MODEL_DEPLOY_PATH=/srv/model/final_cnn_k5_alpha040.keras \
    MODEL_SCALE_PATH=/srv/model/channel_scale.npy \
    MODEL_GCS_URI= \
    MODEL_SCALE_GCS_URI=

RUN mkdir -p /srv/model

EXPOSE 8080

# Keep the public API contract unchanged, but deploy the staging app that can
# load the trained CNN model when the artifact is available in the image or mounted at runtime.
CMD ["sh", "-c", "python -m app.startup_fetch_model; uvicorn app.deploy_main:app --host 0.0.0.0 --port ${PORT:-8080}"]
