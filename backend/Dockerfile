FROM python:3.11-slim

WORKDIR /srv

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
RUN pip install uv

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY app/ app/
COPY rag_data/ rag_data/

ENV PATH="/srv/.venv/bin:$PATH" \
    RAG_DATA_DIR=/srv/rag_data

EXPOSE 8000

# Same image serves the API (default) and runs the RAG indexing job:
#   docker compose run --rm rag-index
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
