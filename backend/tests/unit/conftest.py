"""Shared fakes for the RAG unit tests: no network, no GCP credentials, no ChromaDB."""

import logging
from types import SimpleNamespace

import pytest


class FakeModels:
    """Stands in for client().models (Gemini on Vertex AI)."""

    def __init__(self):
        self.embed_calls = []
        self.generate_calls = []
        self.replies = []  # queued responses for generate_content

    def embed_content(self, model, contents, config):
        self.embed_calls.append({
            "model": model,
            "contents": list(contents),
            "task": config.task_type,
            "dim": config.output_dimensionality,
        })
        # one 2-d vector per text: [length of the text, 1.0]
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[float(len(t)), 1.0]) for t in contents])

    def generate_content(self, model, contents, config):
        self.generate_calls.append({"model": model, "contents": contents, "config": config})
        if self.replies:
            return self.replies.pop(0)
        return SimpleNamespace(text="generated answer", function_calls=None,
                               candidates=[SimpleNamespace(content="model turn")])


class FakeCollection:
    """Stands in for a ChromaDB collection."""

    def __init__(self, name, metadata=None):
        self.name = name
        self.metadata = metadata
        self.ids = []
        self.query_args = None

    def add(self, ids, embeddings, documents, metadatas):
        self.ids.extend(ids)

    def count(self):
        return len(self.ids)

    def query(self, query_embeddings, n_results, include):
        self.query_args = {"query_embeddings": query_embeddings, "n_results": n_results}
        return {
            "documents": [["doc A", "doc B"]],
            "metadatas": [[{"source": "a.pdf", "chunk_index": 0}, {"source": "b.txt", "chunk_index": 3}]],
            "distances": [[0.123456, 0.5]],
        }


class FakeChroma:
    """Stands in for the ChromaDB client."""

    def __init__(self):
        self.collections = {}
        self.deleted = []

    def delete_collection(self, name):
        if name not in self.collections:
            raise ValueError(f"Collection {name} does not exist")
        self.deleted.append(name)
        del self.collections[name]

    def create_collection(self, name, metadata):
        self.collections[name] = FakeCollection(name, metadata)
        return self.collections[name]

    def get_collection(self, name):
        if name not in self.collections:
            raise ValueError(f"Collection {name} does not exist")
        return self.collections[name]


@pytest.fixture
def rag_dirs(tmp_path, monkeypatch):
    """Send every RAG output and log file to a temporary folder, never to rag_data/."""
    from app.rag import chunker, embedder, logger, rag_chat, vectordb

    out = tmp_path / "outputs"
    out.mkdir()
    monkeypatch.setattr(logger, "LOG_DIR", out / "logs")
    for module in (chunker, embedder, vectordb, rag_chat):
        monkeypatch.setattr(module, "OUTPUT_DIR", out)
    yield out
    for name in list(logging.Logger.manager.loggerDict):
        if name.startswith("rag."):
            for handler in logging.getLogger(name).handlers:
                handler.close()


@pytest.fixture
def fake_genai(monkeypatch):
    """Replace the Gemini client with FakeModels."""
    from app.rag import embedder

    fake = SimpleNamespace(models=FakeModels())
    monkeypatch.setattr(embedder, "_client", fake)
    return fake


@pytest.fixture
def fake_chroma(monkeypatch):
    """Replace the ChromaDB client with FakeChroma."""
    from app.rag import vectordb

    fake = FakeChroma()
    monkeypatch.setattr(vectordb, "get_client", lambda: fake)
    return fake
