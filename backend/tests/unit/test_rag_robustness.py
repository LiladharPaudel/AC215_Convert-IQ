"""Unit tests for the safety settings around the Gemini calls and the knowledge base in app/rag.

No network: Gemini and ChromaDB are replaced by fakes (see conftest.py).
"""
import json
import logging

import pytest

from app.rag import embedder, rag_chat, vectordb


def test_gemini_client_has_a_timeout_and_retries(monkeypatch):
    created = []
    monkeypatch.setattr(embedder.genai, "Client", lambda **kwargs: created.append(kwargs) or "client")
    monkeypatch.setattr(embedder, "_client", None)

    assert embedder.client() == "client"
    assert embedder.client() == "client"  # created once, then reused

    (kwargs,) = created
    options = kwargs["http_options"]
    assert options.timeout == int(embedder.GEMINI_TIMEOUT_S * 1000) == 30_000
    assert options.retry_options.attempts == embedder.GEMINI_RETRY_ATTEMPTS == 3
    assert kwargs["vertexai"] is True


def _capture_events(monkeypatch):
    events = []
    monkeypatch.setattr(embedder, "log_event",
                        lambda event, level=logging.INFO, **fields: events.append((event, level, fields)))
    return events


def test_each_gemini_call_is_logged(fake_genai, monkeypatch):
    events = _capture_events(monkeypatch)

    embedder.embed_texts(["a", "bb", "ccc"], batch_size=2)  # two batches = two calls
    rag_chat.generate("a prompt")

    assert [(e, f["operation"], f["ok"]) for e, _, f in events] == [
        ("gemini_call", "embed", True), ("gemini_call", "embed", True), ("gemini_call", "generate", True)]
    assert [f.get("n_texts") for _, _, f in events[:2]] == [2, 1]
    assert events[2][2]["prompt_chars"] == len("a prompt")
    assert events[2][2]["model"] == rag_chat.GENERATIVE_MODEL
    assert all(f["latency_ms"] >= 0 for _, _, f in events)


def test_a_failed_gemini_call_is_logged_then_raised(fake_genai, monkeypatch):
    events = _capture_events(monkeypatch)

    def broken(**kwargs):
        raise RuntimeError("quota exceeded")
    monkeypatch.setattr(fake_genai.models, "embed_content", broken)

    with pytest.raises(RuntimeError, match="quota exceeded"):
        embedder.embed_query("why did phase C drop?")

    ((event, level, fields),) = events
    assert event == "gemini_call" and level == logging.WARNING
    assert fields["operation"] == "embed" and fields["ok"] is False
    assert fields["error"] == "RuntimeError: quota exceeded"


def test_indexing_records_the_embedding_model(rag_dirs, fake_chroma):
    record = {"id": "c1", "text": "t", "source": "a.pdf", "chunk_index": 0, "method": "char-split",
              "embedding": [0.1, 0.2]}
    (rag_dirs / "embeddings-char-split.jsonl").write_text(json.dumps(record) + "\n")

    vectordb.run_load("char-split")

    metadata = fake_chroma.collections[vectordb.collection_name("char-split")].metadata
    assert metadata["embedding_model"] == vectordb.EMBEDDING_MODEL == "gemini-embedding-001"
    assert metadata["embedding_dim"] == vectordb.EMBEDDING_DIM == 768


@pytest.mark.parametrize("metadata, available, model", [
    ({"embedding_model": "gemini-embedding-001", "embedding_dim": 768}, True, "gemini-embedding-001"),
    ({}, True, None),  # built before the model was recorded: still usable
    ({"embedding_model": "text-embedding-004", "embedding_dim": 768}, False, "text-embedding-004"),
    ({"embedding_model": "gemini-embedding-001", "embedding_dim": 3072}, False, "gemini-embedding-001"),
])
def test_status_detects_a_changed_embedding_model(fake_chroma, metadata, available, model):
    fake_chroma.create_collection(vectordb.collection_name("char-split"), metadata=metadata)

    s = vectordb.status("char-split")

    assert s["available"] is available
    assert s["embedding_model"] == model
    if not available:
        assert s["reason"].startswith("re-embed needed")
