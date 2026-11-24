"""Unit tests for the safety settings around the Gemini calls in app/rag.

No network: genai.Client is replaced by a fake that records how it was created.
"""
import logging

import pytest

from app.rag import embedder, rag_chat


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
