"""Unit tests for the safety settings around the Gemini calls in app/rag.

No network: genai.Client is replaced by a fake that records how it was created.
"""
from app.rag import embedder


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
