"""Unit tests for the RAG indexing pipeline (app/rag): logger, loaders, chunker,
embedder and vector store. Gemini and ChromaDB are replaced by fakes from
conftest.py, so these tests need no network, credentials or running database."""

import json

import pytest

from app.rag import chunker, embedder, loaders, logger, vectordb

TEXT = " ".join(f"Sentence number {i} about converter faults." for i in range(40))


def _topic_embed(sentences):
    """Fake embedding: IGBT sentences point one way, all others the other way."""
    return [[1.0, 0.0] if "IGBT" in s else [0.0, 1.0] for s in sentences]


def _read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


# ---- logger ----

def test_get_logger_writes_a_log_file(rag_dirs):
    log = logger.get_logger("unit")
    log.info("hello from the test")
    files = list((rag_dirs / "logs").glob("run-unit-*.log"))
    assert len(files) == 1
    assert "hello from the test" in files[0].read_text()


# ---- loaders ----

def test_load_documents_reads_text_files_and_skips_others(tmp_path):
    (tmp_path / "a.txt").write_text("Phase   C\n\n open.", encoding="utf-8")
    (tmp_path / "b.md").write_text("# IGBT fault", encoding="utf-8")
    (tmp_path / "c.csv").write_text("x,y")
    (tmp_path / ".hidden.txt").write_text("secret")
    (tmp_path / "empty.txt").write_text("   ")
    assert list(loaders.load_documents(tmp_path)) == [
        {"source": "a.txt", "text": "Phase C open."},
        {"source": "b.md", "text": "# IGBT fault"},
    ]


def test_load_documents_reads_pdfs(tmp_path, monkeypatch):
    (tmp_path / "paper.pdf").write_bytes(b"%PDF-fake")
    monkeypatch.setattr(loaders, "_read_pdf", lambda path: "Open-circuit  fault\nin IGBT")
    assert list(loaders.load_documents(tmp_path)) == [
        {"source": "paper.pdf", "text": "Open-circuit fault in IGBT"},
    ]


def test_read_pdf_of_a_blank_page_is_empty(tmp_path):
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    path = tmp_path / "blank.pdf"
    with path.open("wb") as f:
        writer.write(f)
    assert loaders._read_pdf(path) == ""


# ---- chunker ----

def test_char_split_respects_the_size_limit():
    pieces = chunker.char_split(TEXT, size=100, overlap=10)
    assert len(pieces) > 1
    assert all(len(p) <= 100 for p in pieces)


def test_recursive_split_keeps_sentences_whole():
    pieces = chunker.recursive_split(TEXT, size=120, overlap=0)
    assert len(pieces) > 1
    assert all(len(p) <= 120 and p.rstrip().endswith(".") for p in pieces)


def test_semantic_split_starts_a_new_chunk_when_the_topic_changes():
    text = "IGBT one. IGBT two. Grid one. Grid two. IGBT three."
    assert chunker.semantic_split(text, _topic_embed) == [
        "IGBT one. IGBT two.",
        "Grid one. Grid two.",
        "IGBT three.",
    ]


def test_semantic_split_caps_the_chunk_length():
    text = " ".join(f"IGBT {i}." for i in range(5))
    assert len(chunker.semantic_split(text, _topic_embed, max_sentences=2)) == 3


def test_semantic_split_of_one_sentence_needs_no_embedding():
    assert chunker.semantic_split("Only one sentence.", embed_fn=None) == ["Only one sentence."]


@pytest.mark.parametrize("method", ["char-split", "recursive-split"])
def test_chunker_run_writes_one_json_line_per_chunk(rag_dirs, monkeypatch, method):
    monkeypatch.setattr(chunker, "load_documents", lambda: iter([{"source": "a.txt", "text": TEXT}]))
    chunker.run(method)
    rows = _read_jsonl(rag_dirs / f"chunks-{method}.jsonl")
    assert len(rows) > 1
    assert {r["source"] for r in rows} == {"a.txt"}
    assert {r["method"] for r in rows} == {method}
    assert [r["chunk_index"] for r in rows] == list(range(len(rows)))


def test_chunker_run_semantic_uses_the_embedder(rag_dirs, monkeypatch):
    monkeypatch.setattr(chunker, "load_documents",
                        lambda: iter([{"source": "s.txt", "text": "IGBT one. Grid one."}]))
    monkeypatch.setattr(embedder, "embed_texts", _topic_embed)
    chunker.run("semantic-split")
    rows = _read_jsonl(rag_dirs / "chunks-semantic-split.jsonl")
    assert [r["text"] for r in rows] == ["IGBT one.", "Grid one."]


def test_chunker_run_rejects_an_unknown_method(rag_dirs):
    with pytest.raises(AssertionError):
        chunker.run("magic-split")


# ---- embedder ----

def test_embed_texts_pages_through_batches(fake_genai):
    vectors = embedder.embed_texts(["a", "bb", "ccc", "dddd", "eeeee"], batch_size=2)
    assert vectors == [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0], [4.0, 1.0], [5.0, 1.0]]
    calls = fake_genai.models.embed_calls
    assert [c["contents"] for c in calls] == [["a", "bb"], ["ccc", "dddd"], ["eeeee"]]
    assert {c["task"] for c in calls} == {"RETRIEVAL_DOCUMENT"}
    assert {c["dim"] for c in calls} == {embedder.EMBEDDING_DIM}


def test_embed_query_uses_the_query_task(fake_genai):
    assert embedder.embed_query("phase loss") == [10.0, 1.0]
    assert fake_genai.models.embed_calls[0]["task"] == "RETRIEVAL_QUERY"


def test_client_is_created_once_with_vertex_settings(monkeypatch):
    made = []
    monkeypatch.setattr(embedder, "_client", None)
    monkeypatch.setattr(embedder.genai, "Client", lambda **kw: made.append(kw) or object())
    first = embedder.client()
    assert embedder.client() is first
    assert len(made) == 1 and made[0]["vertexai"] is True


def test_embedder_run_adds_an_embedding_to_every_chunk(rag_dirs, fake_genai):
    chunks = [{"id": str(i), "text": "x" * (i + 1)} for i in range(3)]
    (rag_dirs / "chunks-char-split.jsonl").write_text("".join(json.dumps(c) + "\n" for c in chunks))
    embedder.run("char-split", batch_size=2)
    rows = _read_jsonl(rag_dirs / "embeddings-char-split.jsonl")
    assert [r["embedding"] for r in rows] == [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]


# ---- vector store ----

def test_get_client_uses_the_chroma_server_by_default(monkeypatch):
    monkeypatch.delenv("CHROMADB_PATH", raising=False)
    monkeypatch.setenv("CHROMADB_HOST", "chroma.example")
    monkeypatch.setenv("CHROMADB_PORT", "1234")
    monkeypatch.setattr(vectordb.chromadb, "HttpClient", lambda host, port: ("server", host, port))
    assert vectordb.get_client() == ("server", "chroma.example", 1234)


def test_get_client_uses_a_local_index_when_a_path_is_set(monkeypatch, tmp_path):
    monkeypatch.setenv("CHROMADB_PATH", str(tmp_path))
    monkeypatch.setattr(vectordb.chromadb, "PersistentClient", lambda path: ("local", path))
    assert vectordb.get_client() == ("local", str(tmp_path))


def test_run_load_rebuilds_the_collection_in_batches(rag_dirs, fake_chroma):
    records = [{"id": str(i), "embedding": [0.1, 0.2], "text": f"t{i}", "source": "a.txt",
                "chunk_index": i, "method": "char-split"} for i in range(3)]
    (rag_dirs / "embeddings-char-split.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    vectordb.run_load("char-split", batch_size=2)   # first load: nothing to drop
    vectordb.run_load("char-split", batch_size=2)   # reload: the old collection is dropped first
    name = vectordb.collection_name("char-split")
    assert fake_chroma.deleted == [name]
    assert fake_chroma.collections[name].count() == 3


def test_retrieve_returns_hits_with_sources(rag_dirs, fake_chroma, monkeypatch):
    name = vectordb.collection_name("recursive-split")
    fake_chroma.create_collection(name, metadata={})
    monkeypatch.setattr(vectordb, "embed_query", lambda q: [0.1, 0.2])
    hits = vectordb.retrieve("phase loss", "recursive-split", k=2, log=logger.get_logger("unit"))
    assert hits == [
        {"text": "doc A", "source": "a.pdf", "chunk_index": 0, "distance": 0.1235},
        {"text": "doc B", "source": "b.txt", "chunk_index": 3, "distance": 0.5},
    ]
    assert fake_chroma.collections[name].query_args == {"query_embeddings": [[0.1, 0.2]], "n_results": 2}


def test_run_query_prints_numbered_hits(rag_dirs, fake_chroma, monkeypatch, capsys):
    fake_chroma.create_collection(vectordb.collection_name("recursive-split"), metadata={})
    monkeypatch.setattr(vectordb, "embed_query", lambda q: [0.1, 0.2])
    vectordb.run_query("phase loss", "recursive-split", 2)
    out = capsys.readouterr().out
    assert "[1] a.pdf (chunk 0" in out and "[2] b.txt (chunk 3" in out


def test_status_reports_the_chunk_count(fake_chroma):
    col = fake_chroma.create_collection(vectordb.collection_name("char-split"), metadata={})
    col.add(ids=["1", "2"], embeddings=None, documents=None, metadatas=None)
    assert vectordb.status("char-split") == {
        "available": True, "collection": vectordb.collection_name("char-split"), "chunks": 2,
        "embedding_model": None,
    }


def test_status_never_raises_when_the_collection_is_missing(fake_chroma):
    s = vectordb.status("char-split")
    assert s["available"] is False and s["chunks"] == 0
    assert "does not exist" in s["reason"]