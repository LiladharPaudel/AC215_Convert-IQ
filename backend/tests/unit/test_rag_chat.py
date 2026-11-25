"""Unit tests for answering with RAG (app/rag): prompt building, generation, the
example report, the chat loop, the tool-calling agent and the command line.
Gemini and retrieval are replaced by fakes; no network or credentials needed."""

import sys
from types import SimpleNamespace

import pytest

from app.rag import agent, cli, rag_chat

HITS = [{"text": "An open phase gives zero current.", "source": "paper.pdf", "chunk_index": 2, "distance": 0.1}]
VERDICT = {"label": "Phase C disconnection", "confidence": 0.96}


# ---- prompt and generation ----

def test_build_prompt_lists_passages_and_ends_with_the_question():
    prompt = rag_chat.build_prompt("Why?", HITS)
    assert "### Source: paper.pdf (chunk 2)" in prompt
    assert prompt.endswith("## Question\nWhy?")
    assert "Classifier verdict" not in prompt


def test_build_prompt_includes_the_verdict_as_json():
    prompt = rag_chat.build_prompt("Why?", HITS, VERDICT)
    assert "## Classifier verdict" in prompt
    assert '"label": "Phase C disconnection"' in prompt


def test_generate_sends_the_system_prompt(fake_genai):
    assert rag_chat.generate("prompt text") == "generated answer"
    call = fake_genai.models.generate_calls[0]
    assert call["model"] == rag_chat.GENERATIVE_MODEL
    assert call["config"].system_instruction == rag_chat.SYSTEM_PROMPT
    assert call["contents"][0].parts[0].text == "prompt text"


def test_generate_returns_an_empty_string_when_the_model_gives_no_text(fake_genai):
    fake_genai.models.replies.append(SimpleNamespace(text=None))
    assert rag_chat.generate("prompt") == ""


def test_answer_retrieves_on_the_verdict_label(rag_dirs, monkeypatch):
    seen = {}
    monkeypatch.setattr(rag_chat, "retrieve", lambda q, method, k, log: seen.update(q=q, k=k) or HITS)
    monkeypatch.setattr(rag_chat, "generate", lambda prompt: "the answer")
    text, hits = rag_chat.answer("What to inspect?", k=3, context=VERDICT,
                                 log=rag_chat.get_logger("unit"))
    assert (text, hits) == ("the answer", HITS)
    assert seen == {"q": "Phase C disconnection: What to inspect?", "k": 3}


def test_answer_without_a_verdict_retrieves_on_the_question(monkeypatch):
    seen = {}
    monkeypatch.setattr(rag_chat, "retrieve", lambda q, method, k, log: seen.update(q=q) or HITS)
    monkeypatch.setattr(rag_chat, "generate", lambda prompt: "the answer")
    rag_chat.answer("What to inspect?")
    assert seen == {"q": "What to inspect?"}


# ---- example report and chat loop ----

def test_run_example_writes_a_markdown_report(rag_dirs, monkeypatch, capsys):
    monkeypatch.setattr(rag_chat, "answer", lambda q, method, k, context, log: ("the answer", HITS))
    rag_chat.run_example("Explain", "recursive-split", 5, VERDICT)
    report = (rag_dirs / "example-retrieval.md").read_text()
    assert "## Classifier verdict" in report
    assert "**[1] paper.pdf** (chunk 2" in report
    assert report.rstrip().endswith("the answer")
    assert "the answer" in capsys.readouterr().out


def test_run_chat_answers_until_exit(rag_dirs, monkeypatch, capsys):
    typed = iter(["Why phase C?", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(typed))
    asked = []
    monkeypatch.setattr(rag_chat, "answer", lambda q, method, k, log: asked.append(q) or ("because", HITS))
    rag_chat.run_chat("recursive-split", 5)
    assert asked == ["Why phase C?"]
    assert "assistant > because" in capsys.readouterr().out


# ---- tool-calling agent ----

class _Part:
    def __init__(self, text=None):
        self.text = text

    @staticmethod
    def from_function_response(name, response):
        return SimpleNamespace(name=name, response=response)


def _fake_types():
    """Minimal stand-in for google.genai.types, enough for run_agent."""
    return SimpleNamespace(
        Tool=lambda function_declarations: SimpleNamespace(decls=function_declarations),
        FunctionDeclaration=SimpleNamespace(from_callable=lambda client, callable: callable.__name__),
        GenerateContentConfig=lambda **kw: SimpleNamespace(**kw),
        Content=lambda role, parts: SimpleNamespace(role=role, parts=parts),
        Part=_Part,
    )


def _reply(calls=None, text=""):
    return SimpleNamespace(function_calls=calls, text=text, candidates=[SimpleNamespace(content="model turn")])


def test_search_fault_docs_uses_retrieval(monkeypatch):
    monkeypatch.setattr(agent, "retrieve", lambda q, method, k: [{"q": q, "method": method, "k": k}])
    assert agent.search_fault_docs("igbt", k=2) == [{"q": "igbt", "method": agent.DEFAULT_METHOD, "k": 2}]


def test_get_latest_prediction_returns_a_verdict():
    assert {"label", "confidence"} <= agent.get_latest_prediction().keys()


def test_run_agent_calls_a_tool_then_answers(rag_dirs, fake_genai, monkeypatch, capsys):
    monkeypatch.setattr(agent, "types", _fake_types())
    call = SimpleNamespace(name="get_latest_prediction", args={})
    fake_genai.models.replies += [_reply([call]), _reply(text="Final explanation.")]
    agent.run_agent("Explain the latest verdict")
    assert "Final explanation." in capsys.readouterr().out
    contents = fake_genai.models.generate_calls[1]["contents"]
    tool_turn = contents[2]  # question, model turn, tool result, ...
    assert tool_turn.parts[0].name == "get_latest_prediction"
    assert tool_turn.parts[0].response["result"]["label"] == "Phase C disconnection"


def test_run_agent_stops_after_max_steps(rag_dirs, fake_genai, monkeypatch):
    monkeypatch.setattr(agent, "types", _fake_types())
    call = SimpleNamespace(name="get_latest_prediction", args={})
    fake_genai.models.replies += [_reply([call]), _reply([call])]
    agent.run_agent("Keep calling tools", max_steps=2)
    assert len(fake_genai.models.generate_calls) == 2
    log_file = next((rag_dirs / "logs").glob("run-agent-*.log"))
    assert "max_steps" in log_file.read_text()


# ---- command line ----

@pytest.mark.parametrize("args, expected", [
    (["--chunk", "--method", "char-split"], [("chunk", "char-split")]),
    (["--all"], [("chunk", cli.DEFAULT_METHOD), ("embed", cli.DEFAULT_METHOD), ("load", cli.DEFAULT_METHOD)]),
    (["--query", "phase loss", "--k", "3"], [("query", "phase loss", cli.DEFAULT_METHOD, 3)]),
    (["--example"], [("example", cli.EXAMPLE_QUESTION)]),
    (["--chat"], [("chat",)]),
    (["--agent", "Why?"], [("agent", "Why?")]),
])
def test_cli_runs_the_requested_stages(monkeypatch, args, expected):
    from app.rag import chunker, embedder, vectordb

    calls = []
    monkeypatch.setattr(chunker, "run", lambda m: calls.append(("chunk", m)))
    monkeypatch.setattr(embedder, "run", lambda m: calls.append(("embed", m)))
    monkeypatch.setattr(vectordb, "run_load", lambda m: calls.append(("load", m)))
    monkeypatch.setattr(vectordb, "run_query", lambda q, m, k: calls.append(("query", q, m, k)))
    monkeypatch.setattr(rag_chat, "run_example", lambda q, m, k, ctx: calls.append(("example", q)))
    monkeypatch.setattr(rag_chat, "run_chat", lambda m, k: calls.append(("chat",)))
    monkeypatch.setattr(agent, "run_agent", lambda q: calls.append(("agent", q)))
    monkeypatch.setattr(sys, "argv", ["cli", *args])
    cli.main()
    assert calls == expected


def test_cli_without_options_prints_help(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["cli"])
    cli.main()
    assert "usage" in capsys.readouterr().out.lower()