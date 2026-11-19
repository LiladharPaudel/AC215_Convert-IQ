import json

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _json_lines(capsys):
    out = capsys.readouterr().out
    lines = []
    for line in out.splitlines():
        try:
            lines.append(json.loads(line))
        except ValueError:
            pass
    return lines


def test_request_log_is_json_with_latency_and_request_id(capsys):
    # reattach the handler to the pytest-captured stdout
    from app import observability as obs
    obs.configure_logging()
    r = client.get("/api/model", headers={"X-Request-ID": "test-req-1"})
    assert r.status_code == 200
    assert r.headers["X-Request-ID"] == "test-req-1"
    events = [line for line in _json_lines(capsys) if line.get("event") == "request"]
    assert events, "no request log line emitted"
    e = events[-1]
    assert e["path"] == "/api/model" and e["status"] == 200
    assert e["request_id"] == "test-req-1"
    assert isinstance(e["latency_ms"], (int, float))
    assert e["severity"] == "INFO"


def test_predict_emits_structured_event(capsys):
    from app import observability as obs
    obs.configure_logging()
    with open("sample_data/episode_phase_c_open.json", "rb") as f:
        r = client.post("/api/predict", files={"file": ("episode_phase_c_open.json", f, "application/json")})
    assert r.status_code == 200
    events = [line for line in _json_lines(capsys) if line.get("event") == "predict"]
    assert events, "no predict event logged"
    e = events[-1]
    assert e["label"] == r.json()["verdict"]["label"]
    assert 0 <= e["confidence"] <= 1
    assert e["n_cycles"] == r.json()["episode"]["n_cycles"]
    assert "model_version" in e and "inference_ms" in e


def test_health_is_not_logged(capsys):
    from app import observability as obs
    obs.configure_logging()
    client.get("/api/health")
    assert not [line for line in _json_lines(capsys) if line.get("path") == "/api/health"]
