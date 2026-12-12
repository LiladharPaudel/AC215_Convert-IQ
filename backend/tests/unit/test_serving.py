"""CNN serving path: Wenwen's calibrated inference behind MODEL_BACKEND, with rules as fallback.

Runs without TensorFlow: a fake logits model stands in for the Keras network, so these tests check
the plumbing (input layout, scaling, calibration, 48 -> 8 mapping, batching, fallback, API fields).
test_real_cnn_artifact tests the Vertex serving artifacts when TensorFlow is installed.
"""
import json
import logging
import pathlib

import numpy as np
import pytest

from app import serving
from app.parsing import parse_episode

DATA = pathlib.Path(__file__).resolve().parents[2] / "sample_data"
inference, fault_mapping = serving._import_wenwen()
MAPPING = fault_mapping.load_mapping(serving.ML_MODELING_DIR / "fault_mapping.json")
SCALE = np.array([900.0, 1100.0, 1000.0])
T = 1.1395


class FakeLogitsModel:
    """Deterministic linear stand-in for the logits head: (n, 20, 3) -> (n, 48)."""

    def __init__(self, seed=0, bias=None):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(size=(60, 48))
        self.b = np.zeros(48) if bias is None else np.asarray(bias, dtype=float)
        self.calls = 0

    def predict(self, x, verbose=0, batch_size=None):
        self.calls += 1
        x = np.asarray(x, dtype=np.float64)
        return x.reshape(len(x), 60) @ self.w + self.b


def _episode(name="episode_phase_c_open.json"):
    return parse_episode(name, (DATA / name).read_bytes())


def _cnn(model=None):
    return serving.CnnBackend(model or FakeLogitsModel(), SCALE, T, MAPPING, version="cnn-test")


def test_phase_major_layout_matches_training():
    row = np.arange(60, dtype=np.float32)[None, :]
    x = serving.episode_to_cycles(row)[0]
    np.testing.assert_array_equal(x, inference.normalize_waveform({"mea_value": row[0].tolist()}))
    np.testing.assert_array_equal(x[:, 0], np.arange(20))      # phase A
    np.testing.assert_array_equal(x[:, 2], np.arange(40, 60))  # phase C


def test_batched_path_equals_wenwens_predict_context():
    ep = _episode()
    model = FakeLogitsModel(seed=3)
    out = _cnn(model).predict_episode(ep)
    assert model.calls == 1                                    # one forward pass for the episode
    for cyc, (pred, fault_id) in zip(ep[:10], out[:10]):
        ctx = inference.predict_context(None, SCALE, cyc.reshape(3, 20).T, temperature=T,
                                        mapping=MAPPING, logits_model=model)
        top = ctx["product_output"]["top_product"]
        assert pred.label == top["label"]
        assert pred.confidence == pytest.approx(top["probability"], abs=1e-4)
        assert pred.healthy == (top["key"] == "healthy")
        assert fault_id == ctx["model_output"]["top_predictions"][0]["fault_id"]
        alts = ctx["product_output"]["product_predictions"][1:3]
        assert [a.label for a in pred.alternatives] == [a["label"] for a in alts]


def test_healthy_category_and_labels():
    bias = np.full(48, -20.0)
    bias[0] = 20.0                                             # fault id 0 = healthy
    model = FakeLogitsModel(bias=bias)
    model.w[:] = 0.0
    pred, fault_id = _cnn(model).predict_episode(_episode("episode_healthy.json"))[0]
    assert fault_id == 0 and pred.healthy and pred.label == "Healthy / Normal Operation"
    assert pred.confidence > 0.99


def test_fallback_to_rules_when_cnn_cannot_load(monkeypatch, capsys, tmp_path):
    from app import observability as obs
    obs.configure_logging()
    monkeypatch.setenv("MODEL_BACKEND", "cnn")
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.keras"))
    monkeypatch.setenv("MODEL_VERSION", "cnn-k5-a040-T1.14-deadbeef")
    backend = serving.load_backend()
    assert backend.name == "rules" and backend.version == "rules-v0"   # never claims the CNN
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    ev = [e for e in events if e.get("event") == "model_load"][-1]
    assert ev["severity"] == "WARNING" and ev["fallback"] is True and ev["requested"] == "cnn"


def test_unset_or_invalid_backend_means_rules(monkeypatch):
    monkeypatch.delenv("MODEL_BACKEND", raising=False)
    assert serving.load_backend().name == "rules"
    monkeypatch.setenv("MODEL_BACKEND", "gpu")
    assert serving.load_backend().name == "rules"


def test_api_with_cnn_backend(monkeypatch, capsys):
    from fastapi.testclient import TestClient

    from app import main
    from app import observability as obs
    obs.configure_logging()
    monkeypatch.setattr(main, "BACKEND", _cnn())
    client = TestClient(main.app)

    card = client.get("/api/model").json()
    assert card["backend"] == "cnn" and card["taxonomy"] == MAPPING["taxonomy"] and len(card["classes"]) == 8
    assert client.get("/api/health").json()["model_backend"] == "cnn"

    f = DATA / "episode_phase_c_open.json"
    r = client.post("/api/predict", files={"file": (f.name, f.read_bytes(), "application/json")})
    assert r.status_code == 200
    body = r.json()
    assert body["model_backend"] == "cnn" and body["model_version"] == "cnn-test"
    assert body["verdict"]["label"] in card["classes"]
    assert all(c["healthy"] is not None and 0 <= c["fault_id"] < 48 for c in body["cycles"])
    ev = [json.loads(line) for line in capsys.readouterr().out.splitlines() if '"event": "predict"' in line][-1]
    assert ev["model_backend"] == "cnn" and ev["label"] == body["verdict"]["label"]


def test_rules_response_carries_new_fields():
    from fastapi.testclient import TestClient

    from app.main import app
    f = DATA / "episode_phase_c_open.json"
    body = TestClient(app).post("/api/predict", files={"file": (f.name, f.read_bytes(), "application/json")}).json()
    assert body["model_backend"] == "rules" and body["taxonomy"] == "rules-v0"
    assert body["cycles"][0]["healthy"] is True and body["cycles"][-1]["healthy"] is False
    assert body["cycles"][0]["fault_id"] is None


def test_rag_prompt_names_every_label_of_both_backends():
    from app.rag.config import SYSTEM_PROMPT
    prompt = " ".join(SYSTEM_PROMPT.split())                   # the prompt wraps lines
    for label in [*serving.RulesBackend.classes, *(g["label"] for g in MAPPING["groups"])]:
        assert label in prompt, label


def test_real_cnn_artifact(monkeypatch):
    """Load and test the deployed Vertex CNN serving artifacts."""
    pytest.importorskip("tensorflow")

    artifacts = serving.REPO_ROOT / "models/cnn"

    metadata = json.loads(
        (artifacts / "metadata.json").read_text()
    )

    monkeypatch.setenv(
        "MODEL_PATH",
        str(artifacts / "final_cnn_k5_alpha040.keras"),
    )
    monkeypatch.setenv(
        "SCALE_PATH",
        str(artifacts / "channel_scale.npy"),
    )
    monkeypatch.setenv(
        "TEMPERATURE_PATH",
        str(artifacts / "temperature.json"),
    )
    monkeypatch.setenv(
        "MAPPING_PATH",
        str(serving.ML_MODELING_DIR / "fault_mapping.json"),
    )
    monkeypatch.setenv(
        "MODEL_VERSION",
        metadata["model_version"],
    )

    backend = serving.CnnBackend.from_env()

    assert backend.name == "cnn"
    assert backend.version == metadata["model_version"]
    assert backend.temperature == metadata["temperature"]

    out = backend.predict_episode(_episode())

    assert len(out) == 40
    assert all(
        p.label in backend.classes
        and 0 < p.confidence <= 1
        for p, _ in out
    )
    assert all(0 <= fault_id < 48 for _, fault_id in out)

    # OOD threshold next to the model is loaded, and a real healthy episode is not flagged
    assert backend.ood_threshold is not None
    assert backend.ood_threshold["model_version"] == metadata["model_version"]
    _, ood = backend.predict_with_ood(_episode("real_candidates/episode_healthy.json"))
    assert ood is not None and ood.flagged is False

    logging.getLogger(__name__).info(
        "Real Vertex CNN test passed: %s",
        backend.version,
    )


# ---------------------------------------------------------------- OOD energy check (MS4 TF feedback)

def _ood_cfg(threshold, min_fraction=0.5):
    return {"method": "energy", "temperature": T, "threshold": threshold, "episode_min_fraction": min_fraction}


def test_ood_fraction_matches_energy_formula():
    ep = _episode()
    model = FakeLogitsModel(seed=5)
    energy = inference.energy_score(model.predict(inference.asinh_scale(serving.episode_to_cycles(ep), SCALE)), T)
    threshold = float(np.median(energy))
    out, ood = _cnn_with(model, _ood_cfg(threshold)).predict_with_ood(ep)
    assert len(out) == len(ep) and model.calls == 2                # one pass here, one above for the check
    assert ood.flagged_fraction == pytest.approx(np.mean(energy > threshold), abs=1e-4)
    assert ood.threshold == threshold and ood.method == "energy"


def test_ood_flag_needs_more_than_the_minimum_fraction():
    ep = _episode()
    assert _cnn_with(FakeLogitsModel(), _ood_cfg(-1e9)).predict_with_ood(ep)[1].flagged is True
    assert _cnn_with(FakeLogitsModel(), _ood_cfg(1e9)).predict_with_ood(ep)[1].flagged is False
    all_above = _cnn_with(FakeLogitsModel(), _ood_cfg(-1e9, min_fraction=0.99)).predict_with_ood(ep)[1]
    assert all_above.flagged_fraction == 1.0 and all_above.flagged is True


def test_ood_is_none_without_threshold_and_for_rules():
    ep = _episode()
    assert _cnn().predict_with_ood(ep)[1] is None
    out, ood = serving.RulesBackend().predict_with_ood(ep)
    assert ood is None and len(out) == len(ep)


def test_load_ood_threshold_checks_the_model_file(tmp_path, capsys):
    from app import observability as obs
    obs.configure_logging()
    model_file = tmp_path / "model.keras"
    model_file.write_bytes(b"weights")
    cfg_file = tmp_path / "ood_threshold.json"

    assert serving.load_ood_threshold(cfg_file, model_file, T) is None          # missing file
    cfg_file.write_text(json.dumps({**_ood_cfg(-10.0), "model_md5": "0" * 32}))
    assert serving.load_ood_threshold(cfg_file, model_file, T) is None          # made for another model
    cfg_file.write_text(json.dumps({**_ood_cfg(-10.0), "model_md5": serving._md5(model_file)}))
    assert serving.load_ood_threshold(cfg_file, model_file, T)["threshold"] == -10.0

    assert serving.load_ood_threshold(cfg_file, model_file, T + 0.1) is None
    cfg = json.loads(cfg_file.read_text())
    del cfg["temperature"]
    cfg_file.write_text(json.dumps(cfg))
    assert serving.load_ood_threshold(cfg_file, model_file, T) is None

    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if '"ood_load"' in line]
    assert [e["enabled"] for e in events] == [False, False, True, False, False]
    assert events[2]["temperature"] == T
    assert all("temperature" in e["reason"] for e in events[3:])
    assert events[0]["severity"] == "WARNING" and "model_md5" in events[1]["reason"]


def test_api_reports_ood_and_combines_it_with_in_distribution(monkeypatch, capsys):
    from fastapi.testclient import TestClient

    from app import main
    from app import observability as obs
    obs.configure_logging()
    client = TestClient(main.app)
    f = DATA / "episode_phase_c_open.json"
    files = {"file": (f.name, f.read_bytes(), "application/json")}

    monkeypatch.setattr(main, "BACKEND", _cnn_with(FakeLogitsModel(), _ood_cfg(-1e9)))
    body = client.post("/api/predict", files=files).json()
    assert body["ood"]["flagged"] is True and body["ood"]["flagged_fraction"] == 1.0
    assert body["in_distribution"] is False                            # amplitude is fine, OOD says no
    ev = [json.loads(line) for line in capsys.readouterr().out.splitlines() if '"event": "predict"' in line][-1]
    assert ev["ood_flagged"] is True and ev["amplitude_ok"] is True and ev["in_distribution"] is False

    monkeypatch.setattr(main, "BACKEND", _cnn_with(FakeLogitsModel(), _ood_cfg(1e9)))
    body = client.post("/api/predict", files=files).json()
    assert body["ood"]["flagged"] is False and body["in_distribution"] is True

    monkeypatch.setattr(main, "BACKEND", serving.RulesBackend())
    body = client.post("/api/predict", files=files).json()
    assert body["ood"] is None and body["in_distribution"] is True


def _cnn_with(model, ood_cfg):
    return serving.CnnBackend(model, SCALE, T, MAPPING, version="cnn-test", ood_threshold=ood_cfg)
