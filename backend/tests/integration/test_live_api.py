"""Integration tests against a running API (for example the docker compose stack).

The API address comes from API_BASE_URL (default http://localhost:8000).
If no API answers there, these tests are skipped, so plain `pytest` still
works without the stack running.
"""

import os
import pathlib

import httpx
import pytest

BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000").rstrip("/")
DATA = pathlib.Path(__file__).resolve().parents[2] / "sample_data"


def _api_is_up() -> bool:
    try:
        return httpx.get(f"{BASE_URL}/api/health", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


pytestmark = pytest.mark.skipif(not _api_is_up(), reason=f"no API running at {BASE_URL}")


def test_live_health():
    r = httpx.get(f"{BASE_URL}/api/health", timeout=10)
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_live_predict_sample_episode():
    sample = DATA / "episode_phase_c_open.json"
    r = httpx.post(
        f"{BASE_URL}/api/predict",
        files={"file": (sample.name, sample.read_bytes(), "application/json")},
        timeout=60,
    )
    assert r.status_code == 200
    body = r.json()
    assert body["verdict"]["label"]
    assert len(body["cycles"]) == 40


def test_live_bad_file_is_rejected():
    bad = b'[{"mea_value": [1, 2, 3]}]'
    r = httpx.post(
        f"{BASE_URL}/api/predict",
        files={"file": ("bad.json", bad, "application/json")},
        timeout=10,
    )
    assert r.status_code == 422


# ---- the deployed model (step 10: the local stack serves the same CNN as Cloud Run) ----

EXPECTED_BACKEND = os.getenv("EXPECTED_MODEL_BACKEND", "cnn")
REAL = DATA / "real_candidates"
REAL_SAMPLES = {
    "episode_healthy.json": "Healthy / Normal Operation",
    "episode_ac_grid_short_circuit.json": "AC Grid Short Circuit",
    "episode_grid_phase_disconnection.json": "Grid Phase Disconnection",
    "episode_grid_disturbance.json": "Grid Disturbance",
    "episode_harmonic_distortion.json": "Harmonic Distortion",
    "episode_dc_bus_voltage_abnormality.json": "DC Bus Voltage Abnormality",
    "episode_dc_bus_short_circuit.json": "DC Bus Short Circuit",
    "episode_igbt_driver_fault.json": "IGBT / Driver Fault",
}


def test_live_serves_the_expected_model():
    """Fails loudly if the API silently fell back to the rules model."""
    r = httpx.get(f"{BASE_URL}/api/health", timeout=10)
    assert r.json()["model_backend"] == EXPECTED_BACKEND


@pytest.mark.skipif(EXPECTED_BACKEND != "cnn", reason="expectations are for the CNN")
@pytest.mark.parametrize("filename, category", sorted(REAL_SAMPLES.items()))
def test_live_cnn_classifies_each_real_sample(filename, category):
    sample = REAL / filename
    r = httpx.post(
        f"{BASE_URL}/api/predict",
        files={"file": (sample.name, sample.read_bytes(), "application/json")},
        timeout=60,
    )
    assert r.status_code == 200
    assert r.json()["verdict"]["label"] == category
