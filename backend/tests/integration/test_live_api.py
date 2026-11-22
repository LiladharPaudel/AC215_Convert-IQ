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