"""Tests for MS4 Vertex model provenance and build validation."""

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SERVING = ROOT / "models/cnn"
EVIDENCE = ROOT / "ml/results/ms4/vertex-fine-leaf-3"
# The pointer is whatever the served metadata says (MS4: vertex-fine-leaf-3; later promotions write a new one).
POINTER = Path(json.loads((SERVING / "metadata.json").read_text())["dvc_pointer"])

FILES = (
    "final_cnn_k5_alpha040.keras",
    "channel_scale.npy",
    "temperature.json",
)


def load_metadata():
    return json.loads(
        (SERVING / "metadata.json").read_text()
    )


@pytest.mark.parametrize("name", FILES)
def test_serving_artifact_integrity(name):
    metadata = load_metadata()["files"][name]
    content = (SERVING / name).read_bytes()

    assert hashlib.md5(content).hexdigest() == metadata["md5"]
    assert hashlib.sha256(content).hexdigest() == metadata["sha256"]
    assert len(content) == metadata["size_bytes"]


def test_model_version_consistency():
    metadata = load_metadata()

    temperature = json.loads(
        (SERVING / "temperature.json").read_text()
    )["temperature"]

    assert temperature > 0
    assert temperature == metadata["temperature"]

    model_hash = metadata["files"][FILES[0]]["md5"]

    expected = f"cnn-k5-a040-T{temperature:.2f}-{model_hash[:8]}"

    assert metadata["model_version"] == expected
    assert metadata["dvc_pointer"] == POINTER.as_posix()
    assert metadata["dvc_directory_md5"] in (
        ROOT / POINTER
    ).read_text()

    compose = (ROOT / "docker-compose.yml").read_text()

    assert f"MODEL_VERSION={expected}" in compose


@pytest.fixture
def build_fixture(tmp_path, monkeypatch):
    """Isolated build inputs; Docker must never be invoked."""

    script = tmp_path / "mlops/build_vertex_cloudrun.sh"
    script.parent.mkdir(parents=True)

    shutil.copy2(
        ROOT / "mlops/build_vertex_cloudrun.sh",
        script,
    )

    serving = tmp_path / "models/cnn"
    shutil.copytree(SERVING, serving)

    package = tmp_path / POINTER.with_suffix("")  # the DVC-tracked folder named by the pointer, not a fixed MS4 name
    package.mkdir(parents=True)

    for name in FILES:
        shutil.copy2(serving / name, package / name)

    shutil.copy2(ROOT / POINTER, tmp_path / POINTER)

    evidence = tmp_path / "ml/results/ms4/vertex-fine-leaf-3"
    evidence.mkdir(parents=True)

    shutil.copy2(
        EVIDENCE / "rag_provenance.json",
        evidence,
    )

    embeddings = (
        tmp_path
        / "backend/rag_data/outputs"
        / "embeddings-recursive-split.jsonl"
    )

    embeddings.parent.mkdir(parents=True)
    embeddings.write_text("invalid test fixture\n")

    # Prevent actual Docker execution even if validation regresses.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()

    docker = bin_dir / "docker"

    docker.write_text(
        '#!/bin/sh\n'
        'echo "UNEXPECTED_DOCKER_CALL" >&2\n'
        'exit 99\n'
    )

    docker.chmod(0o755)

    monkeypatch.setenv(
        "PATH",
        f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
    )

    return tmp_path, script


@pytest.mark.parametrize(
    ("invalid_input", "expected_failure"),
    [
        ("model", "MODEL_CONTENT_MISMATCH"),
        ("temperature", "TEMPERATURE_MISMATCH"),
        ("dvc_hash", "DVC_HASH_MISMATCH"),
        ("rag", "RAG_CHECKSUM_MISMATCH"),
    ],
)
def test_build_rejects_invalid_artifacts(
    build_fixture, invalid_input, expected_failure
):
    root, script = build_fixture

    metadata_path = root / "models/cnn/metadata.json"
    metadata = json.loads(metadata_path.read_text())

    if invalid_input == "model":
        (root / "models/cnn" / FILES[0]).write_bytes(
            b"corrupted model"
        )

    elif invalid_input == "temperature":
        metadata["temperature"] += 1.0

    elif invalid_input == "dvc_hash":
        metadata["dvc_directory_md5"] = "invalid.dir"

    metadata_path.write_text(json.dumps(metadata))

    result = subprocess.run(
        ["bash", str(script), "unit-test"],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode != 0
    assert "AssertionError" in result.stderr
    assert expected_failure in result.stderr
    assert "UNEXPECTED_DOCKER_CALL" not in result.stderr
