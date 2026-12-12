#!/usr/bin/env bash
# Build the image of the verified Vertex CNN named in models/cnn/metadata.json.
# This script does NOT push images or deploy to Cloud Run.

set -euo pipefail
cd "$(dirname "$0")/.."

PROJECT=omega-scope-507518-s3
REGION=us-central1
IMAGE="$REGION-docker.pkg.dev/$PROJECT/convert-iq/backend"
TAG="${1:?Usage: build_vertex_cloudrun.sh IMAGE_TAG}"

mkdir -p mlops/.build
CTX=$(mktemp -d "$PWD/mlops/.build/vertex-ms4.XXXXXX")

python3 -I - "$CTX" "$TAG" <<'PY'
import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ctx = Path(sys.argv[1])
tag = sys.argv[2]

serving = Path("models/cnn")
evidence = Path("ml/results/ms4/vertex-fine-leaf-3")

meta = json.loads(
    (serving / "metadata.json").read_text()
)

rag = json.loads(
    (evidence / "rag_provenance.json").read_text()
)

pointer = Path(meta["dvc_pointer"])
package = pointer.with_suffix("")  # the folder DVC pulls next to its pointer
match = re.search(
    r"(?m)^\s*-\s+md5:\s+(\S+)",
    pointer.read_text()
)

assert match
assert match.group(1) == meta["dvc_directory_md5"], "DVC_HASH_MISMATCH"

names = [
    "final_cnn_k5_alpha040.keras",
    "channel_scale.npy",
    "temperature.json",
]

# Verify DVC package and Git-tracked serving copy.
for name in names:
    content = (serving / name).read_bytes()
    assert content == (package / name).read_bytes(), "MODEL_CONTENT_MISMATCH"
    assert hashlib.md5(content).hexdigest() == (
        meta["files"][name]["md5"]
    )
    assert hashlib.sha256(content).hexdigest() == (
        meta["files"][name]["sha256"]
    )

t = json.loads(
    (serving / "temperature.json").read_text()
)["temperature"]

assert t == meta["temperature"], "TEMPERATURE_MISMATCH"

model_md5 = meta["files"][names[0]]["md5"]
version = f"cnn-k5-a040-T{t:.2f}-{model_md5[:8]}"

assert version == meta["model_version"]

# Verify the recovered RAG artifact.
embeddings = Path(
    "backend/rag_data/outputs/"
    "embeddings-recursive-split.jsonl"
)

content = embeddings.read_bytes()
rag_md5 = hashlib.md5(content).hexdigest()

assert rag_md5 == rag["embeddings_md5"], "RAG_CHECKSUM_MISMATCH"
assert hashlib.sha256(content).hexdigest() == (
    rag["embeddings_sha256"]
)
assert rag["embedding_model"] == "gemini-embedding-001"
assert rag["embedding_dim"] == 768
assert rag["chunks"] == 21

records = [
    json.loads(line)
    for line in content.splitlines()
    if line.strip()
]

assert len(records) == 21
assert all(len(r["embedding"]) == 768 for r in records)

print("MODEL AND RAG VERIFICATION PASSED")

# Stage only the files required by Dockerfile.cloudrun.
for folder in ["backend", "ml_modeling", "model"]:
    (ctx / folder).mkdir(parents=True, exist_ok=True)

for name in ["pyproject.toml", "uv.lock"]:
    shutil.copy2(Path("backend") / name, ctx / "backend")

for name in ["app", "sample_data"]:
    shutil.copytree(
        Path("backend") / name,
        ctx / "backend" / name,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

rag_dir = ctx / "backend/rag_data"
shutil.copytree(
    "backend/rag_data/input-datasets",
    rag_dir / "input-datasets",
)

(rag_dir / "outputs").mkdir(parents=True)
shutil.copy2(embeddings, rag_dir / "outputs")

for name in [
    "inference.py",
    "fault_mapping.py",
    "fault_mapping.json",
]:
    shutil.copy2(
        Path("ml/modeling") / name,
        ctx / "ml_modeling",
    )

for name in names + ["metadata.json"]:
    shutil.copy2(serving / name, ctx / "model")

# Optional OOD threshold; the API checks its model_md5 and turns the OOD check off if it does not match.
if (serving / "ood_threshold.json").is_file():
    shutil.copy2(serving / "ood_threshold.json", ctx / "model")

shutil.copy2(
    "mlops/Dockerfile.cloudrun",
    ctx / "Dockerfile",
)

git_sha = subprocess.check_output(
    ["git", "rev-parse", "HEAD"], text=True
).strip()

dirty = bool(subprocess.check_output(
    ["git", "status", "--porcelain"], text=True
).strip())

info = {
    "git_commit": git_sha,
    "git_worktree_dirty": dirty,
    "image_tag": tag,
    "backend": "cnn",
    "model_version": version,
    "model_md5": model_md5,
    "temperature": t,
    "dvc_directory_md5": meta["dvc_directory_md5"],
    "rag_embeddings_md5": rag_md5,
    "embedding_model": rag["embedding_model"],
    "embedding_dim": rag["embedding_dim"],
    "rag_chunks": len(records),
    "built_at": datetime.now(timezone.utc).isoformat(),
}

(ctx / "BUILD_INFO.json").write_text(
    json.dumps(info, indent=2) + "\n"
)

print(json.dumps(info, indent=2))
print("Build context:", ctx)
PY

echo "Building $IMAGE:$TAG"

docker build \
  --platform linux/amd64 \
  --build-arg WITH_CNN=1 \
  -t "$IMAGE:$TAG" \
  "$CTX"

echo "BUILD COMPLETED"
echo "Image: $IMAGE:$TAG"

docker image inspect "$IMAGE:$TAG" \
  --format '{{.Os}}/{{.Architecture}} {{.Id}}'
