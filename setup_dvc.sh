#!/usr/bin/env bash
# One-time DVC setup for ConverterIQ. Run from the repo root on the milestone3 branch.
#   bash setup_dvc.sh gs://<bucket-name>
set -euo pipefail
BUCKET="${1:?usage: bash setup_dvc.sh gs://bucket-name}"
cd "$(dirname "$0")"

command -v dvc >/dev/null || { echo "dvc not found. Install: uv tool install 'dvc[gs]' --python 3.11"; exit 1; }
[ -f ml/data/id_mea_2.json ] || { echo "ml/data/id_mea_2.json missing; copy the raw file there first"; exit 1; }

echo "== 1. init"
[ -d .dvc ] || dvc init
dvc config core.autostage true

echo "== 2. remote"
gcloud storage buckets describe "$BUCKET" >/dev/null 2>&1 || gcloud storage buckets create "$BUCKET" --location=us-central1 --uniform-bucket-level-access
dvc remote add -d --force gcs "$BUCKET/dvc"

echo "== 3. stop tracking the model blobs in git (DVC takes over)"
git rm --cached -q ml/data/processed/final_cnn_k5_alpha040.keras ml/data/processed/channel_scale.npy 2>/dev/null || true

echo "== 4. track the raw dataset"
dvc add ml/data/id_mea_2.json

echo "== 5. register pipeline outputs without re-running (they already exist)"
dvc commit -f

echo "== 6. push everything to the remote"
dvc push

echo "== 7. summary"
dvc status -c || true
echo
echo "Now: git add -A && git commit -m 'Add DVC: GCS remote, raw data, pipeline stages, model artifact' && git push"
