#!/usr/bin/env bash
# Compile and submit the Vertex AI Pipeline.
#   bash ml/pipeline/run_pipeline_vertex.sh --epochs 3     # quick end-to-end check (~20 min)
#   bash ml/pipeline/run_pipeline_vertex.sh                # full run
set -euo pipefail
cd "$(dirname "$0")/../.."
BUCKET=gs://omega-scope-507518-s3-convert-iq

echo "== raw data in GCS (preprocess component reads it)"
gcloud storage ls "$BUCKET/vertex/id_mea_2.json" >/dev/null 2>&1 \
  || { [ -f ml/data/id_mea_2.json ] || dvc pull ml/data/id_mea_2.json.dvc; gcloud storage cp ml/data/id_mea_2.json "$BUCKET/vertex/id_mea_2.json"; }

echo "== compile + submit"
uv run --no-project --python 3.11 --with "kfp>=2.7" --with "google-cloud-aiplatform>=1.60" python ml/pipeline/pipeline.py --submit "$@"
