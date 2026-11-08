#!/usr/bin/env bash
# curl the live Cloud Run service: health, model card, one prediction on a sample episode.
# Prints everything and saves a copy to docs/ms3/cloud-run-curl.txt (source for cloud-run-curl.png).
#
#   bash mlops/smoke_test.sh                     # URL looked up with gcloud
#   bash mlops/smoke_test.sh https://...run.app  # explicit URL
set -euo pipefail
cd "$(dirname "$0")/.."

URL=${1:-$(gcloud run services describe "${SERVICE:-converter-iq-api}" --region "${REGION:-us-central1}" \
             --project "${PROJECT:-omega-scope-507518-s3}" --format='value(status.url)')}
URL=${URL%/}
SAMPLE=backend/sample_data/episode_phase_c_open.json
OUT=docs/ms3/cloud-run-curl.txt
TMP=mlops/.build/smoke                  # relative paths work for Git Bash and Windows Python alike
mkdir -p docs/ms3 "$TMP"

PY=""
for c in python3 python; do "$c" -c 1 >/dev/null 2>&1 && { PY=$c; break; }; done
pretty() { if [ -n "$PY" ]; then "$PY" -m json.tool; else cat; fi; }

{
  echo "\$ curl -s $URL/api/health"
  curl -sS "$URL/api/health" | pretty
  echo
  echo "\$ curl -s $URL/api/model"
  curl -sS "$URL/api/model" | pretty
  echo
  echo "\$ curl -s -X POST -F file=@$SAMPLE $URL/api/predict   # waveform/cycles omitted below"
  curl -sS -X POST -F "file=@$SAMPLE" "$URL/api/predict" -D "$TMP/headers.txt" -o "$TMP/predict.json"
  grep -i '^x-request-id' "$TMP/headers.txt" || true
  if [ -n "$PY" ]; then
    "$PY" -c '
import json, sys
b = json.load(open(sys.argv[1]))
keep = {k: b[k] for k in ("episode", "verdict", "in_distribution", "inference_ms", "model_version", "model_backend") if k in b}
keep["cycles_returned"] = len(b.get("cycles", []))
print(json.dumps(keep, indent=2))' "$TMP/predict.json"
  else
    head -c 600 "$TMP/predict.json"; echo
  fi
} | tee "$OUT"

echo
echo "saved $OUT"
