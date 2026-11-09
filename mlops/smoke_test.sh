#!/usr/bin/env bash
# Check the live Cloud Run service: health, model card, one prediction, RAG index. Exits non-zero if
# any check fails, including a CNN deploy that silently fell back to rules. On a pass, saves the output
# to docs/ms3/cloud-run-curl.txt (source for cloud-run-curl.png); a failed run leaves that file alone.
#
#   bash mlops/smoke_test.sh                                   # URL looked up with gcloud, expects the CNN
#   bash mlops/smoke_test.sh --backend rules                   # expects the rules backend
#   bash mlops/smoke_test.sh https://...run.app --backend cnn  # explicit URL
set -euo pipefail
cd "$(dirname "$0")/.."

EXPECT=cnn
URL=""
while [ $# -gt 0 ]; do
  case "$1" in
    --backend) EXPECT="$2"; shift 2;;
    -h|--help) sed -n '2,8p' "$0"; exit 0;;
    -*)        echo "unknown arg: $1" >&2; exit 2;;
    *)         URL="$1"; shift;;
  esac
done
case "$EXPECT" in cnn|rules) ;; *) echo "--backend must be cnn or rules" >&2; exit 2;; esac

[ -n "$URL" ] || URL=$(gcloud run services describe "${SERVICE:-converter-iq-api}" --region "${REGION:-us-central1}" \
                         --project "${PROJECT:-omega-scope-507518-s3}" --format='value(status.url)')
URL=${URL%/}
SAMPLE=backend/sample_data/episode_phase_c_open.json
OUT=${OUT:-docs/ms3/cloud-run-curl.txt}
TMP=mlops/.build/smoke                  # relative paths work for Git Bash and Windows Python alike
mkdir -p "$(dirname "$OUT")" "$TMP"

PY=""
# Git Bash often has no python on PATH; the one gcloud uses (CLOUDSDK_PYTHON) is fine too.
for c in python3 python "${CLOUDSDK_PYTHON:-}"; do [ -n "$c" ] && "$c" -c 1 >/dev/null 2>&1 && { PY=$c; break; }; done
[ -n "$PY" ] || { echo "python is required to check the responses" >&2; exit 2; }

# http <output file> <curl args...>: prints the status code. 300 s matches the service timeout (cold start).
http() { local f=$1; shift; curl -sS --max-time 300 -o "$f" -w '%{http_code}' "$@"; }
pretty() { "$PY" -m json.tool "$1" 2>/dev/null || cat "$1"; }

{
  echo "\$ curl -s $URL/api/health"
  health_code=$(http "$TMP/health.json" "$URL/api/health")
  pretty "$TMP/health.json"
  echo
  echo "\$ curl -s $URL/api/model"
  model_code=$(http "$TMP/model.json" "$URL/api/model")
  pretty "$TMP/model.json"
  echo
  echo "\$ curl -s $URL/api/rag/status"
  rag_code=$(http "$TMP/rag.json" "$URL/api/rag/status")
  pretty "$TMP/rag.json"
  echo
  echo "\$ curl -s -X POST -F file=@$SAMPLE $URL/api/predict   # waveform/cycles omitted below"
  predict_code=$(http "$TMP/predict.json" -X POST -F "file=@$SAMPLE" -D "$TMP/headers.txt" "$URL/api/predict")
  grep -i '^x-request-id' "$TMP/headers.txt" || true
  "$PY" -c '
import json, sys

expect, tmp = sys.argv[1:3]
codes = dict(zip(("health", "model", "rag", "predict"), sys.argv[3:7]))


def load(name):
    try:
        with open(f"{tmp}/{name}.json", encoding="utf-8") as f:
            return json.load(f)
    except ValueError:
        return {}


health, model, rag, predict = (load(n) for n in ("health", "model", "rag", "predict"))
keep = {k: predict[k] for k in ("episode", "verdict", "in_distribution", "inference_ms", "model_version", "model_backend") if k in predict}
keep["cycles_returned"] = len(predict.get("cycles", []))
print(json.dumps(keep, indent=2))
print()
print(f"checks (expected backend: {expect})")

fails = 0


def check(ok, what):
    global fails
    fails += not ok
    print(("PASS  " if ok else "FAIL  ") + what)


for name, code in codes.items():
    check(code == "200", f"{name} returned HTTP {code}")
check(health.get("status") == "ok", "health status is ok")
served_by = health.get("model_backend")
check(served_by == expect, f"health model_backend is {served_by}")
check(model.get("backend") == expect, "model card backend matches")
check(predict.get("model_backend") == expect, "predict model_backend matches")
version = str(predict.get("model_version", ""))
check(version.startswith(expect), f"predict model_version is {version}")
verdict = predict.get("verdict", {})
label = verdict.get("label")
check(label in model.get("classes", []), f"verdict label is a known class: {label}")
check(0 < verdict.get("confidence", 0) <= 1, "verdict confidence is in (0, 1]")
n_cycles = predict.get("episode", {}).get("n_cycles", 0)
check(n_cycles > 0 and len(predict.get("cycles", [])) == n_cycles, f"one result per cycle ({n_cycles})")
chunks = rag.get("chunks", 0)
check(rag.get("available") is True and chunks > 0, f"RAG index loaded ({chunks} chunks)")
sys.exit(1 if fails else 0)
' "$EXPECT" "$TMP" "$health_code" "$model_code" "$rag_code" "$predict_code"
} | tee "$TMP/report.txt"

cp "$TMP/report.txt" "$OUT"
echo
echo "all checks passed; saved $OUT"
