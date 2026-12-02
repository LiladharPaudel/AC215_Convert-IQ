#!/usr/bin/env bash
# Create or update the ConverterIQ monitoring in Cloud Monitoring. Safe to re-run.
#
#   bash mlops/setup_monitoring.sh
#
# 1. Log-based metric predict_by_backend (mlops/monitoring/predict_by_backend.yaml): counts /api/predict
#    calls by model_backend, so a silent fallback from the CNN to the rules model shows up as "rules".
# 2. Dashboard "ConverterIQ API" from docs/ms3/monitoring-dashboard.json (created if missing, otherwise
#    updated in place using the live etag).
#
# Needs: gcloud logged in with roles/editor (or logging.configWriter + monitoring.dashboardEditor).
# The project is passed explicitly, so your gcloud default project is not used or changed.
set -euo pipefail
cd "$(dirname "$0")/.."                                  # repo root

PROJECT=${PROJECT:-omega-scope-507518-s3}
METRIC=predict_by_backend
METRIC_CFG=mlops/monitoring/predict_by_backend.yaml
DASH_JSON=docs/ms3/monitoring-dashboard.json

say() { printf '\n\033[1;36m== %s\033[0m\n' "$*"; }
command -v gcloud >/dev/null || { echo "gcloud not found" >&2; exit 1; }
PY=$(command -v python3 || command -v python) || { echo "python not found" >&2; exit 1; }

say "1/2 log-based metric $METRIC (project $PROJECT)"
if gcloud logging metrics describe "$METRIC" --project "$PROJECT" >/dev/null 2>&1; then
  gcloud logging metrics update "$METRIC" --project "$PROJECT" --config-from-file="$METRIC_CFG"
else
  gcloud logging metrics create "$METRIC" --project "$PROJECT" --config-from-file="$METRIC_CFG"
fi

say "2/2 dashboard from $DASH_JSON"
TITLE=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['displayName'])" "$DASH_JSON")
DASH=$(gcloud monitoring dashboards list --project "$PROJECT" \
         --filter="displayName=\"$TITLE\"" --format='value(name)' | head -n 1)
if [ -z "$DASH" ]; then
  gcloud monitoring dashboards create --project "$PROJECT" --config-from-file="$DASH_JSON"
else
  ETAG=$(gcloud monitoring dashboards describe "$DASH" --project "$PROJECT" --format='value(etag)')
  TMP=$(mktemp)
  trap 'rm -f "$TMP"' EXIT
  "$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); d['etag']=sys.argv[2]; json.dump(d, open(sys.argv[3],'w'))" \
    "$DASH_JSON" "$ETAG" "$TMP"
  gcloud monitoring dashboards update "$DASH" --project "$PROJECT" --config-from-file="$TMP"
fi

echo
echo "Dashboard: https://console.cloud.google.com/monitoring/dashboards?project=$PROJECT"
echo "The metric only counts predictions made after it exists: send a few /api/predict calls, wait ~2 min."
