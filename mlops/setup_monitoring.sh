#!/usr/bin/env bash
# Create or update the ConverterIQ monitoring in Cloud Monitoring. Safe to re-run.
#
#   bash mlops/setup_monitoring.sh --gke   # MS5, see mlops/monitoring/README.md
#   bash mlops/setup_monitoring.sh         # Cloud Run backup
#   ALERT_CHANNEL=projects/<project>/notificationChannels/<id> bash mlops/setup_monitoring.sh
#
# Cloud Run defaults:
# 1. Log-based metric predict_by_backend (mlops/monitoring/predict_by_backend.yaml): counts /api/predict
#    calls by model_backend, so a silent fallback from the CNN to the rules model shows up as "rules".
# 2. Dashboard "ConverterIQ API" from docs/ms3/monitoring-dashboard.json (created if missing, otherwise
#    updated in place using the live etag).
# 3. Alert policy "ConverterIQ API: CNN fallback to rules" (mlops/monitoring/fallback_alert_policy.json):
#    fires when a container starts on the rules fallback (model_load, fallback=true) or a prediction is
#    served by rules. ALERT_CHANNEL (optional) is the notification channel to notify; it is kept out of
#    the repo. Without it, an existing policy keeps its channels and a new one is created without any
#    (incidents still appear in the Cloud Monitoring console).
#
# Needs: gcloud logged in with roles/editor (or logging.configWriter + monitoring.dashboardEditor +
# monitoring.alertPolicyEditor).
# The project is passed explicitly, so your gcloud default project is not used or changed.
set -euo pipefail
cd "$(dirname "$0")/.."                                  # repo root

PROJECT=${PROJECT:-omega-scope-507518-s3}
ALERT_CHANNEL=${ALERT_CHANNEL:-}

say() { printf '\n\033[1;36m== %s\033[0m\n' "$*"; }
command -v gcloud >/dev/null || { echo "gcloud not found" >&2; exit 1; }
if   command -v python3 >/dev/null; then PY=(python3)
elif command -v python  >/dev/null; then PY=(python)
elif command -v py      >/dev/null; then PY=(py -3)
elif command -v uv      >/dev/null; then PY=(uv run --no-project python)
else echo "python not found (tried python3, python, py, uv)" >&2; exit 1; fi

# On Windows, gcloud and Python print CRLF line endings. Strip \r so captured names and titles compare correctly.
gcloud() { command gcloud "$@" | tr -d '\r'; }
pyrun()  { "${PY[@]}" "$@" | tr -d '\r'; }

TMPD=$(mktemp -d)
trap 'rm -rf "$TMPD"' EXIT

case "$*" in
  --gke)
    pyrun mlops/monitoring/gke.py "$PROJECT" "$TMPD/gke"
    METRICS=("$TMPD"/gke/gke_*.json)
    DASH_JSON="$TMPD/gke/dashboard.json"
    POLICY_JSON="$TMPD/gke/policy.json"
    ;;
  "")
    METRICS=(mlops/monitoring/predict_by_backend.yaml)
    DASH_JSON=docs/ms3/monitoring-dashboard.json
    POLICY_JSON=mlops/monitoring/fallback_alert_policy.json
    ;;
  *) echo "Usage: bash mlops/setup_monitoring.sh [--gke]" >&2; exit 2 ;;
esac

say "1/3 log-based metrics (project $PROJECT)"
EXISTING=$(gcloud logging metrics list --project "$PROJECT" --format='value(name)')
for config in "${METRICS[@]}"; do
  metric=$(basename "$config")
  metric=${metric%.*}
  action=create
  if grep -Fxq "$metric" <<< "$EXISTING"; then
    action=update
  fi
  gcloud logging metrics "$action" "$metric" --project "$PROJECT" --config-from-file="$config"
done

say "2/3 dashboard from $DASH_JSON"
TITLE=$(pyrun -c "import json,sys; print(json.load(open(sys.argv[1]))['displayName'])" "$DASH_JSON")
DASH=$(gcloud monitoring dashboards list --project "$PROJECT" \
         --filter="displayName=\"$TITLE\"" --format='value(name)')
if [[ "$DASH" == *$'\n'* ]]; then
  echo "More than one dashboard named $TITLE; check the duplicates." >&2
  exit 1
fi
if [ -z "$DASH" ]; then
  gcloud monitoring dashboards create --project "$PROJECT" --config-from-file="$DASH_JSON"
else
  ETAG=$(gcloud monitoring dashboards describe "$DASH" --project "$PROJECT" --format='value(etag)')
  pyrun -c "import json,sys; d=json.load(open(sys.argv[1])); d['etag']=sys.argv[2]; json.dump(d, open(sys.argv[3],'w'))" \
    "$DASH_JSON" "$ETAG" "$TMPD/dashboard.json"
  gcloud monitoring dashboards update "$DASH" --project "$PROJECT" --config-from-file="$TMPD/dashboard.json"
fi

say "3/3 alert policy from $POLICY_JSON"
PTITLE=$(pyrun -c "import json,sys; print(json.load(open(sys.argv[1]))['displayName'])" "$POLICY_JSON")
POLICY=$(gcloud monitoring policies list --project "$PROJECT" \
           --filter="displayName=\"$PTITLE\"" --format='value(name)')
if [[ "$POLICY" == *$'\n'* ]]; then
  echo "More than one policy named $PTITLE; check the duplicates." >&2
  exit 1
fi
CHANNELS=$ALERT_CHANNEL
if [ -z "$CHANNELS" ] && [ -n "$POLICY" ]; then           # keep the channels already on the policy
  CHANNELS=$(gcloud monitoring policies describe "$POLICY" --project "$PROJECT" \
               --format='value(notificationChannels.list(separator=","))')
fi
pyrun -c "import json,sys; p=json.load(open(sys.argv[1])); p['notificationChannels']=[c for c in sys.argv[2].split(',') if c]; json.dump(p, open(sys.argv[3],'w'))" \
  "$POLICY_JSON" "$CHANNELS" "$TMPD/policy.json"
if [ -z "$POLICY" ]; then
  gcloud monitoring policies create --project "$PROJECT" --policy-from-file="$TMPD/policy.json"
else
  gcloud monitoring policies update "$POLICY" --project "$PROJECT" --policy-from-file="$TMPD/policy.json"
fi
[ -n "$CHANNELS" ] || echo "Note: no notification channel set. Set ALERT_CHANNEL to enable notifications (see mlops/monitoring/README.md)."

echo
echo "Dashboard: https://console.cloud.google.com/monitoring/dashboards?project=$PROJECT"
echo "Alerts:    https://console.cloud.google.com/monitoring/alerting?project=$PROJECT"
echo "The metric only counts predictions made after it exists: send a few /api/predict calls, wait ~2 min."
