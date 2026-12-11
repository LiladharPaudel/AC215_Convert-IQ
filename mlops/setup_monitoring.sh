#!/usr/bin/env bash
# Create or update the ConverterIQ monitoring in Cloud Monitoring. Safe to re-run.
#
#   bash mlops/setup_monitoring.sh
#   ALERT_CHANNEL=projects/<project>/notificationChannels/<id> bash mlops/setup_monitoring.sh
#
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
# monitoring.alertPolicyEditor), and the gcloud alpha component for alert policies.
# The project is passed explicitly, so your gcloud default project is not used or changed.
set -euo pipefail
cd "$(dirname "$0")/.."                                  # repo root

PROJECT=${PROJECT:-omega-scope-507518-s3}
METRIC=predict_by_backend
METRIC_CFG=mlops/monitoring/predict_by_backend.yaml
DASH_JSON=docs/ms3/monitoring-dashboard.json
POLICY_JSON=mlops/monitoring/fallback_alert_policy.json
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

say "1/3 log-based metric $METRIC (project $PROJECT)"
if gcloud logging metrics describe "$METRIC" --project "$PROJECT" >/dev/null 2>&1; then
  gcloud logging metrics update "$METRIC" --project "$PROJECT" --config-from-file="$METRIC_CFG"
else
  gcloud logging metrics create "$METRIC" --project "$PROJECT" --config-from-file="$METRIC_CFG"
fi

say "2/3 dashboard from $DASH_JSON"
TITLE=$(pyrun -c "import json,sys; print(json.load(open(sys.argv[1]))['displayName'])" "$DASH_JSON")
DASH=$(gcloud monitoring dashboards list --project "$PROJECT" \
         --filter="displayName=\"$TITLE\"" --format='value(name)' | head -n 1)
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
POLICY=$(gcloud alpha monitoring policies list --project "$PROJECT" \
           --filter="displayName=\"$PTITLE\"" --format='value(name)' | head -n 1)
CHANNELS=$ALERT_CHANNEL
if [ -z "$CHANNELS" ] && [ -n "$POLICY" ]; then           # keep the channels already on the policy
  CHANNELS=$(gcloud alpha monitoring policies describe "$POLICY" --project "$PROJECT" \
               --format='value(notificationChannels.list(separator=","))')
fi
pyrun -c "import json,sys; p=json.load(open(sys.argv[1])); p['notificationChannels']=[c for c in sys.argv[2].split(',') if c]; json.dump(p, open(sys.argv[3],'w'))" \
  "$POLICY_JSON" "$CHANNELS" "$TMPD/policy.json"
if [ -z "$POLICY" ]; then
  gcloud alpha monitoring policies create --project "$PROJECT" --policy-from-file="$TMPD/policy.json"
else
  gcloud alpha monitoring policies update "$POLICY" --project "$PROJECT" --policy-from-file="$TMPD/policy.json"
fi
[ -n "$CHANNELS" ] || echo "Note: no notification channel set. Set ALERT_CHANNEL to get emails (see mlops/README_DEPLOY.md)."

echo
echo "Dashboard: https://console.cloud.google.com/monitoring/dashboards?project=$PROJECT"
echo "Alerts:    https://console.cloud.google.com/monitoring/alerting?project=$PROJECT"
echo "The metric only counts predictions made after it exists: send a few /api/predict calls, wait ~2 min."
