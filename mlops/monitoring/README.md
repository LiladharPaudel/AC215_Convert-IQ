# ConverterIQ API monitoring on GKE

The GKE configuration targets cluster `convert-iq-gke` in `us-central1`, namespace
`convert-iq`, container `api`. Log filters also match `jsonPayload.service="converter-iq-api-gke"`,
set by `K_SERVICE` in the API ConfigMap. Time-series charts use resource labels.
The filters follow new pods across rollouts.

The deploy filter in `.github/workflows/ci.yml` includes `mlops/**`. Coordinate
merges into `main` with the team. The application deployment workflow does
not run the monitoring setup script.

## Preview and apply

Run from the repository root with Python 3, Bash and an authenticated gcloud CLI.
The setup script needs permission to manage log metrics, dashboards and alert
policies. Set `PROJECT` to the target project ID.

```bash
export PROJECT=omega-scope-507518-s3
preview=$(mktemp -d)
python3 mlops/monitoring/gke.py "$PROJECT" "$preview"
gcloud monitoring dashboards create --validate-only --project "$PROJECT" \
  --config-from-file="$preview/dashboard.json"
```

Apply the three GKE metrics, the **ConverterIQ GKE API** dashboard and the
**ConverterIQ GKE API: CNN fallback to rules** alert together.

```bash
bash mlops/setup_monitoring.sh --gke
```

The first run creates an incident-only policy unless `ALERT_CHANNEL` contains a
comma-separated list of full notification channel resource names. An explicit
list replaces the GKE policy's recipients. Subsequent runs with the variable
unset preserve its channels. Supply the team's channels after the test incident
has closed. The Cloud Run backup has separate resources managed by the original
command without flags. Re-run the same target after a partial setup failure.

## Check a rollout

1. Set `BASE_URL` to the deployed web service. Check `/api/health` for
   `model_backend=cnn` and the expected version. Health checks are excluded from
   request logs. Use the sample [prediction request](../../backend/API.md#3-fault-prediction)
   to generate traffic after the metrics exist. Save the response's X-Request-ID.
2. In Logs Explorer, match that ID to the request and prediction events.
   For startup events, replace the request ID filter with the pod name filter
   `resource.labels.pod_name="REPLACE_WITH_POD_NAME"`. Check `model_load` for
   the CNN backend and `ood_load` for the active threshold and temperature.

   ```text
   resource.type="k8s_container"
   resource.labels.cluster_name="convert-iq-gke"
   resource.labels.location="us-central1"
   resource.labels.namespace_name="convert-iq"
   resource.labels.container_name="api"
   jsonPayload.service="converter-iq-api-gke"
   jsonPayload.request_id="REPLACE_WITH_REQUEST_ID"
   ```

3. Check `gke_predict_by_backend` for the CNN prediction and `gke_api_requests`
   for its HTTP status. Check `gke_api_latency_ms` for the pod's request latency
   distribution. The dashboard also shows the count of containers reporting
   uptime during each minute, startup and prediction logs, and error logs.
   During scaling, the container count can include terminating pods.
4. Test the CRITICAL fallback policy in a controlled window with incident-only
   routing. A disposable pod in the same namespace with a container named
   `api` can write the following single synthetic JSON line to stdout.
   Use a distinct pod name and omit the `app=api` label so it receives no
   service traffic. Keep the production Deployment and MODEL_BACKEND intact.

   ```json
   {"service":"converter-iq-api-gke","event":"model_load","backend":"rules","fallback":true,"synthetic":true,"message":"MS5 isolated fallback drill"}
   ```

   Confirm the incident names the test pod, record the time and severity, remove
   the test pod and close the incident. The same policy also matches actual
   predictions with `model_backend=rules`. This drill verifies log routing and
   incident creation. Test delivery to a notification channel separately with
   the intended recipients.

Save the dashboard and incident screenshots with the rollout revision and time
for MS5. Keep notification destinations outside the repository.
