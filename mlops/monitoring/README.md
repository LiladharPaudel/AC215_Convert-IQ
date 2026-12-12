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

## Test the fallback alert

The **ConverterIQ GKE API: CNN fallback to rules** policy opens a CRITICAL
incident for either a `model_load` event with `fallback=true` or a `predict`
event with `model_backend="rules"`. It limits notifications to one every five
minutes and has a 30-minute auto-close setting.

The drill below writes **one real Cloud Logging entry** and can open a real
incident. Use a test environment or an agreed incident-only window. The team
attached three email channels after the MS5 drill. Repeating the drill on
the shared policy can now notify the team. Check the policy and recipients
before testing. Leave the live deployment and Cloud Run backup unchanged.

With `PROJECT` set as above, the following command reproduces the MS5 event.
The pod name is a synthetic resource label. No pod is created.

```bash
gcloud logging write ms5-c6-alert-test \
  '{"service":"converter-iq-api-gke","event":"model_load","backend":"rules","fallback":true,"synthetic":true,"message":"MS5 C6 synthetic fallback alert test - no production impact"}' \
  --project="${PROJECT:?Set PROJECT first}" \
  --payload-type=json --severity=INFO \
  --monitored-resource-type=k8s_container \
  --monitored-resource-labels="project_id=$PROJECT,location=us-central1,cluster_name=convert-iq-gke,namespace_name=convert-iq,pod_name=ms5-c6-alert-test,container_name=api"
```

In **Monitoring → Alerting**, open the GKE policy. Match the log and incident
by the `ms5-c6-alert-test` label and timestamp. Verify that the alert is CRITICAL
even though the log level is INFO. Check the live `/api/health` endpoint for
`model_backend=cnn`. Let the incident close without sending more events.
Use **Show closed alerts** to confirm the close time.

## MS5 verification · December 12, 2026

| Evidence | Observed result |
| --- | --- |
| [Three sample predictions](../../docs/ms5/monitoring/predictions.png) | The CNN correctly classified healthy operation, grid phase disconnection and harmonic distortion. All three returned Energy OOD results with threshold `-10.154226`. None triggered an episode flag. |
| [GKE dashboard](../../docs/ms5/monitoring/dashboard.png) | Three CNN predictions, three HTTP 200 responses and three prediction logs matched the sample requests. Both latency percentiles appeared, and one API container reported uptime. This small sample verifies data collection only. |
| [Open incident](../../docs/ms5/monitoring/alert-open.png) | The synthetic `model_load` event opened a CRITICAL incident at 13:34:37 EST. A subsequent health check returned `ok` with the CNN still serving. |
| [Closed incident](../../docs/ms5/monitoring/alert-closed.png) | The incident closed automatically at 14:09:42 EST, 35 minutes and 5 seconds after opening. |

The GKE policy had no notification channels during the drill. After closure,
we verified that it used the same three email channels as the Cloud Run policy
and that both policies retained all three channels. The drill tested log
matching and incident handling. It did not exercise a real CNN failure, the
separate rules-prediction trigger or email delivery.
