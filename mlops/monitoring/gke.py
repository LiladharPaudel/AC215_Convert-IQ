"""Render the Convert-IQ GKE monitoring resources for setup_monitoring.sh."""
import argparse
import json
from pathlib import Path

# The API deployment in k8s/api.yaml uses one container named api per pod.
RESOURCE_SCOPE = (
    'resource.type="k8s_container" AND resource.labels.cluster_name="convert-iq-gke" '
    'AND resource.labels.location="us-central1" AND resource.labels.namespace_name="convert-iq" '
    'AND resource.labels.container_name="api"'
)
# Cloud Monitoring time series only have resource and metric labels.
# Apply the service field when selecting log entries, before aggregation.
LOG_SCOPE = f'{RESOURCE_SCOPE} AND jsonPayload.service="converter-iq-api-gke"'
PREDICTIONS = "gke_predict_by_backend"
REQUESTS = "gke_api_requests"
LATENCY = "gke_api_latency_ms"


def counter(event, field, description):
    return {
        "description": description,
        "filter": f'{LOG_SCOPE} AND jsonPayload.event="{event}" AND jsonPayload.{field}:*',
        "labelExtractors": {field: f"EXTRACT(jsonPayload.{field})"},
        "metricDescriptor": {
            "metricKind": "DELTA", "valueType": "INT64", "unit": "1",
            "labels": [{"key": field, "valueType": "STRING", "description": description}],
        },
    }


def latency():
    return {
        "description": "API request duration in milliseconds, excluding health checks",
        "filter": f'{LOG_SCOPE} AND jsonPayload.event="request" AND jsonPayload.latency_ms:*',
        "metricDescriptor": {"metricKind": "DELTA", "valueType": "DISTRIBUTION", "unit": "ms"},
        "valueExtractor": "EXTRACT(jsonPayload.latency_ms)",
        "bucketOptions": {
            "exponentialBuckets": {"numFiniteBuckets": 48, "growthFactor": 1.4, "scale": 0.1}
        },
    }


def fallback_policy():
    # Reuse the existing policy's incident lifecycle and the API's structured events.
    policy = json.loads(Path(__file__).with_name("fallback_alert_policy.json").read_text())
    policy["displayName"] = "ConverterIQ GKE API: CNN fallback to rules"
    policy["severity"] = "CRITICAL"
    policy["documentation"]["content"] = (
        "The API started in fallback mode or served a rules prediction. "
        "Check the affected pod in convert-iq, its model_load error, and /api/health. "
        "Verify MODEL_BACKEND, the image digest and CNN artifacts before the next rollout."
    )
    condition = policy["conditions"][0]["conditionMatchedLog"]
    condition["filter"] = (
        f'{LOG_SCOPE} AND ((jsonPayload.event="model_load" AND jsonPayload.fallback=true) '
        'OR (jsonPayload.event="predict" AND jsonPayload.model_backend="rules"))'
    )
    condition["labelExtractors"] = {"pod": "EXTRACT(resource.labels.pod_name)"}
    return policy


def series(metric, aligner, legend, reducer=None, group=None):
    aggregation = {"alignmentPeriod": "60s", "perSeriesAligner": aligner}
    if reducer:
        aggregation["crossSeriesReducer"] = reducer
    if group:
        aggregation["groupByFields"] = ["metric.label." + group]
    query = {"filter": f'metric.type="{metric}" AND {RESOURCE_SCOPE}', "aggregation": aggregation}
    return {
        "timeSeriesQuery": {"timeSeriesFilter": query},
        "legendTemplate": legend,
        "plotType": "STACKED_BAR" if group else "LINE",
    }


def chart(title, *datasets):
    return {"title": title, "xyChart": {"dataSets": list(datasets), "yAxis": {"scale": "LINEAR"}}}


def dashboard(project):
    logs = "logging.googleapis.com/user/"
    widgets = [
        chart("Predictions per minute by backend",
              series(logs + PREDICTIONS, "ALIGN_SUM", "${metric.labels.model_backend}",
                     "REDUCE_SUM", "model_backend")),
        chart("API requests per minute by HTTP status",
              series(logs + REQUESTS, "ALIGN_SUM", "${metric.labels.status}", "REDUCE_SUM", "status")),
        chart("Request latency by pod (ms)",
              series(logs + LATENCY, "ALIGN_PERCENTILE_50", "p50 ${resource.labels.pod_name}"),
              series(logs + LATENCY, "ALIGN_PERCENTILE_95", "p95 ${resource.labels.pod_name}")),
        chart("API containers reporting uptime per minute",
              series("kubernetes.io/container/uptime", "ALIGN_MAX", "containers", "REDUCE_COUNT")),
    ]
    tiles = [{"xPos": i % 2 * 6, "yPos": i // 2 * 4, "width": 6, "height": 4, "widget": widget}
             for i, widget in enumerate(widgets)]
    for row, (title, condition) in enumerate([
        ("Model loading, OOD and predictions", 'jsonPayload.event=("model_load" OR "ood_load" OR "predict")'),
        ("API errors", 'severity>=ERROR OR jsonPayload.status>=500'),
    ]):
        panel = {"filter": f"{LOG_SCOPE} AND ({condition})", "resourceNames": [f"projects/{project}"]}
        tiles.append({"xPos": 0, "yPos": 8 + 4 * row, "width": 12, "height": 4,
                      "widget": {"title": title, "logsPanel": panel}})
    return {"displayName": "ConverterIQ GKE API", "mosaicLayout": {"columns": 12, "tiles": tiles}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    resources = {
        PREDICTIONS: counter("predict", "model_backend", "GKE predictions served by cnn or rules"),
        REQUESTS: counter("request", "status", "GKE API requests by HTTP response status"),
        LATENCY: latency(),
        "dashboard": dashboard(args.project),
        "policy": fallback_policy(),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for name, config in resources.items():
        (args.output / f"{name}.json").write_text(json.dumps(config, indent=2) + "\n")
