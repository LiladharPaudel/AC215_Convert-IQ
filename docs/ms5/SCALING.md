# Scaling on Kubernetes (Milestone 5, Section A)

The backend (`api`) runs on Google Kubernetes Engine and can be scaled to more pods while the app stays online. On December 11, 2026 we scaled it from 1 pod to 3 and back to 1.

What is manual and what is automatic:

| | How it works |
|---|---|
| Number of pods | Manual, with `kubectl scale`. Automatic scaling of pods is not set up |
| Servers (nodes) | Automatic. GKE Autopilot adds machines when new pods need them |
| Deployment | Automatic. A merge into `main` that changes the app deploys it after the CI checks pass ([`cd-gke.yml`](../../.github/workflows/cd-gke.yml)) |

| | |
|---|---|
| Cluster | `convert-iq-gke` (GKE Autopilot), region `us-central1` |
| Namespace | `convert-iq` |
| Deployment | `api` (FastAPI, CNN model and assistant), 1 CPU and 2 GiB memory per pod |
| Files | [`k8s/api.yaml`](../../k8s/api.yaml), [`k8s/frontend.yaml`](../../k8s/frontend.yaml) |

## Commands

Connect to the cluster. This is needed once per computer, with the Google Cloud CLI and the `gke-gcloud-auth-plugin` component installed:

```bash
gcloud container clusters get-credentials convert-iq-gke --region us-central1 --project omega-scope-507518-s3
```

Scale up to 3 pods:

```bash
kubectl scale deployment/api -n convert-iq --replicas=3
```

Watch the new pods start (Ctrl+C to stop):

```bash
kubectl get pods -n convert-iq -l app=api -w
```

List the pod addresses that receive traffic:

```bash
kubectl get endpointslices -n convert-iq -l kubernetes.io/service-name=api
```

Scale back to 1 pod:

```bash
kubectl scale deployment/api -n convert-iq --replicas=1
```

The next deployment sets the number back to the one in `k8s/api.yaml`, which is 1. To change it permanently, change `replicas` in that file through a pull request.

## Result

| Step | Result |
|---|---|
| Before | 1 pod |
| Scale up | 3 pods on 2 nodes; the two new pods were ready after 28 and 106 seconds, with no restarts |
| Service | 3 pod addresses behind the `api` service |
| Traffic | 30 requests to `/api/model`, shared by the 3 pods: 16, 8 and 6 |
| Scale down | 1 pod; `/api/health` OK and the CNN model still served |

The app answered before, during and after scaling. A new pod receives traffic only after its readiness check on `/api/health` passes.

![Terminal output of kubectl get pods: one api pod is already running, and two new api pods become ready after 28 and 106 seconds.](scaling_demo.png)
