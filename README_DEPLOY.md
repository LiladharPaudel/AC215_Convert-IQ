# Backend Deployment (Cloud Run)

This guide deploys the backend API to Google Cloud Run using:

- `backend/Dockerfile`
- `deploy_backend_cloudrun.sh`
- `backend/app/startup_fetch_model.py`

It supports a production-style model delivery flow where model artifacts are fetched from Google Cloud Storage (GCS) at container startup.

---

## 1) Prerequisites

Use a **Bash shell** (WSL, Git Bash, or Linux/macOS terminal).

Install and authenticate Google Cloud CLI:

```bash
gcloud auth login
gcloud auth application-default login
```

Verify your active account/project context:

```bash
gcloud auth list
gcloud config list project
```

---

## 2) One-time model upload to GCS

Upload the model files to a bucket:

```bash
gsutil cp ml/data/processed/final_cnn_k5_alpha040.keras gs://<YOUR_BUCKET>/converteriq/models/
gsutil cp ml/data/processed/channel_scale.npy gs://<YOUR_BUCKET>/converteriq/models/
```

Resulting URIs (example):

- `gs://<YOUR_BUCKET>/converteriq/models/final_cnn_k5_alpha040.keras`
- `gs://<YOUR_BUCKET>/converteriq/models/channel_scale.npy`

---

## 3) IAM for Cloud Run service account

Grant Cloud Run runtime identity read access to model files:

```bash
PROJECT_ID="<YOUR_PROJECT_ID>"
PROJECT_NUMBER=$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')
RUNTIME_SA="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"

# Grant at bucket level (simple)
gcloud storage buckets add-iam-policy-binding gs://<YOUR_BUCKET> \
  --member="serviceAccount:${RUNTIME_SA}" \
  --role="roles/storage.objectViewer"
```

If you deploy with a custom service account, grant the role to that service account instead.

---

## 4) Configure deployment variables

From repo root:

```bash
chmod +x deploy_backend_cloudrun.sh

export PROJECT_ID="<YOUR_PROJECT_ID>"
export REGION="northamerica-northeast2"
export REPOSITORY="cloud-run-source-deploy"
export IMAGE="convert-iq-api"
export SERVICE="convert-iq-api"
export PUBLIC_ACCESS="true"   # set false for IAM-restricted service

export MODEL_GCS_URI="gs://<YOUR_BUCKET>/converteriq/models/final_cnn_k5_alpha040.keras"
export MODEL_SCALE_GCS_URI="gs://<YOUR_BUCKET>/converteriq/models/channel_scale.npy"
```

---

## 5) Deploy

```bash
./deploy_backend_cloudrun.sh
```

The script:

1. Enables required APIs
2. Ensures Artifact Registry exists
3. Builds backend image from `./backend`
4. Deploys to Cloud Run
5. Prints service URL

---

## 6) Verify deployment

Set the URL output by the script:

```bash
SERVICE_URL="https://<YOUR_SERVICE_URL>"
```

Health check:

```bash
curl "$SERVICE_URL/api/health"
```

Expected: JSON with `status: "ok"`.

Prediction check using sample episode:

```bash
curl -X POST "$SERVICE_URL/api/predict" \
  -F "file=@backend/sample_data/episode_healthy.json"
```

RAG status check:

```bash
curl "$SERVICE_URL/api/rag/status"
```

---

## 7) Public vs private access

- Public endpoint: `PUBLIC_ACCESS=true`
- Staff-only / IAM-restricted: `PUBLIC_ACCESS=false`

For private mode, callers need IAM permission (`roles/run.invoker`) on the Cloud Run service.

---

## 8) Redeploy process

Whenever backend code changes:

1. Commit/push changes (optional but recommended)
2. Re-run `./deploy_backend_cloudrun.sh`

Whenever only model files change:

1. Upload new model artifacts to GCS
2. Update `MODEL_GCS_URI` / `MODEL_SCALE_GCS_URI` if path/version changed
3. Re-run deploy script (or update Cloud Run env vars)

---

## 9) Notes on fallback behavior

At startup, `backend/app/startup_fetch_model.py` attempts to download model artifacts from GCS.

- If download succeeds: CNN path is used.
- If download fails: service still starts and classification falls back safely (no hard crash).

This keeps deployment resilient while preserving a production-style model delivery flow.
