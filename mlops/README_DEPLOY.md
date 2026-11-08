# Deploying the ConverterIQ backend to Cloud Run

Everything for the serverless deployment lives in `mlops/`. Nothing here changes the backend code,
the local `docker compose` stack (which still builds `backend/Dockerfile`) or the ML pipeline.

| File | What it does |
|---|---|
| `deploy_backend_cloudrun.sh` | One command for the first deploy and every redeploy: fetch model from DVC → stage build context → build + push image → `gcloud run deploy` |
| `Dockerfile.cloudrun` | Cloud Run image: backend deps from `backend/uv.lock`, plus TensorFlow/Keras pinned to `ml/uv.lock` (2.21.0 / 3.15.1), Wenwen's inference modules and the DVC model baked in |
| `cloudbuild.yaml` | Cloud Build recipe used by the script (no local Docker needed) |
| `smoke_test.sh` | `curl` health, model card and one prediction against the live URL; saves `docs/ms3/cloud-run-curl.txt` |

| Setting | Value |
|---|---|
| Project / region | `omega-scope-507518-s3` / `us-central1` |
| Image | `us-central1-docker.pkg.dev/omega-scope-507518-s3/convert-iq/backend:<backend>-<git sha>` (+ `:latest`) |
| Service | `converter-iq-api` (public, `--allow-unauthenticated`) |
| Resources | 1 vCPU, 2 GiB, CPU boost on start, concurrency 20, 0–3 instances, port 8080 |
| Env | `MODEL_BACKEND=cnn\|rules`, `MODEL_VERSION`, `GCP_PROJECT`, `GCP_LOCATION` |

## Model: one source of truth

The image never trains and never downloads at startup. At **build time** the script runs

```bash
dvc pull ml/data/processed/final_cnn_k5_alpha040.keras ml/data/processed/channel_scale.npy
```

and checks both files against the md5s in `dvc.lock` before copying them into the image (with
`ml/results/ms3/calibration_logits/temperature.json` and `ml/modeling/{inference.py,fault_mapping.py,fault_mapping.json}`).
If `dvc` is not installed it copies the *same* content-addressed objects from the DVC remote
(`gs://omega-scope-507518-s3-convert-iq/dvc/files/md5/<hash>`) and verifies them the same way.
`BUILD_INFO.json` in the image records the git commit, model md5 and build time.

To ship a retrained model: `dvc repro train` (or promote a Vertex run), commit `dvc.lock`, `dvc push`, then redeploy.

## Chroma / RAG

The RAG knowledge base is small (one collection, ~370 KB of precomputed embeddings in
`backend/rag_data/outputs/`), and those files are copied into the image. The current backend talks to
a Chroma *server*, which Cloud Run does not have, so on Cloud Run `/api/rag/status` reports
`available: false` and the UI hides the assistant; `/api/predict` is unaffected. Plan for MS3: load the
baked embeddings into an embedded Chroma (`PersistentClient`) at build time; that needs a small switch in
`backend/app/rag/vectordb.py` and the runtime service account needs `roles/aiplatform.user` for Gemini.

## Commands

Once per machine:

```bash
gcloud auth login
gcloud auth application-default login          # used by dvc pull
gcloud config set project omega-scope-507518-s3
uv tool install "dvc[gs]" --python 3.11         # optional; the script falls back to gcloud storage
```

Deploy / redeploy (from the repo root, Git Bash on Windows):

```bash
bash mlops/deploy_backend_cloudrun.sh --backend rules   # fastest path to a live URL (no TensorFlow, no model)
bash mlops/deploy_backend_cloudrun.sh                   # CNN-backed image (default)
bash mlops/deploy_backend_cloudrun.sh --local           # build with local Docker Desktop instead of Cloud Build
bash mlops/deploy_backend_cloudrun.sh --skip-build --tag cnn-<sha>   # redeploy an existing image, env change only
```

Until the backend's startup loader (`MODEL_BACKEND` switch) is merged, a `cnn` image still answers with
the rule-based model; the script detects this and keeps `MODEL_VERSION=rules-v0` so the API never claims
a model it is not running.

Check it:

```bash
bash mlops/smoke_test.sh                        # looks up the URL, writes docs/ms3/cloud-run-curl.txt
gcloud run services describe converter-iq-api --region us-central1 --format='value(status.url)'
gcloud run revisions list --service converter-iq-api --region us-central1
```

Roll back to a previous revision:

```bash
gcloud run services update-traffic converter-iq-api --region us-central1 --to-revisions <REVISION>=100
```

Logs (structured events from `backend/app/observability.py` land in Cloud Logging as `jsonPayload`):

```bash
gcloud logging read 'resource.type="cloud_run_revision" AND resource.labels.service_name="converter-iq-api" AND jsonPayload.event="predict"' --limit 5
```
