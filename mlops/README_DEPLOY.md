# Deploying the ConverterIQ backend to Cloud Run

The serverless deployment files live in `mlops/`; the backend's startup model loader is `backend/app/serving.py`.
The local `docker compose` stack still builds `backend/Dockerfile` and serves the rules backend by default.

| File | What it does |
|---|---|
| `deploy_backend_cloudrun.sh` | One command for the first deploy and every redeploy: fetch model from DVC → stage build context → build + push image → `gcloud run deploy` |
| `Dockerfile.cloudrun` | Cloud Run image: backend deps from `backend/uv.lock`, plus TensorFlow/Keras pinned to `ml/uv.lock` (2.21.0 / 3.15.1), Wenwen's inference modules and the DVC model baked in |
| `cloudbuild.yaml` | Cloud Build recipe used by the script (no local Docker needed) |
| `smoke_test.sh` | Checks health, model card, RAG index and one prediction against the live URL; exits non-zero on any failure or on the wrong backend; saves `docs/ms3/cloud-run-curl.txt` on a pass |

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

## Model backend and Chroma

`backend/app/serving.py` loads the model once at startup. `MODEL_BACKEND=cnn` serves the calibrated CNN
through Wenwen's `inference.py` / `fault_mapping.py`, unchanged; `MODEL_BACKEND=rules` (or unset, as in local
`docker compose`) serves the rule-based model. If the CNN cannot load, the service falls back to rules, logs a
WARNING `model_load` event and reports `model_backend="rules"`, `model_version="rules-v0"` in every response.

The RAG index is baked into the image: at build time the precomputed embeddings
(`backend/rag_data/outputs/embeddings-recursive-split.jsonl`, ~370 KB) are loaded into an embedded Chroma at
`/srv/chroma` (`CHROMADB_PATH`). Without that variable the backend talks to the Chroma server as before. Query
embeddings and answers still come from Vertex AI, so the script grants the runtime service account
`roles/aiplatform.user`; if that grant fails the assistant returns 502 and `/api/predict` is unaffected.

The embeddings file is git-ignored, so a fresh clone does not have it. The deploy script stops before changing
anything in GCP if it is missing (create it with `docker compose run --rm rag-index`) and records its md5 in
`BUILD_INFO.json`, because git does not version it.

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
bash mlops/deploy_backend_cloudrun.sh --skip-build --tag cnn-<sha>   # redeploy an existing image; the tag sets the backend
```

Confirm which model answered: `curl $URL/api/health` returns `model_backend` and `model_version`.

Check it:

```bash
bash mlops/smoke_test.sh                        # looks up the URL, expects the CNN, fails on a fallback to rules
bash mlops/smoke_test.sh --backend rules        # after a --backend rules deploy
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
