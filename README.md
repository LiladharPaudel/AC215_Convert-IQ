# ConverterIQ

**Group:** Convert-IQ  ·  **Team:** Ching Chiu, Wenwen Yi, Liladhar Paudel  ·  **Course:** AC215 Fall 2026


AI-powered fault diagnosis for grid-connected power converters.
An engineer uploads a recorded episode of three-phase current (or, later, a
photo of the scope) and gets back a diagnosis, a confidence score and an
interactive replay of the waveform.

> **Milestone 4 (due Dec 1, 2026).** A fresh clone runs the React frontend, FastAPI backend and the **calibrated 1-D CNN locally** with `docker compose up -d --build`, no `.env` or GCP credentials needed for fault prediction. The rule-based model is only an explicit choice or a load-time fallback and triggers a visible amber UI notice. GitHub Actions tests and independently builds all three images. **Model provenance:** as of November 25, 2026, local and Cloud Run still run the *older* DVC-pinned CNN `582389c0` (T=1.1395); promotion of the Vertex-trained/recalibrated CNN is pending.

```
AC215_Convert-IQ/
├── backend/            FastAPI service container: parsing, features, CNN and rules backends, RAG
│   ├── app/
│   │   ├── main.py     routes: /health, /model, /predict, /predict/image, /rag/*
│   │   ├── parsing.py  JSON / CSV episode readers
│   │   ├── features.py RMS, unbalance, distortion per cycle
│   │   ├── serving.py  startup loader: MODEL_BACKEND=cnn|rules, fallback to rules
│   │   ├── model.py    rule-based classifier
│   │   ├── schemas.py  request / response models
│   │   └── rag/        RAG pipeline: chunk, embed, ChromaDB, Gemini (see rag/README.md)
│   ├── rag_data/       knowledge-base corpus + pipeline outputs and logs
│   ├── sample_data/    MS2 synthetic episodes; real_candidates/ = 8 real Zenodo test episodes + validation report
│   ├── tests/
│   ├── Dockerfile, pyproject.toml, uv.lock
├── frontend/           React + Vite single-page app container (Dockerfile, package.json); public/samples/ = UI sample episodes
├── ml/                 data pipeline + 1D-CNN training container (see ml/README.md)
│   ├── src/            preprocess.py (stage 1: ingestion + split)
│   ├── modeling/       train_baselines.py, train_final_cnn.py, inference.py, results JSON (stage 2)
│   ├── notebooks/      EDA and modelling notebooks (exploration record)
│   ├── experiments/    experiment records and scripted run outputs
│   └── Dockerfile, pyproject.toml
├── docs/               mock-up (MOCKUP.md), Milestone 2 evidence (evidence/), Milestone 3 evidence (ms3/)
├── mlops/              Cloud Run deployment: deploy script, Dockerfile.cloudrun, cloudbuild.yaml (see mlops/README_DEPLOY.md)
├── docker-compose.yml  api + web + chromadb, plus one-off jobs rag-index, ml-preprocess, ml-baselines, ml-train, ml-evaluate, ml-infer
├── extract_real_samples.py  selects the real Zenodo sample episodes from the held-out test split
└── pyproject.toml      root uv environment for the notebooks only
```

Mapping to the course template: `backend/`, `frontend/` and `ml/` are the
per-container `src/*` folders; `ml/notebooks/` is `notebooks/`; `docs/` holds
`reports/` and the mock-up.


## Milestone 4: architecture, CI, and evidence

**Status at the November 25 integration snapshot:** Section A (PR #15) and Section B (PR #16) are merged on `milestone4`. The design and testing documentation is linked below. Vertex-trained model recalibration and promotion are tracked separately. See [MS4 design](docs/DESIGN.md), [test guide](docs/TESTING.md), [all important links](docs/PROJECT_LINKS.md), [PR #15](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/15), [PR #16](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/16), and the [frontend-to-API demo](https://share.vidyard.com/watch/NdM1KPiasrsJAqf5Jrhhg3).

**Architecture:** React/Vite frontend (port 5173) → Nginx `/api` proxy → FastAPI (port 8000) → CNN in `models/cnn/`, with ChromaDB (host port 8001) and optional Vertex AI RAG. `frontend/src/components/BackendNotice.jsx` exposes rules fallback. `frontend/src/App.jsx` stores History only in session memory; photo `/api/predict/image` is still 501. All runtime model and API behaviors are described in [DESIGN.md](docs/DESIGN.md).

**CI and reproducibility:** no `.env`/cloud credentials required for local CNN diagnosis; `docker compose up -d --build` starts the stack. CI uses five reusable workflows and eight jobs, separately building/smoke-testing `ml`, `api` and `web`; lint and test gates cover each component. See [TESTING.md](docs/TESTING.md) for commands and known gaps.

## Changes since Milestone 2

Everything below is new or changed on the `milestone3` branch relative to the graded `milestone2` commit.
Status: **done** = merged on `milestone3`; **in PR** = open pull request; **pending** = not yet started.

| Area | Change | Where | Status |
|---|---|---|---|
| Data versioning | DVC with a GCS remote (`gs://omega-scope-507518-s3-convert-iq`): raw data, processed arrays and the trained model tracked by DVC; git holds pointers and `dvc.lock`; `dvc.yaml` stages preprocess → baselines / train → evaluate; `dvc metrics show` reads preprocessing counts, baseline scores and test metrics | `dvc.yaml`, `dvc.lock`, `ml/data/id_mea_2.json.dvc`, `setup_dvc.sh`, README "Data versioning" | done |
| Model evaluation | New `evaluate.py` stage: held-out test metrics (accuracy, balanced accuracy, macro-F1, NLL, ECE) for raw and temperature-scaled probabilities; reproduces the notebook exactly (macro-F1 0.657, ECE 0.056 → 0.053 at T = 1.1395) | `ml/modeling/evaluate.py`, `ml/data/processed/test_metrics.json`, compose service `ml-evaluate` | done |
| Model calibration + mapping | Temperature scaling fit on validation; 48 fault codes → 8 product categories with tests; reliability diagrams; OOD study (MSP vs energy on simulated sensor dropout) | `ml/modeling/inference.py`, `fault_mapping.{py,json}`, `ml/ms3/`, `ml/results/ms3/`, `docs/MS3_MODEL_RELIABILITY.md` | done |
| Serverless training | Vertex AI Custom Job runs the `ml` image from Artifact Registry with data in GCS; one successful run (`9125539218792120320`) | `ml/vertex/train_job.yaml`, `ml/vertex/submit_train_job.sh`, `docs/ms3/vertex-job-9125539218792120320.yaml` | done |
| ML workflow | Vertex AI Pipeline (KFP v2): preprocess → baselines, preprocess → train → evaluate; 4/4 steps succeeded (`convert-iq-training-20261106213559`) | `ml/pipeline/pipeline.py`, `pipeline.json`, `run_pipeline_vertex.sh`, `docs/ms3/vertex-pipeline.png` | done |
| Production monitoring | Structured JSON logging in the API (request, predict, explain, error events with request ids and Cloud Run trace correlation); Cloud Logging queries and dashboard documented; `predict_by_backend` metric and dashboard panel to catch a silent fallback from the CNN to rules | `backend/app/observability.py`, `backend/tests/test_observability.py`, README "Production monitoring", `docs/ms3/monitoring-dashboard.{json,png}`, `docs/ms3/cloud-logging-predict-events.json`, `mlops/monitoring/`, `mlops/setup_monitoring.sh` | done |
| Experiment tracking | W&B logging in training, baselines and evaluation (opt-in via `WANDB_API_KEY`; key from Secret Manager on Vertex); one logged run on Vertex | `ml/modeling/wandb_tracking.py`, `train_final_cnn.py`, `train_baselines.py`, `evaluate.py`, `docs/ms3/wandb-run.png`, `docs/ms3/wandb-evaluation.png` | done; Vertex AI training and evaluation runs logged in W&B |
| Model in the backend | `/api/predict` served by the calibrated CNN (loaded from the DVC-tracked artifact at startup) instead of the rule-based stand-in; `MODEL_BACKEND=cnn\|rules` fallback; UI, schemas and RAG prompt migrated to the 8 product categories; the UI timeline marks healthy vs fault cycles from the per-cycle `healthy` flag | `backend/app/serving.py`, `backend/app/main.py`, `backend/app/rag/config.py`, `backend/tests/test_serving.py`, `frontend/src/components/{Results,DiagnosisPanel}.jsx` | done; UI checked against the live CNN (`docs/ms3/frontend-cnn-*.jpg`) |
| Real sample episodes | 8 real Zenodo episodes, one per product category, taken from the CNN's held-out test split (episode-aware split preserved, no retraining); reproducible extraction script and validation report; UI sample buttons use them | `extract_real_samples.py`, `backend/sample_data/real_candidates/`, `frontend/public/samples/`, `frontend/src/components/UploadZone.jsx` | done; all 8 classified into their category by the live CNN |
| Serverless deployment | Backend on Cloud Run (`converter-iq-api`, us-central1); image built by Cloud Build with the model pulled from DVC at build time and verified against `dvc.lock`; one deploy/redeploy script; smoke test | `mlops/deploy_backend_cloudrun.sh`, `mlops/Dockerfile.cloudrun`, `mlops/cloudbuild.yaml`, `mlops/README_DEPLOY.md`, `docs/ms3/cloud-run-curl.png` | done, live at https://converter-iq-api-2ceexqz75q-uc.a.run.app |
| API docs + tests | `API.md` with every endpoint, request/response schemas, error codes and `curl` examples; tests for the CNN serving path (layout, scaling, calibration, 48 → 8 mapping, batching, fallback); `mlops/smoke_test.sh` checks the live Cloud Run service and fails on the wrong backend | `backend/API.md`, `backend/tests/test_serving.py`, `mlops/smoke_test.sh` | done; the real-artifact test runs only when TensorFlow and the DVC model are present, and there is no automated Cloud Run integration test beyond the smoke test |
| Repo hygiene | `.gitattributes` line-ending normalisation; `ml/.gcloudignore` for small Cloud Build uploads; `main` fast-forwarded to the MS2 graded state; `milestone3` integration branch | root, `ml/` | done |

## Milestone 3 guide

| Rubric item | Where in this README |
|---|---|
| Reproduce training runs (experiment tracking, Vertex AI job config) | [Serverless training on Vertex AI](#serverless-training-on-vertex-ai) |
| Deploy the service (Cloud Run config and commands) | [Deployment: Cloud Run](#deployment-cloud-run) |
| Run the ML pipeline | [ML workflow: Vertex AI Pipelines](#ml-workflow-vertex-ai-pipelines); local equivalent in [Data versioning (DVC + GCS)](#data-versioning-dvc--gcs) |
| Access the API (endpoints, example calls) | [API](#api) and the `curl` examples under Deployment; interactive docs at https://converter-iq-api-2ceexqz75q-uc.a.run.app/docs |
| API testing (unit tests and live smoke test) | [Testing](#testing) |
| Monitoring | [Production monitoring](#production-monitoring) |
| Evidence of a running system | [Milestone 3 evidence](#milestone-3-evidence) |

## Run it locally

Backend (Python 3.11+):

```bash
cd backend
uv sync
uv run uvicorn app.main:app --reload --port 8000
```
Once the backend is running, open the interactive FastAPI docs: 👉 http://127.0.0.1:8000/docs

Frontend (Node 20+):

```bash
cd frontend
npm install
npm run dev          # http://localhost:5173, proxies /api -> :8000
```

To run the UI against the deployed CNN instead of a local backend (Git Bash):

```bash
VITE_API_BASE=https://converter-iq-api-2ceexqz75q-uc.a.run.app npm run dev
```

## Run with Docker:
Make sure Docker Desktop is running, then start the full stack.

To run the full system (frontend, backend, ChromaDB, and optional assistant) using Docker:

```bash
cd AC215_Convert-IQ
# No .env or cloud credentials required for CNN fault prediction.
# Optional: configure .env and Vertex credentials for the RAG assistant.

docker compose up --build   # starts all services:
                            # - Frontend on :5173 (http://localhost:5173)
                            # - Backend API on :8000 (http://localhost:8000/docs)
                            # - ChromaDB on :8001 # local vector database (no browser UI)


docker compose run --build --rm rag-index   # one-off job to build the knowledge base
                                            # (requires Vertex AI credentials)
```

## One command

**Prerequisites** (once): Docker Desktop installed and running, then clone the repo and check out the branch:

```bash
git clone https://github.com/LiladharPaudel/AC215_Convert-IQ.git
cd AC215_Convert-IQ
git checkout milestone3
```

Optional, only if you want the full pipeline rather than just the app: a Vertex AI service-account key at
`secrets/llm-service-account.json` with `GCP_PROJECT` set in `.env` (for the RAG stages), and the raw dataset
`id_mea_2.json` at `ml/data/` (for the ML stages).

**Run everything:**

```bash
bash run_pipeline.sh
```

That single command starts the app (api, web, chromadb), builds the RAG knowledge base and writes the
end-to-end example, preprocesses the dataset, trains the baselines, and runs one sample cycle through the
saved CNN. Stages whose inputs are missing are skipped with a warning, so a fresh clone with no credentials
still brings up the app at http://localhost:5173. Training the CNN is opt-in because the trained artifact
is already committed and deployment never retrains.

Flags: `--train` (retrain the CNN, ~1 h CPU) · `--skip-rag` · `--skip-ml` · `--down` (stop the app afterwards).

The assistant panel in the UI hides itself until the knowledge base is built,
so the app works without GCP credentials.

Then click one of the sample episodes on the right of the upload page, or drop a file from
`backend/sample_data/real_candidates/` onto the upload area. The local Docker Compose stack serves the calibrated CNN by default. The rules backend remains available as a fallback.

## API

| Method | Path             | Body                          | Returns                                   |
|--------|------------------|-------------------------------|-------------------------------------------|
| GET    | `/api/health`    | –                             | `{status, model_version}`                 |
| GET    | `/api/model`     | –                             | model card: classes, input shape, version |
| POST   | `/api/predict`   | multipart file (.json / .csv) | episode diagnosis, see below              |
| POST   | `/api/predict/image` | multipart image           | 501 until photo ingestion ships (M4)      |
| GET    | `/api/rag/status` | –                            | `{available, collection, chunks}`         |
| POST   | `/api/rag/explain` | JSON: verdict, episode, question | cited explanation + retrieved passages |

`/api/predict` response (abridged, CNN backend, real Zenodo sample `episode_grid_phase_disconnection.json`):

```json
{
  "episode": {"filename": "episode_grid_phase_disconnection.json", "n_cycles": 29, "samples_per_phase": 20,
              "phases": 3, "sample_rate_hz": 1000, "source": "file"},
  "verdict": {"label": "Grid Phase Disconnection", "healthy": false, "confidence": 1.0,
              "alternatives": [{"label": "Healthy / Normal Operation", "probability": 0.0},
                               {"label": "Grid Disturbance", "probability": 0.0}],
              "first_fault_cycle": 18},
  "cycles": [{"index": 0, "rms": [4302.6, 4200.6, 4208.3], "unbalance": 0.0154, "distortion": 0.0016,
              "label": "Healthy / Normal Operation", "confidence": 0.9958, "healthy": true, "fault_id": 0},
             ...,
             {"index": 18, "rms": [933.3, 1106.0, 911.5], "unbalance": 0.1244, "distortion": 0.6681,
              "label": "Grid Phase Disconnection", "confidence": 1.0, "healthy": false, "fault_id": 13}, ...],
  "waveform": [[...60 values...], ...],
  "in_distribution": true,
  "inference_ms": 93.0,
  "model_version": "cnn-k5-a040-T1.14-582389c0",
  "model_backend": "cnn",
  "taxonomy": "converteriq_product_8_including_healthy"
}
```

`first_fault_cycle` is 0-based: index 18 is the 19th cycle, the first of the 11 fault cycles in this episode.

## Testing

**MS4 testing overview:** [Testing documentation](docs/TESTING.md) · [Design](docs/DESIGN.md) · [Evidence and project links](docs/PROJECT_LINKS.md).

- **Backend:** pytest/pytest-cov and Ruff; team-reported **94.91% coverage**. Tests under `backend/tests/unit/` and `backend/tests/integration/`, including separate live CNN/API tests.
- **ML:** pytest/pytest-cov on `ml/modeling/`; team-reported **52.39% coverage**. The lightweight CI ML job does not load TensorFlow; it still counts untested training code.
- **Frontend:** 36 Vitest/React Testing Library tests in 9 files; **97.41% statements/lines, 89.01% branches, 70.83% functions**.
- **System E2E:** 7 Playwright Chromium browser tests in `frontend/e2e/` against the Compose app; covers valid diagnosis, 29-cycle timeline, healthy episode, in-session History and error conditions.
- **CI:** `.github/workflows/ci.yml` calls backend, ML, frontend, independent three-image builds, and E2E workflows. The expanded matrix has **eight jobs**, with 50% coverage gates for backend/ML and all four frontend measures.

Run from your terminal:

```bash
# local stack, from repository root
docker compose up -d --build
curl -fsS http://localhost:8000/api/health   # verify model_backend=cnn

# backend
cd backend && uv sync --locked && uv run ruff check .
uv run pytest --cov=app --cov-report=term-missing --cov-fail-under=50

# frontend (in a separate shell, from repository root)
cd frontend && npm ci && npm run lint && npm run test:coverage
```

ML and Playwright commands, exact test paths, CI artifact names and coverage gaps: [docs/TESTING.md](docs/TESTING.md). Latest integrated CI and frontend demo: [docs/PROJECT_LINKS.md](docs/PROJECT_LINKS.md). **Reported percentages above are from merged A+B CI status, not a fresh local run by the documentation author.**

## Input format

Either the raw Zenodo export (a JSON list of records with a 60-value
`mea_value`: 20 samples × 3 phases, phase-major) or a CSV with 60 numeric
columns per row. Records with other lengths are rejected with a 422 and a
message saying what was found.

## RAG assistant (milestone 2)

After a diagnosis, the **Assistant** panel explains the verdict using passages
retrieved from converter research papers and manufacturer datasheets. The
pipeline (chunking, Vertex AI embeddings, ChromaDB, Gemini generation) lives
in `backend/app/rag/` and runs inside the same image as the API; see
[`backend/app/rag/README.md`](backend/app/rag/README.md) for the design,
chunking strategies, logs and the end-to-end example.

**Demo video:** https://share.vidyard.com/watch/jap2f6QwoaGXpmzMzUASwt

## Milestone 2 evidence

- Application mock-up / wireframes: [`docs/MOCKUP.md`](docs/MOCKUP.md)
- Running containers, local Docker (api, web, chromadb): [`docs/running-containers.png`](docs/running-containers.png), [`docs/evidence/docker-ps.txt`](docs/evidence/docker-ps.txt)
- Sample input -> output: [`backend/sample_data/episode_phase_c_open.json`](backend/sample_data/episode_phase_c_open.json) -> [`docs/evidence/predict_phase_c_open.json`](docs/evidence/predict_phase_c_open.json) (verdict: Phase C disconnection, 0.87); healthy episode -> [`docs/evidence/predict_healthy.json`](docs/evidence/predict_healthy.json)
- API container log: [`docs/evidence/api.log`](docs/evidence/api.log)
- RAG pipeline logs: [`backend/rag_data/outputs/logs/`](backend/rag_data/outputs/logs/); end-to-end retrieval example: [`backend/rag_data/outputs/example-retrieval.md`](backend/rag_data/outputs/example-retrieval.md)
- Demo video (upload, diagnosis, assistant explanation): https://share.vidyard.com/watch/jap2f6QwoaGXpmzMzUASwt

## Milestone 3 evidence

- Presentation (12 slides, ~15 min, with speaker notes): [`ConverterIQ_Milestone_3_Presentation.pptx`](docs/ConverterIQ_Milestone_3_Presentation.pptx)
- Deployed service responding (public Cloud Run URL, CNN backend): `docs/ms3/cloud-run-curl.png`
- Vertex AI Custom Job (training in the cloud): `docs/ms3/vertex-job-9125539218792120320.yaml`
- Vertex AI Pipeline, 4/4 steps succeeded: `docs/ms3/vertex-pipeline.png`
- Monitoring: `docs/ms3/monitoring-dashboard.png`, dashboard definition `docs/ms3/monitoring-dashboard.json`, structured `predict` events from Cloud Logging `docs/ms3/cloud-logging-predict-events.json`
- Experiment tracking: [W&B training run](docs/ms3/wandb-run.png) and [W&B evaluation run](docs/ms3/wandb-evaluation.png) — both completed and verified; [W&B reproduction run `fine-leaf-3`](docs/ms3/wandb-run-fine-leaf-3.png) (Vertex job `872159363618308096`).
- Web UI on the live CNN (8 categories, per-cycle timeline): [healthy](docs/ms3/frontend-cnn-healthy.jpg) (20/20 cycles healthy), [grid phase disconnection](docs/ms3/frontend-cnn-grid-phase-disconnection.jpg) (18 healthy cycles, fault first seen at cycle 19), [AC grid short circuit](docs/ms3/frontend-cnn-ac-grid-short-circuit.jpg)
- Real sample episodes and their selection: `backend/sample_data/real_candidates/validation_report.json`
- Model reliability (calibration, OOD study): `ml/results/ms3/`, `docs/MS3_MODEL_RELIABILITY.md`

## Data versioning (DVC + GCS)

Raw data, processed arrays and the trained model are tracked with DVC; git holds only pointers
(`ml/data/id_mea_2.json.dvc`, `dvc.lock`) and the remote is `gs://<bucket>/dvc`.

| Artifact | How it is versioned |
|---|---|
| `ml/data/id_mea_2.json` (raw, 608 MB) | `dvc add`; pointer in git |
| `ml/data/processed/*.npy`, manifests, `channel_scale.npy` | outputs of the `preprocess` stage in `dvc.yaml` |
| `ml/data/processed/final_cnn_k5_alpha040.keras` | output of the `train` stage |
| `preprocess_summary.json`, `baseline_results.json`, `test_metrics.json` | DVC metrics, kept in git (`cache: false`) |

```bash
# first time on a machine
uv tool install "dvc[gs]" --python 3.11
gcloud auth application-default login
dvc pull                       # fetch raw data, arrays and model from GCS

# work
dvc repro                      # re-run only stages whose inputs changed (each stage is a docker compose job)
dvc dag                        # preprocess -> baselines, preprocess -> train -> evaluate
dvc metrics show               # preprocess counts + baseline scores
dvc push                       # upload new outputs after a run

# a snapshot = a git commit; to reproduce one
git checkout <commit> && dvc checkout
```

The backend never trains; it loads the DVC-tracked model (`dvc pull ml/data/processed/final_cnn_k5_alpha040.keras.dvc`
or the same object from the bucket at startup). Retraining is `dvc repro train`, then commit `dvc.lock` and `dvc push`.

## Serverless training on Vertex AI

Training runs as a **Vertex AI Custom Job** using the same `ml` image we run locally, so the cloud run
and `docker compose run ml-train` execute identical code. Config: `ml/vertex/train_job.yaml`;
one-command submit: `ml/vertex/submit_train_job.sh`.

```bash
bash ml/vertex/submit_train_job.sh --epochs 3     # plumbing run (~10 min)
bash ml/vertex/submit_train_job.sh                # full 70-epoch run (~25 min training, ~35-45 min end to end; the original estimate was ~1 h)
SKIP_BUILD=1 bash ml/vertex/submit_train_job.sh   # reuse the last image; still re-stages the data
```

To rerun training with the image and data already in the cloud (needs only gcloud access, no local data or DVC):

```bash
gcloud ai custom-jobs create --region=us-central1 --project=omega-scope-507518-s3 \
  --display-name=convert-iq-cnn-train --config=ml/vertex/train_job.yaml
```

Use the script instead whenever the ML code or the processed data changed, so the image is rebuilt and the data re-staged.

The script builds and pushes the image with Cloud Build (`us-central1-docker.pkg.dev/<project>/convert-iq/ml`),
syncs the DVC-tracked processed arrays to `gs://omega-scope-507518-s3-convert-iq/vertex/processed/`, grants the
job's service account bucket access, and submits the job. Vertex mounts the bucket at `/gcs/<bucket>/`, so the
training script reads and writes there unchanged; the resulting `final_cnn_k5_alpha040.keras` lands next to the data.

| Setting | Value |
|---|---|
| Machine | `n1-standard-8`, CPU only (219k parameters; multi-GPU not applicable) |
| Image | built from `ml/Dockerfile` by Cloud Build |
| Data | `/gcs/omega-scope-507518-s3-convert-iq/vertex/processed` (from `dvc pull preprocess`) |
| Service account | Compute Engine default, roles `storage.objectAdmin` on the bucket + `aiplatform.user` |
| Tracking | W&B (`ml/modeling/wandb_tracking.py`): key fetched from Secret Manager at job start, `WANDB_PROJECT=converter-iq`, `WANDB_ENTITY=chingc28-harvard-university`, `WANDB_RUN_GROUP=vertex`. Locally: `wandb login` once; tracking is off when no key is present |

Monitor: `gcloud ai custom-jobs list --region=us-central1`, `gcloud ai custom-jobs stream-logs <JOB_ID> --region=us-central1`,
or Vertex AI → Training → Custom jobs in the console. Promote a cloud-trained model: copy it to `ml/data/processed/`,
`dvc commit train`, `dvc push`, commit `dvc.lock`.

First run: job `9125539218792120320`, 3 epochs, `JOB_STATE_SUCCEEDED`, described in `docs/ms3/vertex-job-9125539218792120320.yaml`.

**W&B experiment tracking (MS3).** The CNN training and evaluation workflows were successfully executed on Vertex AI and logged to the team's W&B project (`chingc28-harvard-university/converter-iq`, group `vertex`).

- **Training:** Vertex Custom Job `1440500497428512768`; W&B run `wise-shape-1` (Finished). Completed 70 epochs, with best validation macro-F1 of **0.6567** at epoch 65. Training curves and the CNN model artifact were recorded in W&B. Evidence: [`wandb-run.png`](docs/ms3/wandb-run.png).
- **Reproduction run:** Vertex Custom Job `872159363618308096` (Nov 11, submitted with the `gcloud ai custom-jobs create` command above); W&B run `fine-leaf-3` (Finished). 70 epochs in about 25 minutes of training (33 minutes from submission), best validation macro-F1 **0.6567** at epoch 65 and final validation accuracy 79.2 %, matching `wise-shape-1`. Evidence: [`wandb-run-fine-leaf-3.png`](docs/ms3/wandb-run-fine-leaf-3.png).
- **Evaluation:** Vertex Custom Job `160053236185694208`; W&B run `restful-capybara-2` (Finished). Evaluated 57,639 held-out test samples, achieving **79.64% accuracy** and **0.6557 macro-F1**. Raw and temperature-scaled test metrics were recorded in W&B. Evidence: [`wandb-evaluation.png`](docs/ms3/wandb-evaluation.png).
- **Calibration limitation:** Temperature scaling with T = 1.1395, fitted on the earlier frozen CNN, did not improve calibration for this newly trained model. Test ECE-15 increased from 0.05379 to 0.05572, and NLL increased from 0.38231 to 0.38557. Recalibration would require fitting a new temperature on the new model's validation predictions.

All three Vertex AI Custom Jobs completed successfully. The models these runs produced are not the one deployed:
the service still serves the frozen `final_cnn_k5_alpha040.keras` pinned in `dvc.lock` with T = 1.1395. Promoting
a retrained model means recalibrating it first, then the promote steps above.


## ML workflow: Vertex AI Pipelines

`ml/pipeline/pipeline.py` defines a Kubeflow (KFP v2) pipeline with four container components,
each running the `ml` image with the same command as the local compose job:

```
preprocess  (raw JSON -> split -> tensors)  ──►  baselines  (tree + forest -> baseline_results.json)
                                            └──►  train_cnn  (1D CNN -> final_cnn_k5_alpha040.keras)  ──►  evaluate  (test metrics, raw + T=1.14)
```

```bash
bash ml/pipeline/run_pipeline_vertex.sh --epochs 3    # quick end-to-end run
bash ml/pipeline/run_pipeline_vertex.sh               # full 70-epoch run
python ml/pipeline/pipeline.py                        # compile only -> ml/pipeline/pipeline.json
```

The script uploads the raw file to `gs://omega-scope-507518-s3-convert-iq/vertex/` if missing, compiles the
pipeline to `pipeline.json`, and submits it with `google-cloud-aiplatform` (`ml/pipeline/run_pipeline_vertex.sh`). Components read and write under
`/gcs/<bucket>/vertex/` (mounted by Vertex), so outputs land in the bucket; pipeline metadata goes to
`gs://<bucket>/pipeline-root`. Caching is off so every run re-executes all steps. Monitor in the console:
Vertex AI → Pipelines → Runs. The DAG mirrors `dvc dag`; DVC is the local/offline version of the same graph.

Runs: `convert-iq-training-20261106205732` (3 steps, before the evaluate stage) and `convert-iq-training-20261106213559` (4/4 steps `SUCCEEDED`, screenshot `docs/ms3/vertex-pipeline.png`).

## Production monitoring

The API emits **structured JSON logs** (one object per line on stdout) via `backend/app/observability.py`.
On Cloud Run, stdout is collected by Cloud Logging and each JSON key becomes a queryable field; locally
the same lines appear in `docker compose logs api`.

| Event | Fields | When |
|---|---|---|
| `request` | method, path, status, latency_ms, request_id | every request except `/api/health` |
| `predict` | label, confidence, healthy, first_fault_cycle, n_cycles, in_distribution, inference_ms, model_version, model_backend, filename | each `/api/predict` |
| `model_load` | requested, backend, fallback, model_version or error, load_ms | once per container at startup (WARNING on fallback) |
| `explain` | label, confidence, k, n_passages, best_distance, generation_model, latency_ms, answer_chars | each `/api/rag/explain` |
| `explain_error` | label, error | Vertex/Chroma failures (severity ERROR) |
| `error` | method, path, stack_trace | unhandled exceptions (severity ERROR); client gets 500 + request_id |

Every line carries `request_id` (from `X-Request-ID` or generated, echoed in the response header), `service`,
`revision`, and on Cloud Run `logging.googleapis.com/trace`, so one request's lines group together.

**Where to look.** Cloud Logging → Logs Explorer, resource *Cloud Run Revision*, service `converter-iq-api`:

```
jsonPayload.event="predict"                        # every diagnosis with its verdict and confidence
jsonPayload.event="request" AND jsonPayload.latency_ms > 2000
severity>=ERROR
jsonPayload.event="explain" AND jsonPayload.best_distance > 0.4   # weak retrieval
jsonPayload.event="model_load" AND jsonPayload.fallback=true      # CNN failed to load, serving rules
```

**Metrics and dashboard.** Three log-based metrics exist in the project: `api_request_latency_ms` (from `jsonPayload.latency_ms` on `request` events), `api_errors` (count of `severity>=ERROR`) and `predict_by_backend` (count of `predict` events labelled by `model_backend`, config `mlops/monitoring/predict_by_backend.yaml`). The Cloud Monitoring dashboard **ConverterIQ API** (definition `docs/ms3/monitoring-dashboard.json`) shows requests per minute by response-code class, request latency p50/p95, the `api_errors` metric, container instance count (scale-to-zero is visible between bursts), a live panel of `predict` events, and predictions by model backend. `bash mlops/setup_monitoring.sh` creates or updates the `predict_by_backend` metric and the dashboard; it is safe to re-run.

**Detecting a silent CNN fallback.** If the CNN cannot load on a container, the service keeps answering `200 OK` from the rule-based model, so request and error metrics look normal. The "Predictions by model backend" panel shows it: normally every bar is `cnn`, and any `rules` bar means a fallback. The cause is in the startup log: `jsonPayload.event="model_load" AND jsonPayload.fallback=true` (severity WARNING, with the error). Screenshot: `docs/ms3/monitoring-dashboard.png`; a sample of the structured events as returned by `gcloud logging read` is in `docs/ms3/cloud-logging-predict-events.json`. Observed on the deployed service: p50 ≈ 100 ms, p95 ≈ 350 ms per `/api/predict` call including a cold container.

Locally: `docker compose logs -f api | grep '"event": "predict"'`.

## Deployment: Cloud Run

The backend deploys to Cloud Run as service `converter-iq-api` in `us-central1`. Image:
`us-central1-docker.pkg.dev/omega-scope-507518-s3/convert-iq/backend`. All deployment files live in
`mlops/`; the local `docker compose` stack is unchanged. Full details: [`mlops/README_DEPLOY.md`](mlops/README_DEPLOY.md).

**Live service** (public): health check https://converter-iq-api-2ceexqz75q-uc.a.run.app/api/health · interactive API docs https://converter-iq-api-2ceexqz75q-uc.a.run.app/docs

Base URL `https://converter-iq-api-2ceexqz75q-uc.a.run.app`; all routes are under `/api/` (the bare root returns 404 by design).

```bash
curl -s https://converter-iq-api-2ceexqz75q-uc.a.run.app/api/health
curl -s -F "file=@backend/sample_data/real_candidates/episode_grid_phase_disconnection.json" https://converter-iq-api-2ceexqz75q-uc.a.run.app/api/predict
```

The model is never trained or downloaded at runtime. At image build time the script runs
`dvc pull ml/data/processed/final_cnn_k5_alpha040.keras ml/data/processed/channel_scale.npy`,
checks both against `dvc.lock`, and bakes them into the image with the calibration temperature and
`ml/modeling/{inference.py,fault_mapping.*}`. `dvc.lock` stays the single source of truth.

```bash
# once per machine
gcloud auth login && gcloud auth application-default login
gcloud config set project omega-scope-507518-s3

# deploy or redeploy (repo root; Git Bash on Windows)
bash mlops/deploy_backend_cloudrun.sh                    # CNN-backed image (default)
bash mlops/deploy_backend_cloudrun.sh --backend rules    # rules-only, fastest path to a live URL
bash mlops/deploy_backend_cloudrun.sh --local            # build with local Docker instead of Cloud Build
bash mlops/deploy_backend_cloudrun.sh --skip-build --tag <tag>   # redeploy an existing image

# verify: fails on a bad response or the wrong backend (add --backend rules after a rules deploy)
# on a pass, writes docs/ms3/cloud-run-curl.txt (screenshot: docs/ms3/cloud-run-curl.png)
bash mlops/smoke_test.sh
```

Roll back: `gcloud run services update-traffic converter-iq-api --region us-central1 --to-revisions <REVISION>=100`.
Logs: the structured events described under "Production monitoring" appear in Cloud Logging for this service.

## Sample episodes and known limitations

**Real samples.** The UI's sample buttons use 8 real Zenodo episodes, one per product category, taken from
the CNN's held-out test split (`backend/sample_data/real_candidates/`, selection in `validation_report.json`).
Each fault episode starts with 15–19 healthy cycles, then 11 fault cycles. Sent to the live CNN, all 8 are
classified into their own category.

**Pre-fault cycles.** In four of the seven fault episodes (grid phase disconnection, grid disturbance, harmonic
distortion, IGBT / driver fault) the CNN marks the leading cycles healthy and the fault where it starts. In
three (AC grid short circuit, DC bus short circuit, DC bus voltage abnormality) it labels every cycle with the
fault, including the leading healthy ones, at moderate confidence (69–77 %), so the UI timeline is red from
cycle 1. The episode verdict is still correct. For a demo, the grid phase disconnection sample shows the
healthy → fault transition best.

**MS2 synthetic samples.** The four episodes directly under `backend/sample_data/` were generated by the
Milestone 2 rule script and are kept for the rules backend and its tests. Against the CNN, `episode_unbalance`
and `episode_harmonics` are classified Healthy: their synthetic distortions are milder than real faults in the
training data.

**8-way calibration.** Temperature scaling is fit on the 48 fault codes; the 8 category probabilities are sums
of those calibrated probabilities and have not been evaluated for calibration on their own.

## Model in the backend

The backend container never trains anything. `backend/app/serving.py` picks one backend at startup:

- `MODEL_BACKEND=cnn`: the 1D CNN, trained offline in the `ml` container and versioned with DVC
  (`ml/data/processed/final_cnn_k5_alpha040.keras` + `channel_scale.npy`), served through
  `ml/modeling/inference.py` and `fault_mapping.py` as 8 product categories.
- `MODEL_BACKEND=rules`, or unset in `serving.py`: the rule-based model in `backend/app/model.py` (`rules-v0`). **The MS4 `docker-compose.yml` explicitly sets `MODEL_BACKEND=cnn`; therefore Compose uses the CNN by default.**

If the CNN cannot load, the service falls back to rules and reports `model_backend="rules"` in every
response. Retraining stays a separate, manual job. See `ml/README.md`, "Deployment contract".

## Roadmap

1. Data processing + web interface — Oct 11
2. Containerised model, basic mock-up — Oct 20
3. Integrate model into running system — Nov 12
4. User-ready interface + screening, photo ingestion — Nov 22
5. Deployment-ready local stack, tests, CI, design documentation — Dec 1  ← MS4
6. Kubernetes deployment + showcase — Dec 10
