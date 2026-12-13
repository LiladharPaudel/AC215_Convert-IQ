# ConverterIQ

**Group:** Convert-IQ  ·  **Team:** Ching Chiu, Wenwen Yi, Liladhar Paudel  ·  **Course:** AC215 Fall 2026

[![CI](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/workflows/ci.yml/badge.svg?branch=milestone4)](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/workflows/ci.yml?query=branch%3Amilestone4)

AI-powered fault diagnosis for grid-connected power converters.
An engineer uploads a recorded episode of three-phase current (or, later, a
photo of the scope) and gets back a diagnosis, a confidence score and an
interactive replay of the waveform.

> **Milestone 4 (due Dec 1, 2026).** The MS4 model-integration branch serves the Vertex AI-trained `fine-leaf-3` CNN locally without cloud credentials, and Cloud Run was upgraded on November 28. Current verified model: `cnn-k5-a040-T1.01-40ba3cb5`. Local startup on Apple Silicon uses the AMD64 Compose override. The rules backend is an explicit option or a CNN load-time fallback, with a visible UI warning. See the [design](docs/DESIGN.md), [manual tests](docs/TESTING.md), and [deployment guide](mlops/README_DEPLOY.md). PRs #18, #19 and #17 are merged; the last verified `milestone4` CI run before this README update is green ([run](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/runs/47198416902)).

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
│   ├── experiments/    experiment records and scripted run outputs
│   └── Dockerfile, pyproject.toml
├── docs/               mock-up (MOCKUP.md), Milestone 2 evidence (evidence/), Milestone 3/4 evidence (ms3/, ms4/)
├── mlops/              Cloud Run deployment: deploy script, Dockerfile.cloudrun, cloudbuild.yaml (see mlops/README_DEPLOY.md)
├── docker-compose.yml  api + web + chromadb, plus one-off jobs rag-index, ml-preprocess, ml-baselines, ml-train, ml-evaluate, ml-infer
├── extract_real_samples.py  selects the real Zenodo sample episodes from the held-out test split
└── pyproject.toml      root development environment (not required for containerized serving)
```

Mapping to the course template: `backend/`, `frontend/` and `ml/` are the
per-container `src/*` folders; `docs/` holds `reports/` and the mock-up.
The obsolete notebooks are removed as part of PR #17; historical results are retained.
The executable ML workflow uses Python scripts under `ml/src/` and
`ml/modeling/`; historical experiment results remain under `ml/experiments/`.


## Milestone 4: architecture, CI, and evidence

**Presentation:** [Milestone 4 presentation (PDF)](docs/ConverterIQ_Milestone_4_Presentation.pdf).

**Integration status (Dec 1, 2026):** Section A ([PR #15](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/15)), Section B ([PR #16](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/16)), the model integration ([PR #18](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/18)), ML helper tests ([PR #19](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/19)) and Section C ([PR #17](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/17)) are all merged into `milestone4`. Last verified CI before the final README update (commit `04fcf2c`): all eight jobs green ([run](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/runs/47198416902)). Cloud Run deployment is verified.

**Architecture:** React/Vite frontend (5173) → Nginx `/api` proxy → FastAPI (8000) → calibrated CNN, with separate local ChromaDB (8001) and optional Vertex AI RAG. Cloud Run hosts the backend with an embedded Chroma index. The UI displays an amber rules-backend notice and keeps History in memory only. Photo ingestion is not implemented (HTTP 501). See [DESIGN.md](docs/DESIGN.md).

**Model lifecycle:** Vertex Job `872159363618308096`, W&B `fine-leaf-3` (run `9gt02kv9`), best epoch 65, new validation-fitted temperature `1.0121313057324515`. W&B and GCS model bytes match; the three serving files are versioned together by [DVC pointer](ml/artifacts/vertex-fine-leaf-3.dvc) and verified against [metadata](models/cnn/metadata.json). The prior `dvc.lock` remains the historical training record. New temperature scaling slightly improves validation NLL but not held-out test NLL/ECE versus T=1. See [temperature comparison](ml/results/ms4/vertex-fine-leaf-3/temperature_comparison.json).

**Deployment:** Cloud Run revision `converter-iq-api-00003-fah` received 100% traffic after candidate validation. The image source commit is `e5f2014`; later test/evidence commit `a2a226b` does not change application runtime. Production live tests: 12/12 passed; eight real episodes match local results on episode and cycle labels, fault IDs and returned episode confidence. The recovered 21-chunk RAG index is compatible with `gemini-embedding-001` (768 dimensions); candidate embedding and generation succeeded with structured logs. See [deployment evidence](ml/results/ms4/vertex-fine-leaf-3/deployment_verification.json).

**CI and testing:** five reusable workflows, eight expanded jobs, independent `ml`, `api` and `web` image builds. Measured coverage: backend 95.80% with TensorFlow (94.91% in lightweight CI), ML modeling 68.73% with PR #19, frontend lines 97.41%. See [manual testing guide](docs/TESTING.md), [all evidence links](docs/PROJECT_LINKS.md) and the [historical Section B frontend-to-API demo](https://share.vidyard.com/watch/NdM1KPiasrsJAqf5Jrhhg3).

### MS4 model comparison and experiment tracking

The Vertex AI-trained CNN and classical baselines were compared on
57,639 held-out samples using the original 48-class classification task.
The corresponding test feature and label files were verified to be
byte-identical using SHA-256.

| Model | Accuracy | Balanced Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|
| Decision Tree | 86.11% | 64.00% | 64.05% | 85.97% |
| Random Forest | **88.41%** | 62.28% | 63.44% | **86.86%** |
| Vertex 1D-CNN | 79.64% | **73.52%** | **65.57%** | 82.73% |

![MS4 model comparison](ml/results/ms4/baseline-comparison/model_comparison.png)

Random Forest achieves the highest overall accuracy and weighted F1, while the Vertex 1D-CNN achieves the highest balanced accuracy and macro-F1. Relative to Random Forest, the CNN improves balanced accuracy by 11.25 percentage points and macro-F1 by 2.13 percentage points, at the cost of lower overall accuracy and weighted F1.

These results support retaining the CNN for imbalanced fault classification, where performance across classes matters. Performance on specific critical fault classes requires further per-class evaluation.

**Baseline reproducibility:** The Decision Tree and Random Forest
experiments were rerun with W&B tracking enabled. All eight metrics
differed from the original results by less than 0.1 percentage points;
the maximum absolute difference was 0.0913 percentage points.
This demonstrates close metric-level agreement, not exact numerical
reproducibility.

**W&B experiment records:**

- [Classical baselines — solar-star-4](https://forge.coreweave.com/wandb/chingc28-harvard-university/converter-iq/runs/zffp1p82)
  (`zffp1p82`): two trained models and eight test metrics.
- [MS4 CNN test evaluation](https://forge.coreweave.com/wandb/chingc28-harvard-university/converter-iq/runs/focirm7a)
  (`focirm7a`): 18 raw/calibrated test metrics and model/data checksums.
- [Source CNN training — fine-leaf-3](https://forge.coreweave.com/wandb/chingc28-harvard-university/converter-iq/runs/9gt02kv9)
  (`9gt02kv9`): the selected Vertex training artifact.

The CNN evaluation run retrospectively records existing test results
from saved logits. No additional CNN training or inference was
performed during logging.

**Evidence:**
[Baseline W&B summary](docs/ms4/wandb-baseline-summary.png) ·
[CNN evaluation summary](docs/ms4/wandb-cnn-test-summary.png) ·
[All five W&B runs](docs/ms4/wandb-all-runs.png) ·
[Comparison JSON](ml/results/ms4/baseline-comparison/model_comparison.json) ·
[Reproducibility verification](ml/results/ms4/baseline-comparison/reproducibility_comparison.json) ·
[W&B verification](ml/results/ms4/baseline-comparison/wandb_run_verification.json) ·
[Model/data checksum verification](ml/results/ms4/baseline-comparison/model_data_verification.json).

**Limitations:** The final three-model comparison was completed after deployment and was not an automated pre-deployment quality gate. The original logits export manifest recorded the model path but not its checksum at export time. Subsequent verification established that the current model file matches the W&B training artifact and recorded deployment model identity.

## Changes since Milestone 2

Historical MS3 record: the following table describes changes on `milestone3` relative to the graded `milestone2` commit, not the current MS4 deployment. See the MS4 section above for superseding details.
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

For the integrated MS4 submission, Docker Compose is the recommended path. A native backend environment without TensorFlow is suitable for lightweight tests, not a guarantee of CNN serving. See [TESTING.md](docs/TESTING.md) for native test setup and [deployment instructions](mlops/README_DEPLOY.md) for cloud setup.

## Run with Docker:

Prerequisites: Git, Docker Engine/Desktop with Compose v2, and sufficient disk space for the TensorFlow image. Start Docker before running these commands. After the MS4 review branches are integrated:

```bash
git clone https://github.com/LiladharPaudel/AC215_Convert-IQ.git
cd AC215_Convert-IQ
git checkout milestone4
# Linux AMD64 / Intel Mac
docker compose up -d --build
```

Apple Silicon (use this **instead** of the preceding Compose command):

```bash
docker compose -f docker-compose.yml -f docker-compose.amd64.yml up -d --build
```

Open http://localhost:5173 (UI), http://localhost:8000/docs (API). ChromaDB is on host port 8001. Verify the model before trying a sample:

```bash
curl -fsS http://localhost:8000/api/health
```

Expected: `status=ok`, `model_backend=cnn`, `model_version=cnn-k5-a040-T1.01-40ba3cb5`. No `.env`, DVC download or GCP credentials are required for fault prediction. Select a Healthy or Fault sample in the UI, or upload a file from `backend/sample_data/real_candidates/`. If `model_backend=rules`, investigate the startup logs rather than treating the prediction as CNN output.

The optional assistant needs a configured Vertex AI account and indexed corpus. Follow the deployment guide to configure credentials securely, then run the one-off `docker compose run --build --rm rag-index` (use the same Compose files on Apple Silicon). Do not commit credentials. Stop the stack with `docker compose stop` (include the same override if used).

## One command

For MS4 basic prediction the Compose startup above is sufficient. `run_pipeline.sh` is the historical broader development workflow, with optional RAG/ML processing and opt-in training. It is not the Vertex promotion or deployment path. Do not retrain or overwrite model artifacts merely to start the application.

## API

| Method | Path             | Body                          | Returns                                   |
|--------|------------------|-------------------------------|-------------------------------------------|
| GET    | `/api/health`    | –                             | `{status, model_version, model_backend}`                 |
| GET    | `/api/model`     | –                             | model card: classes, input shape, version |
| POST   | `/api/predict`   | multipart file (.json / .csv) | episode diagnosis, see below              |
| POST   | `/api/predict/image` | multipart image           | 501; photo ingestion not implemented      |
| GET    | `/api/rag/status` | –                            | `{available, collection, chunks, embedding_model, reason}`         |
| POST   | `/api/rag/explain` | JSON: verdict, episode, question | cited explanation + retrieved passages |

Run a current `/api/predict` example after starting the CNN service:

```bash
curl -fsS -F 'file=@backend/sample_data/real_candidates/episode_grid_phase_disconnection.json;type=application/json' \
  http://localhost:8000/api/predict
```

The response includes `episode`, `verdict` (label, confidence, alternatives and first fault cycle), `cycles`, `waveform`, `in_distribution`, `inference_ms`, `model_version`, `model_backend` and `taxonomy`. For MS4, require `model_version` = `cnn-k5-a040-T1.01-40ba3cb5` and `model_backend` = `cnn`. The first fault cycle is zero-based. See [API contract](docs/DESIGN.md#6-api-contract) and [live regression instructions](docs/TESTING.md#52-execute-the-live-regression-suite). Confidence and latency are measured at runtime, not copied from the historical MS3 response.

## Testing

Follow [manual testing instructions](docs/TESTING.md) for all commands, dependencies, skipped tests, coverage reports and uncovered code. The following results combine the Nov 27–28 local runs with the subsequent PR #18 CI review and PR #19 ML helper tests:

| Suite | Result | Coverage |
|---|---|---|
| Backend with TensorFlow | 96 passed, 12 live-only skipped | 95.80% (`backend/app`) |
| Backend lightweight CI (PR #18) | 95 passed, 13 skipped | 94.91% (`backend/app`) |
| ML (PR #19) | 50 passed | 68.73% (`ml/modeling`); `train_final_cnn.py` 62% (lightweight tests with fake TensorFlow) |
| Frontend | 36 passed in 9 files | 97.41% statements/lines; 89.01% branches; 70.83% functions |
| Artifact validation | 8 passed (included in Backend count) | Not counted as runtime coverage |
| Real CNN | 1 passed (included in Backend count) | Actual Vertex weights loaded |
| Live API | 12 passed separately in each of four environments | Integration, not unit coverage |
| Playwright E2E | 7 passed | Green in the last verified `milestone4` run before the final README update ([run](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/runs/47198416902)) |

The 12 live-only skips require an active API and were verified separately. Lightweight CI also skips the TensorFlow-specific test. Earlier PR #17 and #18 revisions passed all 16 checks, including E2E; PR #19 reports all eight workflow jobs green. Verify the latest revisions and the final integrated `milestone4` run separately. Coverage is scoped to measured source files; the MS4 calibration script and shell build script are not included in these percentages. See [testing evidence](ml/results/ms4/vertex-fine-leaf-3/testing_verification.json).

### Run the tests

Run these commands from the repository root with Python 3.11, uv, Node.js 24/npm and Docker Compose available. See [TESTING.md](docs/TESTING.md) for the TensorFlow-enabled run, expected counts, coverage scope and troubleshooting.

```bash
# Backend lint and lightweight tests (no running API required)
(cd backend && uv sync --locked && uv run --locked ruff check . && \
  uv run --locked pytest --cov=app --cov-report=term-missing \
  --cov-report=xml --cov-fail-under=50 -rs)

# ML helper tests (no real TensorFlow training)
(cd ml && uv run --no-project --python 3.11 \
  --with numpy --with scikit-learn --with pytest --with pytest-cov \
  python -m pytest modeling -v --cov --cov-report=term --cov-report=xml)

# Frontend lint, unit tests and build
(cd frontend && npm ci && npm run lint && npm run test:coverage && npm run build)
```

Start the local CNN stack using the platform-specific Compose command in [Run with Docker](#run-with-docker) and confirm API health:

```bash
curl -fsS http://localhost:8000/api/health
```

Require `status: ok`, `model_backend: cnn` and
`model_version: cnn-k5-a040-T1.01-40ba3cb5`
before running live API and browser tests:

```bash
(cd backend && API_BASE_URL=http://localhost:8000 EXPECTED_MODEL_BACKEND=cnn \
  uv run --locked pytest tests/integration/test_live_api.py -v -rs)

(cd frontend && npm ci && npx playwright install chromium && \
  BASE_URL=http://localhost:5173 npm run test:e2e)
```

Expect 12 live API tests without skips and seven browser tests. On Linux, install Chromium system dependencies with `npx playwright install --with-deps chromium` if necessary. Stop the local stack using the same Compose files used at startup.

### API image smoke test

After integrating the MS4 model artifacts, build the API image
and verify that the actual CNN loads without falling back to
the rules backend.

The commands below target Linux AMD64, including when using
Docker Desktop emulation on Apple Silicon.

```bash
docker build --platform linux/amd64 -t converteriq-api:ci -f backend/Dockerfile .

docker run --rm --platform linux/amd64 -e MODEL_BACKEND=cnn converteriq-api:ci python -c "from app.serving import load_backend; b = load_backend(); assert type(b).__name__ == 'CnnBackend', b; print('api image OK:', b.version)"
```

The CNN model, scale, temperature and associated serving metadata
must be present as documented in [TESTING.md](docs/TESTING.md).
A successful image build alone does not establish CNN readiness.

### Cloud Run smoke test (optional)

To verify the existing deployed service, without redeploying:

```bash
REPORT_DIR="$(mktemp -d)"
OUT="$REPORT_DIR/cloud-run-curl.txt" bash mlops/smoke_test.sh --backend cnn
echo "Smoke test report: $REPORT_DIR/cloud-run-curl.txt"
```

Confirm the script targets the approved Cloud Run service before
execution. URL discovery requires an authorized gcloud session,
or an explicit service URL can be passed to the script. The smoke
test also requires an available RAG index. The OUT override saves
the report outside the repository to preserve historical MS3 evidence.
Verify the exact model version `cnn-k5-a040-T1.01-40ba3cb5`
in the health and prediction responses; the script checks the
backend and version prefix, not the complete version identifier.
This is a maintainer check and is not required for
credential-free local testing. See
[deployment instructions](mlops/README_DEPLOY.md) and
[TESTING.md](docs/TESTING.md) for the full verification procedure.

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

The backend never trains or downloads model files at startup. The MS4 serving copy is baked into the image; its separate Vertex DVC package is `ml/artifacts/vertex-fine-leaf-3.dvc`. The table above describes the historical training pipeline. `dvc repro train` is not a deployment command.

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
or Vertex AI → Training → Custom jobs in the console. For current model promotion use a separate DVC package and verified serving copy as documented in the MS4 deployment guide; do not overwrite the historical training stage.

First run: job `9125539218792120320`, 3 epochs, `JOB_STATE_SUCCEEDED`, described in `docs/ms3/vertex-job-9125539218792120320.yaml`.

**W&B experiment tracking (MS3).** The CNN training and evaluation workflows were successfully executed on Vertex AI and logged to the team's W&B project (`chingc28-harvard-university/converter-iq`, group `vertex`).

- **Training:** Vertex Custom Job `1440500497428512768`; W&B run `wise-shape-1` (Finished). Completed 70 epochs, with best validation macro-F1 of **0.6567** at epoch 65. Training curves and the CNN model artifact were recorded in W&B. Evidence: [`wandb-run.png`](docs/ms3/wandb-run.png).
- **Reproduction run:** Vertex Custom Job `872159363618308096` (Nov 11, submitted with the `gcloud ai custom-jobs create` command above); W&B run `fine-leaf-3` (Finished). 70 epochs in about 25 minutes of training (33 minutes from submission), best validation macro-F1 **0.6567** at epoch 65 and final validation accuracy 79.2 %, matching `wise-shape-1`. Evidence: [`wandb-run-fine-leaf-3.png`](docs/ms3/wandb-run-fine-leaf-3.png).
- **Evaluation:** Vertex Custom Job `160053236185694208`; W&B run `restful-capybara-2` (Finished). Evaluated 57,639 held-out test samples, achieving **79.64% accuracy** and **0.6557 macro-F1**. Raw and temperature-scaled test metrics were recorded in W&B. Evidence: [`wandb-evaluation.png`](docs/ms3/wandb-evaluation.png).
- **Calibration limitation:** Temperature scaling with T = 1.1395, fitted on the earlier frozen CNN, did not improve calibration for this newly trained model. Test ECE-15 increased from 0.05379 to 0.05572, and NLL increased from 0.38231 to 0.38557. Recalibration would require fitting a new temperature on the new model's validation predictions.

All three Vertex AI Custom Jobs completed successfully. In MS4, the reproduction run `fine-leaf-3` was selected, independently recalibrated, versioned in DVC and deployed. The earlier temperature results above are historical; see the MS4 model lifecycle and evidence for the new temperature and held-out metrics.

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

**Detecting a silent CNN fallback.** If the CNN cannot load on a container, the service keeps answering `200 OK` from the rule-based model, so request and error metrics look normal. The "Predictions by model backend" panel shows it: normally every bar is `cnn`, and any `rules` bar means a fallback. The cause is in the startup log: `jsonPayload.event="model_load" AND jsonPayload.fallback=true` (severity WARNING, with the error). Screenshot: `docs/ms3/monitoring-dashboard.png`; a sample of the structured events as returned by `gcloud logging read` is in `docs/ms3/cloud-logging-predict-events.json`. Historical MS3 observation on the earlier deployed service: p50 ≈ 100 ms, p95 ≈ 350 ms per `/api/predict` call including a cold container.

Locally: `docker compose logs -f api | grep '"event": "predict"'`.

## Deployment: Kubernetes (Milestone 5)

The app runs on Google Kubernetes Engine at http://35.255.157.87. A merge into `main` that changes the app deploys it automatically after the CI checks pass. See the [deployment guide](docs/ms5/DEPLOYMENT.md) and the [scaling demo](docs/ms5/SCALING.md).

## Deployment: Cloud Run

The backend is deployed as `converter-iq-api` in `us-central1`. As verified November 28, revision `converter-iq-api-00003-fah` receives 100% of production traffic. This is the Milestone 4 API deployment. Since Milestone 5, the whole app, including the frontend, runs on Kubernetes (see the section above).

- [Live API docs](https://converter-iq-api-2ceexqz75q-uc.a.run.app/docs)
- [Health](https://converter-iq-api-2ceexqz75q-uc.a.run.app/api/health) and [RAG status](https://converter-iq-api-2ceexqz75q-uc.a.run.app/api/rag/status)
- [Full MS4 build, validation, no-traffic deployment, promotion and rollback instructions](mlops/README_DEPLOY.md)

The current build-only script is `mlops/build_vertex_cloudrun.sh`. It verifies the DVC package, Git-tracked serving copy and recovered RAG artifact before building the AMD64 image. Push and deployment are separate actions. **Do not use the legacy `deploy_backend_cloudrun.sh` or `cloudbuild.yaml` to redeploy the MS4 CNN**: they still reference the previous training artifact. No runtime retraining or DVC download occurs.

The prior revision `converter-iq-api-00002-6bh` is retained for rollback. Do not change traffic simply to run tests. See the deployment guide for authorized rollback and verification.

## Sample episodes and known limitations

**Real samples.** The UI's sample buttons use 8 real Zenodo episodes, one per product category, taken from
the CNN's held-out test split (`backend/sample_data/real_candidates/`, selection in `validation_report.json`).
Each fault episode starts with 15–19 healthy cycles, then 11 fault cycles. Sent to the live CNN, all 8 are
classified into their own category.

**Historical MS3 pre-fault observations (older CNN).** In four of the seven fault episodes (grid phase disconnection, grid disturbance, harmonic
distortion, IGBT / driver fault) the CNN marks the leading cycles healthy and the fault where it starts. In
three (AC grid short circuit, DC bus short circuit, DC bus voltage abnormality) it labels every cycle with the
fault, including the leading healthy ones, at moderate confidence (69–77 %), so the UI timeline is red from
cycle 1. The episode verdict is still correct. For a demo, the grid phase disconnection sample shows the
healthy → fault transition best.

**MS2 synthetic samples (historical CNN observations).** The four episodes directly under `backend/sample_data/` were generated by the
Milestone 2 rule script and are kept for the rules backend and its tests. Against the CNN, `episode_unbalance`
and `episode_harmonics` are classified Healthy: their synthetic distortions are milder than real faults in the
training data.

**8-way calibration.** Temperature scaling is fit on the 48 fault codes; the 8 category probabilities are sums
of those calibrated probabilities and have not been evaluated for calibration on their own.

## Model in the backend

The backend container never trains anything. `backend/app/serving.py` picks one backend at startup:

- `MODEL_BACKEND=cnn`: the Vertex-trained 1D CNN from the verified DVC package in `ml/artifacts/vertex-fine-leaf-3.dvc`, baked from `models/cnn/` with scale and temperature, served through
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

## Who did what

Some earlier commits on this branch carry the placeholder author `Your Name <you@example.com>`. These were attributed to Ching Chiu in the team's MS4 author-attribution update. The repository's `.mailmap` normalizes the recorded author identities for `git log` and `git shortlog` without rewriting commit history. The following summarizes contributions by area, distinguishing initial infrastructure from subsequent model promotion.

- **Ching Chiu** (platform, frontend and integration): DVC setup and pipeline stages, Vertex AI custom job and KFP pipeline, W&B wiring, structured logging and Cloud Monitoring, MS3 evidence and README; MS4 Section B ([PR #16](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/16)): ESLint and Vitest tests, Playwright end-to-end tests, rules-fallback notice, `ci-frontend.yml`, `ci-e2e.yml`, web image build, frontend demo, MS4 PR integration and fresh-clone verification; presentations and study materials.
- **Liladhar Paudel** (deployment infrastructure, backend and CI): initial Cloud Run deployment infrastructure, `serving.py` and API documentation; MS4 Section A ([PR #15](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/15)): Ruff, backend unit and integration tests, coverage, fresh-clone Docker Compose setup, `ci.yml`, `ci-backend.yml`, `ci-ml.yml`, `ci-build.yml`, initial local CNN integration, live API tests and RAG timeouts/retries/logging; ML helper tests and coverage improvements ([PR #19](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/19)).
- **Wenwen Yi** (model development, reliability, model promotion and documentation): model development, calibration, 48-to-8 fault mapping, offline OOD study, W&B instrumentation and real sample episodes; MS4 Vertex-trained `fine-leaf-3` model integration and promotion ([PR #18](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/18)), including validation-only temperature refitting without CNN retraining, DVC packaging and serving metadata, artifact provenance and checksum verification, Vertex artifact validation and real-model regression verification, and Cloud Run promotion to revision `converter-iq-api-00003-fah`; MS4 Section C ([PR #17](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/17)), including `docs/DESIGN.md`, `docs/TESTING.md`, `docs/PROJECT_LINKS.md`, README updates, obsolete notebook cleanup, Decision Tree/Random Forest baseline reruns, retrospective CNN evaluation using saved logits, W&B tracking, model/data verification and model-comparison evidence; review and approval of PR #19; final README CI and presentation-link updates ([PR #25](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/25)).

These contributions describe completed MS4 work; they do not imply that the CNN was retrained during MS4 or that every shared component was developed by only one person.
