# ConverterIQ

[![CI](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/workflows/ci.yml?query=branch%3Amain)

**Fault diagnosis for grid-connected power converters**

Convert-IQ · AC215 / CSCI E-115 · Fall 2026 · Milestone 5 · Ching Chiu, Wenwen Yi and Liladhar Paudel

[Open ConverterIQ](http://35.255.157.87) · [API reference](backend/API.md) · [System design](docs/DESIGN.md) · [Folder overview](docs/DESIGN.md#7-code-organization-and-ownership) · [Tests](docs/TESTING.md) · [Evidence](docs/PROJECT_LINKS.md) · [Final presentation](docs/ConverterIQ_Milestone_5_Presentation.pdf)

ConverterIQ helps an engineer investigate a recorded three-phase current waveform. Upload a JSON or CSV recording to see the likely fault category, replay the signal cycle by cycle and inspect confidence and alternative predictions. The optional assistant retrieves passages from our [reference documents](docs/DESIGN.md#5-rag-data-flow-and-sequence) to explain the result.

## Try a sample

1. Open the [GKE application](http://35.255.157.87) and select **Healthy / Normal Operation** to see a normal recording.
2. Select **Harmonic Distortion**. Compare the waveform with the healthy recording and inspect the predicted category and confidence.
3. If the assistant is available, ask “What might cause this distortion, and which sources support that explanation?” Check the cited passages against the waveform.

The public demo uses HTTP. Use the bundled samples for the demo and keep sensitive recordings on a trusted local system.
## Dataset and sample recordings

José Manuel García Campos, Abraham Marquez Alcaide, Alejandro Letrado Castellanos, Ramon Portillo and Jose I. Leon published the [Power Converter Fault Diagnosis Dataset](https://zenodo.org/records/20484338) on Zenodo (2026, v1) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The authors simulated a 2 MW converter on a real-time hardware-in-the-loop simulator. We used the three-phase current measurements (`id_mea = 2`) and split the data by experiment. The eight [demo recordings](backend/sample_data/real_candidates/) come from the held-out test split and were excluded from training. The [model evaluation](ml/modeling/README.md) covers 57,639 simulated test cycles. Performance on field recordings remains unverified.

## Run it locally

Install Git and start Docker with Compose v2. Reserve ports 5173, 8000 and 8001 for the web app, API and ChromaDB. The repository includes the CNN package for local prediction. You can run the prediction demo without cloud credentials or a training dataset.

```bash
git clone https://github.com/LiladharPaudel/AC215_Convert-IQ.git
cd AC215_Convert-IQ
```

On Linux AMD64 or an Intel Mac, run

```bash
docker compose up -d --build
```

On Apple Silicon, use the AMD64 override

```bash
docker compose -f docker-compose.yml -f docker-compose.amd64.yml up -d --build
```

Once the API is ready, open the [local app](http://localhost:5173) or [interactive API docs](http://localhost:8000/docs). From the repository root, check the backend and submit a sample.

```bash
curl -fsS http://localhost:8000/api/health
curl -fsS -F 'file=@backend/sample_data/real_candidates/episode_grid_phase_disconnection.json;type=application/json' \
  http://localhost:8000/api/predict
```

Check that `status` is `ok`, `model_backend` is `cnn` and `model_version` matches [the serving metadata](models/cnn/metadata.json). If the backend reports `rules`, inspect the API startup logs before interpreting the results. The sample should return **Grid Phase Disconnection** in `verdict.label`.

The optional assistant requires Vertex AI access and an indexed corpus. See the [assistant setup](backend/app/rag/README.md) and check `/api/rag/status` before testing explanations. To stop the stack, use `docker compose stop` with the same Compose files you used to start it.

## Input format

Either the raw Zenodo export (a JSON list of records with a 60-value
`mea_value`: 20 samples × 3 phases, phase-major) or a CSV with 60 numeric
columns per row. Records with other lengths are rejected with a 422 and a
message saying what was found.

## API

| Method | Path             | Body                          | Returns                                   |
|--------|------------------|-------------------------------|-------------------------------------------|
| GET    | `/api/health`    | –                             | `{status, model_version, model_backend}`                 |
| GET    | `/api/model`     | –                             | model card: classes, input shape, version |
| POST   | `/api/predict`   | multipart file (.json / .csv) | episode diagnosis and OOD result              |
| POST   | `/api/predict/image` | multipart image           | 501; photo ingestion not implemented      |
| GET    | `/api/rag/status` | –                            | `{available, collection, chunks, embedding_model, reason}`         |
| POST   | `/api/rag/explain` | JSON: verdict, episode, question | cited explanation + retrieved passages |

## How to interpret a diagnosis

The 1D CNN processes each grid cycle as 20 time steps across three phases. It predicts 48 original codes, including healthy operation. The application sums probabilities into eight categories for display.

The out-of-distribution (OOD) check flags an episode when more than half its cycles exceed the fitted energy threshold. A warning leaves the prediction intact. If the threshold is missing or incompatible, the API returns `ood: null`. It rejects entirely zero recordings before inference with HTTP 422.

## Known issues and limitations

- **Confidence.** Check the waveform and any input warnings before acting, even when confidence is high. The team evaluated calibration on the 48 original codes. Calibration of the eight displayed categories remains unverified.
- **Missed warnings.** In [synthetic tests](ml/ms5/ood_stress_results.csv), the OOD check flagged 24.24% of phase-B dropout cycles, compared with 63.14% for A and 76.37% for C. A recording can pass this check and still contain a fault.
- **Uploads and history.** Use JSON or CSV. The image endpoint returns HTTP 501. Reloading the page clears the diagnosis history.
- **Availability.** The demo normally runs one replica per service. A restart can briefly interrupt access.

## Deployment and monitoring

The public application runs on Google Kubernetes Engine. nginx serves the React interface and forwards `/api/` requests to FastAPI inside the cluster. The [health endpoint](http://35.255.157.87/api/health) reports the serving backend and version. Interactive `/docs` is available locally. [Cloud Run](mlops/README_DEPLOY.md) remains a backup API through grading.

After CI passes, a push to `main` deploys changes that match the [deployment paths](.github/workflows/ci.yml). These include every file under `backend/` and `mlops/`, including documentation. Coordinate releases with the team. Start with the [deployment guide](docs/ms5/DEPLOYMENT.md) for prerequisites, release checks and rollback limits. The [scaling demo](docs/ms5/SCALING.md) documents the commands and results for scaling the API from one replica to three and back to one.

The [monitoring guide](mlops/monitoring/README.md) covers request volume, prediction backend, latency, uptime and the critical fallback alert. A synthetic log opened an incident while the CNN continued to serve traffic. The incident closed automatically. The team attached the email channels after the drill, so delivery remains untested.

## How a model reaches production

Training-code or data-pointer changes can trigger the [ML workflow](docs/ms5/ML_WORKFLOW.md). Vertex AI runs preprocessing, training and evaluation. A common export script produces candidate and live logits on the same DVC-pinned validation split. The [quality gate](ml/ms5/model_quality_gate/README.md) checks macro-F1, calibration error and recall for every class against the live and frozen references.

The 70-epoch candidate improved validation macro-F1 from 0.6567 to 0.6591. Calibration error rose from 0.0522 to 0.0550 and eight classes missed their recall floors. The gate rejected it and the live model stayed in place.

A passing candidate receives a refitted OOD threshold. With promotion enabled, the workflow opens a review PR into `milestone5`. A subsequent merge into `main` releases the approved change. The team tested this path through PR creation and CI using the live model. [Dry-run PR #55](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/55) was closed without merging. See the [gate reports](ml/results/ms5/gate-runs/README.md).

## Tests and evidence

CI runs backend and live API tests on every pull request, including documentation-only changes. The live suite starts after lint and backend tests pass with at least **70% coverage** of `backend/app`. Confirm that all 12 live API tests pass without skips. The ML modeling and frontend coverage thresholds remain at 50%.

See the [testing guide](docs/TESTING.md) for local and browser tests, CI artifacts and coverage gaps. The [evidence index](docs/PROJECT_LINKS.md) lists the measured results and scope of each run.

### Run the tests

Run these commands from the repository root with Python 3.11, uv, Node.js 24/npm and Docker Compose available. See [TESTING.md](docs/TESTING.md) for the TensorFlow-enabled run, expected counts, coverage scope and troubleshooting.

```bash
# Backend lint and lightweight tests (no running API required)
(cd backend && uv sync --locked && uv run --locked ruff check . && \
  uv run --locked pytest --cov=app --cov-report=term-missing \
  --cov-report=xml --cov-fail-under=70 -rs)

# ML helper tests (no real TensorFlow training)
(cd ml && uv run --no-project --python 3.11 \
  --with numpy --with scikit-learn --with pytest --with pytest-cov \
  python -m pytest modeling -v --cov --cov-report=term --cov-report=xml)

# Frontend lint, unit tests and build
(cd frontend && npm ci && npm run lint && npm run test:coverage && npm run build)
```

Start the local CNN stack using the platform-specific Compose command in [Run it locally](#run-it-locally) and confirm API health:

```bash
curl -fsS http://localhost:8000/api/health
```

Require `status: ok`, `model_backend: cnn` and
a `model_version` that matches [the serving metadata](models/cnn/metadata.json)
before running live API and browser tests.

```bash
(cd backend && API_BASE_URL=http://localhost:8000 EXPECTED_MODEL_BACKEND=cnn \
  uv run --locked pytest tests/integration/test_live_api.py -v -rs)

(cd frontend && npm ci && npx playwright install chromium && \
  BASE_URL=http://localhost:5173 npm run test:e2e)
```

Expect 12 live API tests without skips and seven browser tests. On Linux, install Chromium system dependencies with `npx playwright install --with-deps chromium` if necessary. Stop the local stack using the same Compose files used at startup.

### API image smoke test

Build the API image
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

## Who did what

| Contributor | Main contributions |
| --- | --- |
| Ching Chiu | Frontend and browser tests, data versioning, Vertex AI pipelines, automated retraining, gate integration and promotion dry runs. |
| Liladhar Paudel | Backend and integration tests, CI, GKE deployment, automatic releases, scaling demonstration and deployment instructions. |
| Wenwen Yi | CNN development and evaluation, calibration, fault mapping, per-class release criteria, OOD checks, Node.js 24 migration, GKE monitoring and project documentation. |

## Reproducing the model and earlier milestones

The [training pipeline](ml/pipeline/pipeline.py) runs preprocessing, baselines, CNN training and evaluation. See the [ML workflow](docs/ms5/ML_WORKFLOW.md) for the validation split, promotion criteria and dry run. The [modeling guide](ml/modeling/README.md) separates the historical test results from the MS5 validation results. The [MS4 README](https://github.com/LiladharPaudel/AC215_Convert-IQ/blob/1ccebb3bb8ce0d19d994797c43a6be839a62bf10/README.md) records the original training and Cloud Run commands.

<details>
<summary>Data versioning and historical model comparison</summary>

## Data versioning (DVC + GCS)

DVC tracks the raw data, processed arrays and training outputs. Git stores the pointers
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
git checkout "${COMMIT:?Set COMMIT to the desired revision}" && dvc checkout
```

The backend never trains or downloads model files at startup. The MS4 serving copy is baked into the image; its separate Vertex DVC package is `ml/artifacts/vertex-fine-leaf-3.dvc`. The table above describes the historical training pipeline. `dvc repro train` is not a deployment command.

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

</details>

<details>
<summary>Milestone 2 and 3 evidence and earlier team contributions</summary>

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
- Selection of simulated test episodes: `backend/sample_data/real_candidates/validation_report.json`
- Model reliability (calibration, OOD study): `ml/results/ms3/`, `docs/MS3_MODEL_RELIABILITY.md`

### Contributions through Milestone 4

Some earlier commits on this branch carry the placeholder author `Your Name <you@example.com>`. These were attributed to Ching Chiu in the team's MS4 author-attribution update. The repository's `.mailmap` normalizes the recorded author identities for `git log` and `git shortlog` without rewriting commit history. The following summarizes contributions by area, distinguishing initial infrastructure from subsequent model promotion.

- **Ching Chiu** (platform, frontend and integration): DVC setup and pipeline stages, Vertex AI custom job and KFP pipeline, W&B wiring, structured logging and Cloud Monitoring, MS3 evidence and README; MS4 Section B ([PR #16](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/16)): ESLint and Vitest tests, Playwright end-to-end tests, rules-fallback notice, `ci-frontend.yml`, `ci-e2e.yml`, web image build, frontend demo, MS4 PR integration and fresh-clone verification; presentations and study materials.
- **Liladhar Paudel** (deployment infrastructure, backend and CI): initial Cloud Run deployment infrastructure, `serving.py` and API documentation; MS4 Section A ([PR #15](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/15)): Ruff, backend unit and integration tests, coverage, fresh-clone Docker Compose setup, `ci.yml`, `ci-backend.yml`, `ci-ml.yml`, `ci-build.yml`, initial local CNN integration, live API tests and RAG timeouts/retries/logging; ML helper tests and coverage improvements ([PR #19](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/19)).
- **Wenwen Yi** (model development, reliability, model promotion and documentation): model development, calibration, 48-to-8 fault mapping, offline OOD study, W&B instrumentation and selection of simulated test episodes; MS4 Vertex-trained `fine-leaf-3` model integration and promotion ([PR #18](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/18)), including validation-only temperature refitting without CNN retraining, DVC packaging and serving metadata, artifact provenance and checksum verification, Vertex artifact validation and real-model regression verification, and Cloud Run promotion to revision `converter-iq-api-00003-fah`; MS4 Section C ([PR #17](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/17)), including `docs/DESIGN.md`, `docs/TESTING.md`, `docs/PROJECT_LINKS.md`, README updates, obsolete notebook cleanup, Decision Tree/Random Forest baseline reruns, retrospective CNN evaluation using saved logits, W&B tracking, model/data verification and model-comparison evidence; review and approval of PR #19; final README CI and presentation-link updates ([PR #25](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/25)).

These contributions describe completed MS4 work; they do not imply that the CNN was retrained during MS4 or that every shared component was developed by only one person.

</details>
