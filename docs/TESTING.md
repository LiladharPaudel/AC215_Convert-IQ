# ConverterIQ — Testing strategy and manual test instructions

## 1. Test scope and prerequisites

Use sections 3–6 for local tests and section 7 for an optional check of the deployed API. The local suites run independently of GKE. See [MS5 evidence](PROJECT_LINKS.md#milestone-5) for release checks, the model gate and monitoring results. Record the commit and environment with each result.

Required tools: Git, Python 3.11 and [uv](https://docs.astral.sh/uv/); Node.js 24 and npm for native frontend tests; Docker with Compose v2 for live API, browser and image tests. The CNN serving artifacts are tracked in `models/cnn/`, so ordinary local prediction and the automated tests do not require DVC pull, GCP credentials, W&B or a training dataset. Real Gemini calls require authorized Vertex access and a populated index; see [deployment instructions](../mlops/README_DEPLOY.md). Do not commit credentials.

| Test layer | Location | Tool / scope |
|---|---|---|
| Backend unit | `backend/tests/unit/` | pytest; parsing, rules, CNN serving, RAG helpers and robustness (mocked external calls) |
| Backend integration | `backend/tests/integration/test_api.py`, `test_observability.py` | pytest / HTTPX; routes and structured logging |
| Artifact/build validation | `backend/tests/unit/test_vertex_artifacts.py` | pytest; checksums, version consistency and rejection of invalid build inputs; isolated temporary fixtures, no real Docker invocation |
| Real CNN | `backend/tests/unit/test_serving.py::test_real_cnn_artifact` | pytest + TensorFlow; actual Vertex serving files and inference, not a fake model |
| Live API | `backend/tests/integration/test_live_api.py` | pytest / HTTPX; actual API/CNN, invalid input and eight labeled simulated episodes from the held-out test split |
| ML | `ml/modeling/test_*.py` | pytest; preprocessing, metrics, calibration, mapping, validation, baseline training helpers, CNN training helpers (fake TensorFlow), mocked W&B |
| Frontend | `frontend/src/**/*.test.{js,jsx}` | Vitest, React Testing Library, jsdom; nine files |
| Browser system tests | `frontend/e2e/diagnosis.spec.js`, `bad-file.spec.js` | Playwright Chromium; seven user-flow tests |
| Independent builds | `.github/workflows/ci-build.yml` | Docker; independently build and smoke-check ML, API and web images |

Unit tests check isolated functions and components. Integration tests check interactions, including the actual model and API; system tests exercise the browser against the live stack. A smoke test establishes basic operation, not comprehensive behavior. Code coverage measures executed source statements/lines (and for frontend also branches/functions), not prediction accuracy or calibration quality.

## 2. Measured results and acceptance criteria

The MS5 requirement is **at least 70% line coverage for the API and backend**. Record coverage for `backend/app` from the backend pytest job. The separate live API job checks the running service. It does not add its requests to the unit job's coverage file.

| Check | Recorded result | Scope |
| --- | --- | --- |
| Backend coverage | [CI #165](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/runs/49073730750) covered 809 of 847 statements (95.51%) | See [section 9](#9-uncovered-code-and-limitations) for the remaining 38 statements. |
| GKE release | [CI #131](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/runs/48934189027) passed all 12 live API checks | Deployment after merge to `main`. |
| Frontend | 38 tests across nine files, 97.26% lines and statements, 88.17% branches, 70.83% functions | Local Node.js 24 validation for [#40](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/40). |
| Browser | [Node.js 24 CI](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/runs/48916990287) passed seven Playwright cases | Chromium against the Compose stack. |
| Model checks | [Two retrains rejected, one dry run passed](../ml/results/ms5/gate-runs/README.md) | These runs exercise the release policy separately from code coverage. |

Each row records a specific run. For the submitted revision, use section 8.1 to check the commit, job outcomes and skip reasons. The [MS4 results](../ml/results/ms4/vertex-fine-leaf-3/testing_verification.json) remain available for comparison.

## 3. Run tests manually — Backend and ML (no Docker required)

Run the commands in each subsection from the repository root unless noted. Stop on unexpected failures. Keep the local API stopped for the isolated coverage run, or use the explicit live suite in section 5.

### 3.1 Backend: reproduce lightweight CI

```bash
cd backend
uv sync --locked
uv run --locked ruff check .
uv run --locked pytest --cov=app --cov-report=term-missing \
  --cov-report=xml --cov-fail-under=70 -rs \
  --junitxml=backend-tests.xml
cd ..
```

Inspect the terminal for failures and skip reasons; inspect `backend/coverage.xml` for coverage. The live test module skips if its API is unavailable, and the real CNN test skips if TensorFlow is missing. These skips are not evidence of passing tests. Run the corresponding separate tests below.

To run just unit-directory tests or just the eight new artifact tests:

```bash
(cd backend && uv run --locked pytest tests/unit -v -rs)
(cd backend && uv run --locked pytest tests/unit/test_vertex_artifacts.py -v)
```

The eight artifact tests check the three serving files' MD5, SHA-256 and size, model-version consistency with metadata, Compose and DVC pointer, and four invalid-input cases. The latter invoke the actual build script on temporary files and expect the corresponding rejection message (`MODEL_CONTENT_MISMATCH`, `TEMPERATURE_MISMATCH`, `DVC_HASH_MISMATCH`, `RAG_CHECKSUM_MISMATCH`). No registry or real Docker access is necessary. This suite does not add build-script statements to `app/` coverage.

### 3.2 Real CNN and full Backend coverage with TensorFlow

On the tested Apple Silicon Mac, the following temporary uv environment successfully ran the real model without modifying the backend dependency lock file:

```bash
cd backend
KERAS_BACKEND=tensorflow uv run --locked --managed-python --python 3.11 \
  --with 'tensorflow==2.21.0' --with 'keras==3.15.1' \
  pytest tests/unit/test_serving.py::test_real_cnn_artifact -v -rs \
  --junitxml=real-cnn-test.xml
```

Expect **1 passed**, not skipped. The test loads the serving model, scale, temperature and mapping; verifies the model version and temperature; and exercises a 40-cycle episode with valid class labels, confidences and 48-class fault IDs. TensorFlow wheel availability varies by architecture. On Linux AMD64 the deployed image uses `tensorflow-cpu==2.21.0`; a compatible environment is required.

In the same `backend/` directory, run coverage with TensorFlow enabled:

```bash
KERAS_BACKEND=tensorflow uv run --locked --managed-python --python 3.11 \
  --with 'tensorflow==2.21.0' --with 'keras==3.15.1' \
  pytest --cov=app --cov-report=term-missing --cov-report=xml \
  --cov-fail-under=70 -rs --tb=short --junitxml=backend-final-tests.xml
cd ..
```

Verify that the real CNN test ran and inspect any live-only skips. Run the live suite separately in section 5.2. Preserve `backend/coverage.xml` if comparing runs because subsequent coverage runs overwrite it. The real CNN test executes genuine inference and is an integration check even though it lives in the unit-test directory.

### 3.3 ML modeling tests

```bash
cd ml
uv run --no-project --python 3.11 \
  --with numpy --with scikit-learn --with pytest --with pytest-cov \
  python -m pytest modeling -v --cov --cov-report=term --cov-report=xml \
  --junitxml=ml-tests.xml
cd ..
```

MS4 PR #19 recorded 50 passed and 68.73% coverage. For this checkout, inspect `ml/coverage.xml`. `ml/pyproject.toml` sets the coverage scope to `modeling`, excludes test files, and enforces the 50% floor. The CNN helper tests use a fake TensorFlow module to verify scaling, class weighting, layer configuration and callback behavior; this lightweight command does not execute the real training loop. It does not measure coverage of `ml/ms4/compare_temperatures.py`.

## 4. Run tests manually — Frontend (no API required for unit tests)

```bash
cd frontend
npm ci
npm run lint
npm run test
npm run test:coverage
npm run build
cd ..
```

Compare the observed test count and coverage to the Node.js 24 run in section 2. `frontend/coverage/` contains the report. Vite uses V8 coverage and enforces 50% across statements, branches, functions and lines. The production web image build is separate from these tests.

If Node/npm is not installed on the host, the unit/lint/build commands can also be run in a temporary Node 24 Docker environment. The following is an alternative build recipe (the November 27 unit-test run used a local Docker test image; this exact recipe has not been rerun):

```bash
docker build -t converter-iq-ms4-frontend-test:local -f - frontend <<'DOCKERFILE'
FROM node:24-alpine
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
DOCKERFILE
docker run --rm converter-iq-ms4-frontend-test:local \
  sh -ec 'npm run lint && npm run test:coverage && npm run build'
```

This alternative prints coverage to the terminal. Use the native path or CI artifacts when persistent HTML coverage files are required. Browser E2E requires Playwright and the live stack (section 6).

## 5. Run tests manually — Local stack and live API

### 5.1 Start the application

With Docker running, use the command appropriate to the platform:

```bash
# Linux AMD64 / Intel Mac
docker compose up -d --build
```

```bash
# Apple Silicon: the pinned Linux tensorflow-cpu wheel is AMD64-only
docker compose -f docker-compose.yml -f docker-compose.amd64.yml up -d --build
```

Open <http://localhost:5173> (frontend), <http://localhost:8000/docs> (Swagger) and check the API:

```bash
curl -fsS http://localhost:8000/api/health
```

Wait until the API is ready. Require `status: ok`, `model_backend: cnn` and a `model_version` matching [the checked-out metadata](../models/cnn/metadata.json). The rules fallback is not acceptable for validating this CNN. A fresh clone can predict without cloud credentials. The Assistant is normally unavailable until its index is populated and authorized Vertex access configured.

### 5.2 Execute the live regression suite

```bash
(cd backend && API_BASE_URL=http://localhost:8000 EXPECTED_MODEL_BACKEND=cnn \
  uv run --locked pytest tests/integration/test_live_api.py -v -rs \
  --junitxml=live-api-tests.xml)
```

Require **12 passed, no skips**: health, a 40-cycle sample prediction, malformed input HTTP 422, CNN backend, and classification of eight [simulated test episodes](../README.md#dataset-and-sample-recordings). The test module explicitly skips if no API answers, so inspect counts, not just the process exit code.

### 5.3 Manual API and UI acceptance checks

From the repository root:

```bash
curl -fsS -F 'file=@backend/sample_data/real_candidates/episode_healthy.json;type=application/json' \
  http://localhost:8000/api/predict
curl -fsS -F 'file=@backend/sample_data/real_candidates/episode_ac_grid_short_circuit.json;type=application/json' \
  http://localhost:8000/api/predict
```

| Manual action | Expected result |
|---|---|
| Open frontend, select/upload `episode_healthy.json` from `backend/sample_data/real_candidates/` | Healthy / Normal Operation; 20-cycle timeline; model version visible in results |
| Upload `episode_ac_grid_short_circuit.json` from same folder | AC Grid Short Circuit; 30-cycle timeline; confidence and alternatives shown |
| Pause waveform playback and click a timeline bar | Current cycle and displayed features update |
| Open History, then reopen a diagnosis | Previous analysis opens during this session (history is not durable storage) |
| Upload malformed JSON with a `mea_value` containing only three values, or a non-JSON file | Visible error; upload screen remains usable |
| Upload a single JSON record containing 60 zeros in `mea_value` | HTTP 422. A zero cycle alone does not invalidate a longer nonzero episode. |
| Inspect `ood` on a CNN sample | Check the method, threshold, fraction and warning flag. A null value means the screen was unavailable. |
| Observe Assistant on fresh credential-free clone | Knowledge-base-unavailable message; CNN prediction still works |

The healthy and short-circuit uploads were manually checked on November 27. Other rows describe acceptance checks to reproduce, not additional newly observed results. Review the waveform and input warnings even when the displayed confidence is high. A high score can accompany an incorrect prediction.

## 6. Run tests manually — Browser E2E

Keep the local stack from section 5 running and use a separate terminal:

```bash
cd frontend
npm ci
npx playwright install chromium
# On Linux, use `npx playwright install --with-deps chromium` if system dependencies are missing.
BASE_URL=http://localhost:5173 npm run test:e2e
cd ..
```

Expect seven passing Chromium tests. They cover API online status, sample verdict and 29-cycle timeline, healthy verdict, history reopening, malformed input, non-JSON input and empty history. The Playwright config uses the list reporter locally and HTML/GitHub reporters in CI. To generate a local HTML report, run `BASE_URL=http://localhost:5173 npm run test:e2e -- --reporter=html` from `frontend/`; view it with `npx playwright show-report`.

After live tests finish, stop only your local project (use the same Compose file combination as startup):

```bash
docker compose stop
# Apple Silicon alternative:
# docker compose -f docker-compose.yml -f docker-compose.amd64.yml stop
```

Do not delete shared volumes or stop Cloud Run as part of testing.

## 7. Optional cloud API and RAG verification (no redeployment)

The default URL below checks the GKE demo. Run only with the team's approval for live tests. Use the bundled samples. The optional assistant request uses Vertex AI quota. The MS4 Cloud Run service is the backup API. Verify its model and settings separately if testing that environment.

```bash
CLOUD_URL=http://35.255.157.87
curl -fsS "$CLOUD_URL/api/health"
curl -fsS "$CLOUD_URL/api/rag/status"
(cd backend && API_BASE_URL="$CLOUD_URL" EXPECTED_MODEL_BACKEND=cnn \
  uv run --locked pytest tests/integration/test_live_api.py -v -rs)
```

Compare the backend and version with [serving metadata](../models/cnn/metadata.json). Require 12 live tests with no skips. Check the index and embedding model separately before testing the assistant. For the packaged index, compare the returned source names with the [two indexed reference documents](DESIGN.md#5-rag-data-flow-and-sequence). This does not by itself verify retrieval or generation. For a real RAG request, use the approved candidate or service URL as `BASE_URL` below:

```bash
cd backend
BASE_URL="$CLOUD_URL" uv run --locked python - <<'PY'
import os
from pathlib import Path
import httpx

base = os.environ['BASE_URL'].rstrip('/')
sample = Path('sample_data/real_candidates/episode_ac_grid_short_circuit.json')
r = httpx.post(base + '/api/predict', files={'file': (sample.name, sample.read_bytes(), 'application/json')}, timeout=60)
r.raise_for_status()
p = r.json()
assert p['model_backend'] == 'cnn'
import json
assert p['model_version'] == json.loads(Path('../models/cnn/metadata.json').read_text())['model_version']
request = {'verdict': p['verdict'], 'episode': p['episode'], 'in_distribution': p['in_distribution'], 'question': 'Explain this fault and the evidence supporting the diagnosis, citing the retrieved sources.', 'k': 5}
r = httpx.post(base + '/api/rag/explain', json=request, timeout=180)
r.raise_for_status()
result = r.json()
assert result['answer'].strip()
assert len(result['passages']) == 5
print(result['model'], result['latency_ms'], len(result['passages']))
print(result['answer'])
for passage in result['passages']:
    print(passage['source'], passage['chunk_index'], passage['distance'])
PY
cd ..
```

Inspect the citations and passages for relevance. A successful response only establishes that the retrieval and generation path worked for that request. See the [monitoring evidence](PROJECT_LINKS.md#input-screening-and-service-monitoring) for the separate synthetic alert drill.

## 8. Continuous integration and coverage artifacts

```mermaid
flowchart TD
    Push[Push or pull request] --> CI[ci.yml]
    CI --> B[ci-backend.yml: Ruff and pytest]
    B --> L[Live API: Compose and real CNN]
    CI --> M[ci-ml.yml: Ruff and lightweight pytest]
    CI --> F[ci-frontend.yml: ESLint, Vitest and build]
    CI --> E[ci-e2e.yml: Compose and Playwright]
    CI --> D[ci-build.yml: independent image matrix]
    D --> DM[ML image]
    D --> DA[API image]
    D --> DW[Web image]
```

The [CI workflow](../.github/workflows/ci.yml) runs backend and live API tests on every pull request, including documentation-only changes. The [backend workflow](../.github/workflows/ci-backend.yml) runs Ruff and pytest first. If both pass and coverage of `backend/app` reaches 70%, the live API job starts the Docker Compose stack. Confirm that all 12 live tests passed without skips.

On pushes, backend selection still depends on changes to backend inputs or workflows. ML, frontend, browser tests and image builds keep their own path filters. Browser tests wait for the frontend job and can also run when a backend-only change skips that job. For a full test run without deployment, dispatch CI manually with `deploy` unchecked.

[Application deployment](../.github/workflows/cd-gke.yml) follows passing checks on qualifying changes to `main`. Deployment is skipped on pull requests. [Model retraining](ms5/ML_WORKFLOW.md) uses a separate workflow triggered by matching pushes to `milestone5` or `main` or by manual dispatch. The `candidate=live` mode skips training. A passing dry run with promotion enabled opens a review PR that should be closed without merging.

### 8.1 Find coverage in GitHub Actions

1. Open [Actions](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/workflows/ci.yml). Match the run to the branch, event and commit being reviewed. Check the job list for skips.
2. Inspect the job summaries, then open the corresponding test steps to see failures, skipped tests and missing lines. The table identifies the reports available from jobs that ran.
3. Open **Live API tests (docker compose)** and confirm all 12 live tests ran. A skip caused by an unavailable API is a gap in evidence. Check the browser report separately when E2E ran.

| Job | Measured scope | Report |
| --- | --- | --- |
| [Backend](../.github/workflows/ci-backend.yml) | `backend/app`, MS5 minimum 70% | `backend-coverage` contains `coverage.xml` |
| [ML](../.github/workflows/ci-ml.yml) | `ml/modeling` excluding tests, minimum 50% | `ml-coverage` contains `coverage.xml` |
| [Frontend](../.github/workflows/ci-frontend.yml) | Configured `src` scope, 50% each for statements, branches, functions and lines | `frontend-coverage` includes HTML and LCOV |
| [Browser](../.github/workflows/ci-e2e.yml) | End-to-end behavior | `playwright-report` |

The ML helper coverage figure excludes `ml/ms5/`. Review the [gate reports](../ml/results/ms5/gate-runs/README.md) and the [OOD stress test](../ml/ms5/ood_stress_results.csv) for evidence about those workflows.

To inspect the backend result from section 2 with GitHub CLI, run the following from the repository root. For a new review, replace the example ID with the run for the PR commit.

```bash
gh run view 49073730750 --json headSha,event,status,conclusion,jobs
gh run view 49073730750 --log | grep -E 'backend / Lint and test.*(TOTAL|Total coverage)'
```

**Interpretation and gates:** pytest-cov measures executed statements within the selected Python source scope; missed statements reduce coverage. Vitest/V8 reports statements, branches, functions and lines separately. A skipped test has not executed its assertions; a passing test does not imply all code paths were exercised. Backend uses `--cov-fail-under=70` in its workflow; ML uses `fail_under = 50` in [ml/pyproject.toml](../ml/pyproject.toml); frontend uses `thresholds` in [frontend/vite.config.js](../frontend/vite.config.js). Each threshold is intended to fail the corresponding test command when unmet. The frontend CI uses `tee` to capture output, so propagation of a failing test command through that pipeline depends on shell pipeline failure handling; verify this when changing the workflow. Coverage is neither classification accuracy nor evidence that full CNN training was tested. The 70% API/backend minimum is the Milestone 5 requirement; the project additionally configures ML and frontend minimums.

### 8.2 Linting configuration and CI execution

The backend and ML jobs use Ruff. The frontend job uses ESLint. Each job runs lint before its tests.

| Component | Configuration and enabled checks | CI execution |
|---|---|---|
| Backend (Python) | [backend/pyproject.toml](../backend/pyproject.toml), `[tool.ruff.lint]`, `select = ["E4", "E7", "E9", "F", "I"]`: selected pycodestyle import/statement/runtime-related errors, Pyflakes checks (e.g. undefined names and unused imports), and import ordering. Ruff is a dev dependency. | [ci-backend.yml](../.github/workflows/ci-backend.yml): working directory `backend`, `uv sync --locked`, then `uv run ruff check .`, before pytest. Lint violations make the lint command fail. |
| Frontend (JavaScript/React) | [frontend/eslint.config.js](../frontend/eslint.config.js): ESLint recommended rules plus React and React Hooks recommended rules, ECMAScript 2022 modules/JSX, browser/Node globals and Vitest globals in test files. Unused variables/arguments are errors except names starting with `_`; unknown React properties are errors except `capture`; `react/react-in-jsx-scope` and `react/prop-types` are disabled. Build, dependency, coverage and test-report directories are ignored. | [frontend/package.json](../frontend/package.json): `lint` runs `eslint . --max-warnings 0`. [ci-frontend.yml](../.github/workflows/ci-frontend.yml) installs locked dependencies with `npm ci`, runs `npm run lint`, then tests and build. Warnings as well as errors can fail lint. |
| ML (Python) | [ml/pyproject.toml](../ml/pyproject.toml) selects E4, E7, E9, F and I and excludes `ms3` and `experiments`. | [ci-ml.yml](../.github/workflows/ci-ml.yml) runs Ruff before the lightweight pytest suite. |

Reproduce lint locally without training, Docker or cloud credentials (from the repository root):

```bash
(cd backend && uv sync --locked && uv run --locked ruff check .)
(cd ml && uvx --from "ruff>=0.17.5" ruff check .)
(cd frontend && npm ci && npm run lint)
```

### 8.3 Review the release

- Match the CI run to the revision under review. Check the coverage scopes, thresholds and skip reasons in section 8.1.
- Reproduce the lint commands in section 8.2 and identify the rules behind any failures.
- Trace the [data flow](DESIGN.md#32-end-to-end-data-flow) from training through promotion to inference. Compare the deployed version with the release commit.
- Review the [deployment checks and rollback instructions](ms5/DEPLOYMENT.md), [scaling evidence](ms5/SCALING.md) and [GKE monitoring drill](../mlops/monitoring/README.md).

## 9. Uncovered code and limitations

| Scope | Remaining uncovered code / limitations |
|---|---|
| Backend, CI [run #165](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/runs/49073730750) (Dec 13) | **95.51% coverage, above the required 70%.** 38 of 847 statements not executed by the unit tests. `main.py` (84%): `rag_explain` (building the context, the answer and the error response), the file-size error in `predict`, and one branch in `_aggregate`. `serving.py` (90%): `from_env` and the end of `load_backend` (loading the real CNN, which needs TensorFlow; the API image build in CI checks that it loads), and error checks in `episode_to_cycles`, `__init__`, `_logits` and `load_ood_threshold`. `observability.py` (92%): the trace and stack-trace fields in `format`, and the unhandled-error path in `_request_logging`. One line each in `features.py` (`distortion`), `model.py` (`classify`) and `rag/cli.py` (the script entry point). All other backend modules are at 100%. |
| ML (MS4 reference) | 111 of 355 statements not executed; `evaluate.py` 45% (57–113, 117); `inference.py` 65% (91–108, 129, 182–205, 209); `train_baselines.py` 98% (126); `train_final_cnn.py` 62% (149–274, 278); mapping and W&B helpers 100%. Full TensorFlow training is outside lightweight execution but counted in the denominator. |
| Frontend (MS4 reference) | Uncovered line references in local report: `App.jsx` 45–54; `api.js` 20–23; `AssistantPanel.jsx` 33, 39–41, 82; `BackendNotice.jsx` 15; `DiagnosisPanel.jsx` 27; `Results.jsx` 17, 81; `UploadZone.jsx` 24, 42; `WaveformScope.jsx` 11–12, 27. Some are branch/function gaps despite full statement coverage. |
| MS4 calibration comparison and build script | Outside the existing runtime coverage scopes; comparison script was actually executed and reproduced byte-for-byte output, not independently unit-tested. Build validation has eight dedicated checks but not complete script coverage. |
| RAG | Mocked unit tests exercise software behavior; a single successful real cloud smoke test does not establish hallucination rate, retrieval quality, or real-service failure/retry performance. |
| Model quality | Validation-only temperature fitting (T = 1.0121313057324515) preserved 48-class accuracy; held-out test NLL and ECE slightly increased compared with T=1. The eight local/cloud samples are regression cases, not a population-level guarantee. |
| OOD / drift | Synthetic shifts test screen sensitivity. The phase-B dropout flag rate was 24.24% on test cycles. Performance on unseen field faults is unknown. |
| Operations | The synthetic fallback drill verified incident opening and closure. Email delivery, the separate rules-prediction trigger and automatic rollback remain untested. |
| Other limits | History is session-only; image prediction endpoint returns HTTP 501. |

## 10. Evidence and links

See [MS5 project evidence](PROJECT_LINKS.md#milestone-5), [training and promotion](ms5/ML_WORKFLOW.md) and [current API behavior](../backend/API.md).

### MS4 historical records

- [Testing verification summary](../ml/results/ms4/vertex-fine-leaf-3/testing_verification.json)
- [Deployment verification summary](../ml/results/ms4/vertex-fine-leaf-3/deployment_verification.json)
- [Local/cloud comparison](../ml/results/ms4/vertex-fine-leaf-3/local_cloud_comparison.json)
- [Gemini structured logs](../ml/results/ms4/vertex-fine-leaf-3/cloud_gemini_logging.json)
- [Calibration comparison](../ml/results/ms4/vertex-fine-leaf-3/temperature_comparison.json)
- [Model metadata](../models/cnn/metadata.json) · [Deployment guide](../mlops/README_DEPLOY.md)
- [Section A PR #15](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/15) · [Section B PR #16](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/16) · [Section C PR #17](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/17)
- [Model integration PR #18](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/18) · [ML helper tests PR #19](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/19)
- [Runtime image source commit e5f2014](https://github.com/LiladharPaudel/AC215_Convert-IQ/commit/e5f2014) · [Testing/evidence commit a2a226b](https://github.com/LiladharPaudel/AC215_Convert-IQ/commit/a2a226b)
- [Historical Section B frontend demo](https://share.vidyard.com/watch/NdM1KPiasrsJAqf5Jrhhg3) · [Design](DESIGN.md) · [Project Links](PROJECT_LINKS.md)
