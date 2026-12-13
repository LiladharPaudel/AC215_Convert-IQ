# ConverterIQ — Testing strategy and manual test instructions

## 1. Test scope and prerequisites

This guide describes how to reproduce the MS4 tests without deploying anything to Google Cloud. Run it from a checkout containing both the MS4 model integration and documentation changes. Results below combine November 27–28, 2026 local runs, the subsequent PR #18 CI review and PR #19 ML helper tests. Earlier PR #17 and #18 revisions passed all 16 checks including E2E; PR #19 reports all eight jobs green. Verify the latest PR revisions and final integrated GitHub Actions run separately.

Required tools: Git, Python 3.11 and [uv](https://docs.astral.sh/uv/); Node.js 24 and npm for native frontend tests; Docker with Compose v2 for live API, browser and image tests. The CNN serving artifacts are tracked in `models/cnn/`, so ordinary local prediction and the automated tests do not require DVC pull, GCP credentials, W&B or a training dataset. Real Gemini calls require authorized Vertex access and a populated index; see [deployment instructions](../mlops/README_DEPLOY.md). Do not commit credentials.

| Test layer | Location | Tool / scope |
|---|---|---|
| Backend unit | `backend/tests/unit/` | pytest; parsing, rules, CNN serving, RAG helpers and robustness (mocked external calls) |
| Backend integration | `backend/tests/integration/test_api.py`, `test_observability.py` | pytest / HTTPX; routes and structured logging |
| Artifact/build validation | `backend/tests/unit/test_vertex_artifacts.py` | pytest; checksums, version consistency and rejection of invalid build inputs; isolated temporary fixtures, no real Docker invocation |
| Real CNN | `backend/tests/unit/test_serving.py::test_real_cnn_artifact` | pytest + TensorFlow; actual Vertex serving files and inference, not a fake model |
| Live API | `backend/tests/integration/test_live_api.py` | pytest / HTTPX; actual API/CNN, invalid input and eight labeled real sample episodes |
| ML | `ml/modeling/test_*.py` | pytest; preprocessing, metrics, calibration, mapping, validation, baseline training helpers, CNN training helpers (fake TensorFlow), mocked W&B |
| Frontend | `frontend/src/**/*.test.{js,jsx}` | Vitest, React Testing Library, jsdom; nine files |
| Browser system tests | `frontend/e2e/diagnosis.spec.js`, `bad-file.spec.js` | Playwright Chromium; seven user-flow tests |
| Independent builds | `.github/workflows/ci-build.yml` | Docker; independently build and smoke-check ML, API and web images |

Unit tests check isolated functions and components. Integration tests check interactions, including the actual model and API; system tests exercise the browser against the live stack. A smoke test establishes basic operation, not comprehensive behavior. Code coverage measures executed source statements/lines (and for frontend also branches/functions), not prediction accuracy or calibration quality.

## 2. Measured results and acceptance criteria

| Suite / metric | Observed result | Scope / notes |
|---|---|---|
| Backend lint | Pass | Ruff |
| Backend lightweight CI (PR #18) | 95 passed, 13 skipped; 94.91% | `backend/app`; no TensorFlow / live API during coverage run |
| Final Backend suite with TensorFlow | **96 passed, 12 skipped; 95.80%** | 108 collected, zero failures; 753 of 786 statements executed; 12 live-only tests run separately |
| New artifact validation | 8 passed | Included in the 96, not additional unique tests |
| Real CNN artifact | 1 passed | Included in the 96; TensorFlow 2.21.0, Keras 3.15.1 |
| ML (PR #19) | **50 passed; 68.73%** | `ml/modeling`; 244 of 355 statements executed; fake TensorFlow for CNN helpers, no actual training |
| Frontend lint and tests | **36 passed** across nine files | Statements 97.41%, branches 89.01%, functions 70.83%, lines 97.41% |
| Live API | 12/12 passed in each tested environment | Local Compose, local Cloud Run image, tagged cloud candidate, production URL |
| Local/cloud predictions | Eight sample episodes matched | Episode labels, cycle labels, fault IDs and returned episode confidence; maximum confidence difference 0.0 |
| Cloud RAG | Candidate request passed | Five retrieved passages, successful embedding and generation logs; production index status checked after promotion |
| Browser E2E | Seven passed | Green in the final integrated `milestone4` CI run ([run](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/runs/47198416902)) |

The [official MS4 requirements](https://harvard-iacs.github.io/2026-AC215/milestone4/) set a minimum 50% coverage for API/backend and require manual test instructions. This project additionally enforces 50% for ML modeling and for each frontend coverage metric. The local TensorFlow-enabled Backend result differs from lightweight CI: PR #18 reported 95 passed / 13 skipped without TensorFlow. PR #19 increased ML coverage from 52.39% to 68.73%.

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

In the same `backend/` directory, reproduce the final local coverage run:

```bash
KERAS_BACKEND=tensorflow uv run --locked --managed-python --python 3.11 \
  --with 'tensorflow==2.21.0' --with 'keras==3.15.1' \
  pytest --cov=app --cov-report=term-missing --cov-report=xml \
  --cov-fail-under=70 -rs --tb=short --junitxml=backend-final-tests.xml
cd ..
```

Expect 96 passed, 12 skipped with no live API running, and approximately 95.80% coverage for this revision. Preserve `backend/coverage.xml` if comparing runs because subsequent coverage runs overwrite it. The real CNN test executes genuine inference and is an integration check even though it lives in the unit-test directory.

### 3.3 ML modeling tests

```bash
cd ml
uv run --no-project --python 3.11 \
  --with numpy --with scikit-learn --with pytest --with pytest-cov \
  python -m pytest modeling -v --cov --cov-report=term --cov-report=xml \
  --junitxml=ml-tests.xml
cd ..
```

Expect 50 passed and 68.73% coverage after integrating PR #19; report: `ml/coverage.xml`. `ml/pyproject.toml` sets the coverage scope to `modeling`, excludes test files, and enforces the 50% floor. The CNN helper tests use a fake TensorFlow module to verify scaling, class weighting, layer configuration and callback behavior; this lightweight command does not execute the real training loop. It does not measure coverage of `ml/ms4/compare_temperatures.py`.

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

Expect 36 passed in nine files and the coverage metrics in section 2; `frontend/coverage/` contains the report. Vite uses V8 coverage and enforces 50% across statements, branches, functions and lines. The production web image build is separate from these tests.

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

Wait until the API is ready. Require `status: ok`, `model_backend: cnn` and `model_version: cnn-k5-a040-T1.01-40ba3cb5`. The rules fallback is not acceptable for validating this CNN. A fresh clone can predict without cloud credentials. The Assistant is normally unavailable until its index is populated and authorized Vertex access configured.

### 5.2 Execute the live regression suite

```bash
(cd backend && API_BASE_URL=http://localhost:8000 EXPECTED_MODEL_BACKEND=cnn \
  uv run --locked pytest tests/integration/test_live_api.py -v -rs \
  --junitxml=live-api-tests.xml)
```

Require **12 passed, no skips**: health, a 40-cycle sample prediction, malformed input HTTP 422, real CNN backend, and eight real sample episode classifications. The test module explicitly skips if no API answers, so inspect counts, not just the process exit code.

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
| Observe Assistant on fresh credential-free clone | Knowledge-base-unavailable message; CNN prediction still works |

The healthy and short-circuit uploads were manually checked on November 27. Other rows describe acceptance checks to reproduce, not additional newly observed results. Displayed confidence is rounded and is not a guarantee of safety or correctness.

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

This is an authenticated-service maintainer check; ordinary local tests need no cloud access. Use the approved existing service and be aware that an actual Gemini request consumes project quota and may incur charges. The November 28 rollout used the tagged candidate for RAG generation and the production URL for post-promotion health, RAG status and all 12 API tests.

```bash
CLOUD_URL=https://converter-iq-api-2ceexqz75q-uc.a.run.app
curl -fsS "$CLOUD_URL/api/health"
curl -fsS "$CLOUD_URL/api/rag/status"
(cd backend && API_BASE_URL="$CLOUD_URL" EXPECTED_MODEL_BACKEND=cnn \
  uv run --locked pytest tests/integration/test_live_api.py -v -rs)
```

Require correct CNN version/backend, available index, 21 chunks, `gemini-embedding-001` and 12 tests passed. This does not by itself verify retrieval or generation. For a real RAG request, use the approved candidate or service URL as `BASE_URL` below:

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
assert p['model_version'] == 'cnn-k5-a040-T1.01-40ba3cb5'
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

This is a reproduction recipe for the successful candidate smoke test; a new response can vary. Inspect citations and retrieved text for relevance rather than asserting a particular answer string. The candidate's `gemini_call` logs recorded successful `embed` and `generate` calls (749.1 ms and 3321.1 ms, respectively). These are single-call observations, not benchmark averages. See [deployment instructions](../mlops/README_DEPLOY.md) for authorized build/revision operations and rollback.

## 8. Continuous integration and coverage artifacts

```mermaid
flowchart TD
    Push[Push or pull request] --> CI[ci.yml]
    CI --> B[ci-backend.yml: Ruff and pytest]
    B --> L[Live API: Compose and real CNN]
    CI --> M[ci-ml.yml: lightweight pytest]
    CI --> F[ci-frontend.yml: ESLint, Vitest and build]
    F --> E[ci-e2e.yml: Compose and Playwright]
    CI --> D[ci-build.yml: independent image matrix]
    D --> DM[ML image]
    D --> DA[API image]
    D --> DW[Web image]
```

Five reusable workflows expand into eight jobs. Backend lightweight coverage precedes live API tests; E2E depends on frontend. The image matrix independently builds and smoke-checks ML, API and web. The E2E workflow's legacy step label saying rules backend is not the runtime setting; Compose selects CNN. In the final submitted branch, inspect all jobs on [GitHub Actions](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions). Download `backend-coverage`, `ml-coverage`, `frontend-coverage`, and `playwright-report` from the corresponding run. These artifacts are from CI; the local XML reports and JSON summaries are a separate evidence source. Confirm the real CNN live tests did not skip and record the final integrated commit and run link before submission.

### 8.1 Find coverage in GitHub Actions (submitted MS4 revision)

The Canvas submission is [`1ccebb3`](https://github.com/LiladharPaudel/AC215_Convert-IQ/commit/1ccebb3bb8ce0d19d994797c43a6be839a62bf10). Its [push CI run 47217281649](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/runs/47217281649) completed successfully, as verified by `gh run list` on December 6, 2026. The [pull-request event run 47217290117](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/runs/47217290117) also completed successfully for the same reported head SHA. Use the **push run** as the submission evidence. These links are pinned to the submitted revision, not to future documentation commits.

1. Open the [submitted CI run Summary](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/runs/47217281649) and confirm the commit SHA, event (`push`) and successful conclusion. The run overview lists the expanded jobs; select the relevant job to inspect its steps.
2. For backend, open **backend / Lint and test (backend)** and expand **Run tests with coverage**. Read the pytest totals, coverage `TOTAL` and missing-line column. The backend workflow prints the report to the job log and uploads XML; it does not write a custom coverage table to `$GITHUB_STEP_SUMMARY`.
3. For ML, open **ml / Unit tests (ml/modeling)** and expand **Run ML tests with coverage (numpy, scikit-learn and pytest only, no TensorFlow)**. Inspect the test totals and coverage report. This workflow also prints coverage to the log and uploads XML, rather than generating a custom job summary table.
4. For frontend, open **frontend / frontend**. Inspect the **Frontend coverage (vitest, v8)** table on the run/job summary and the **Unit tests with coverage (fails below 50%)** step log. The **Coverage summary to job page** step appends the extracted table to `$GITHUB_STEP_SUMMARY` using `coverage-summary.txt`.
5. Return to the run Summary and find the Artifacts section. Download the relevant report while it is retained. Artifacts may expire; if a report is unavailable, consult retained logs or reproduce the checks using sections 3–6. Do not describe an expected result as an observed result.

| Suite | Coverage reference from section 2 | Scope / minimum | Downloadable artifact | Workflow |
|---|---|---|---|---|
| Backend | 94.91% (lightweight CI); 95.80% (separate local TF run) | `app`, statements; 50% | `backend-coverage`: `backend/coverage.xml` | [ci-backend.yml](../.github/workflows/ci-backend.yml) |
| ML | 68.73% | `modeling`, excluding test files; 50% | `ml-coverage`: `ml/coverage.xml` | [ci-ml.yml](../.github/workflows/ci-ml.yml) |
| Frontend | 97.41% statements/lines; 89.01% branches; 70.83% functions | Configured `src` scope; 50% for each of four metrics | `frontend-coverage`: `frontend/coverage/` (HTML, LCOV); 14-day retention | [ci-frontend.yml](../.github/workflows/ci-frontend.yml) |
| Browser E2E | Seven passing cases (section 2) | Browser flows, not a source-coverage measurement | `playwright-report` | [ci-e2e.yml](../.github/workflows/ci-e2e.yml) |

The numerical references above are the measured results already documented in section 2; the success status of the submitted run was verified separately. Inspect that run's logs/artifacts to confirm its exact test counts and coverage; no new coverage values are asserted here.

Optional GitHub CLI navigation from the repository root (read-only, authenticated):

```bash
gh run view 47217281649 --json headSha,event,status,conclusion,jobs
gh run view 47217281649 --web
# Download only the available coverage artifacts to a separate temporary directory.
REPORT_DIR="$(mktemp -d)"
gh run download 47217281649 -n backend-coverage -n ml-coverage -n frontend-coverage -D "$REPORT_DIR"
find "$REPORT_DIR" -type f
```

**Interpretation and gates:** pytest-cov measures executed statements within the selected Python source scope; missed statements reduce coverage. Vitest/V8 reports statements, branches, functions and lines separately. A skipped test has not executed its assertions; a passing test does not imply all code paths were exercised. Backend uses `--cov-fail-under=70` in its workflow; ML uses `fail_under = 50` in [ml/pyproject.toml](../ml/pyproject.toml); frontend uses `thresholds` in [frontend/vite.config.js](../frontend/vite.config.js). Each threshold is intended to fail the corresponding test command when unmet. The frontend CI uses `tee` to capture output, so propagation of a failing test command through that pipeline depends on shell pipeline failure handling; verify this when changing the workflow. Coverage is neither classification accuracy nor evidence that full CNN training was tested. The 70% API/backend minimum is the Milestone 5 requirement; the project additionally configures ML and frontend minimums.

### 8.2 Linting configuration and CI execution

Linting performs static code checks before runtime tests. It is distinct from formatting, unit tests, coverage and model evaluation. The submitted revision (`1ccebb3`) uses two linters. This section documents that baseline. Separate post-review branches contain proposed ML Ruff, CI path-filter and coverage summary improvements that have not yet been merged.

| Component | Configuration and enabled checks | CI execution |
|---|---|---|
| Backend (Python) | [backend/pyproject.toml](../backend/pyproject.toml), `[tool.ruff.lint]`, `select = ["E4", "E7", "E9", "F", "I"]`: selected pycodestyle import/statement/runtime-related errors, Pyflakes checks (e.g. undefined names and unused imports), and import ordering. Ruff is a dev dependency. | [ci-backend.yml](../.github/workflows/ci-backend.yml): working directory `backend`, `uv sync --locked`, then `uv run ruff check .`, before pytest. Lint violations make the lint command fail. |
| Frontend (JavaScript/React) | [frontend/eslint.config.js](../frontend/eslint.config.js): ESLint recommended rules plus React and React Hooks recommended rules, ECMAScript 2022 modules/JSX, browser/Node globals and Vitest globals in test files. Unused variables/arguments are errors except names starting with `_`; unknown React properties are errors except `capture`; `react/react-in-jsx-scope` and `react/prop-types` are disabled. Build, dependency, coverage and test-report directories are ignored. | [frontend/package.json](../frontend/package.json): `lint` runs `eslint . --max-warnings 0`. [ci-frontend.yml](../.github/workflows/ci-frontend.yml) installs locked dependencies with `npm ci`, runs `npm run lint`, then tests and build. Warnings as well as errors can fail lint. |
| ML (Python) | [ml/pyproject.toml](../ml/pyproject.toml) currently configures coverage, not Ruff. | [ci-ml.yml](../.github/workflows/ci-ml.yml) runs lightweight pytest with NumPy/scikit-learn, without TensorFlow. Adding ML Ruff is a follow-up recommendation, not an implemented MS4 feature. |

Reproduce lint locally without training, Docker or cloud credentials (from the repository root):

```bash
(cd backend && uv sync --locked && uv run --locked ruff check .)
(cd frontend && npm ci && npm run lint)
```

For CI evidence, open the [submitted run](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/runs/47217281649), select the backend or frontend lint/test job, and expand **Lint with ruff** or **Lint**, respectively. Inspect the configuration files alongside the commands to understand which rules are active. The top-level [ci.yml](../.github/workflows/ci.yml) invokes the reusable workflows on push and pull request without path filters at this revision. Component-aware triggering is a separate follow-up improvement.

### 8.3 Shared technical review checklist (post-meeting)

Each team member should perform these checks, not merely read the reported percentages:

- [ ] Open the submitted CI run, verify its SHA and identify the eight expanded jobs.
- [ ] Locate frontend coverage in the summary and backend/ML coverage in job logs or artifacts; explain the coverage scope, minimum and skipped tests.
- [ ] Open Ruff and ESLint configurations; explain at least one enabled rule family, the lint commands and why a violation fails CI.
- [ ] Reproduce the lint commands locally and locate the manual testing commands in sections 3–6.
- [ ] Trace the [end-to-end data flow](DESIGN.md#32-end-to-end-data-flow), distinguishing offline training/versioning from online inference.

These checks provide a common study reference; completion is individual and is not asserted by this documentation update.

## 9. Uncovered code and limitations

| Scope | Remaining uncovered code / limitations |
|---|---|
| Backend, CI [run #165](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/runs/49073730750) (Dec 13) | **95.51% coverage, above the required 70%.** 38 of 847 statements not executed by the unit tests. `main.py` (84%): `rag_explain` (building the context, the answer and the error response), the file-size error in `predict`, and one branch in `_aggregate`. `serving.py` (90%): `from_env` and the end of `load_backend` (loading the real CNN, which needs TensorFlow; the API image build in CI checks that it loads), and error checks in `episode_to_cycles`, `__init__`, `_logits` and `load_ood_threshold`. `observability.py` (92%): the trace and stack-trace fields in `format`, and the unhandled-error path in `_request_logging`. One line each in `features.py` (`distortion`), `model.py` (`classify`) and `rag/cli.py` (the script entry point). All other backend modules are at 100%. |
| ML | 111 of 355 statements not executed; `evaluate.py` 45% (57–113, 117); `inference.py` 65% (91–108, 129, 182–205, 209); `train_baselines.py` 98% (126); `train_final_cnn.py` 62% (149–274, 278); mapping and W&B helpers 100%. Full TensorFlow training is outside lightweight execution but counted in the denominator. |
| Frontend | Uncovered line references in local report: `App.jsx` 45–54; `api.js` 20–23; `AssistantPanel.jsx` 33, 39–41, 82; `BackendNotice.jsx` 15; `DiagnosisPanel.jsx` 27; `Results.jsx` 17, 81; `UploadZone.jsx` 24, 42; `WaveformScope.jsx` 11–12, 27. Some are branch/function gaps despite full statement coverage. |
| MS4 calibration comparison and build script | Outside the existing runtime coverage scopes; comparison script was actually executed and reproduced byte-for-byte output, not independently unit-tested. Build validation has eight dedicated checks but not complete script coverage. |
| RAG | Mocked unit tests exercise software behavior; a single successful real cloud smoke test does not establish hallucination rate, retrieval quality, or real-service failure/retry performance. |
| Model quality | Validation-only temperature fitting (T = 1.0121313057324515) preserved 48-class accuracy; held-out test NLL and ECE slightly increased compared with T=1. The eight local/cloud samples are regression cases, not a population-level guarantee. |
| OOD / drift | No validated production MSP/energy alert; the amplitude heuristic and confidence are not proof that an input is in-distribution. |
| Other limits | History is session-only; image prediction endpoint returns HTTP 501. |

## 10. Evidence and links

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

The final submission gate is green CI on the integrated `milestone4` commit, verified coverage/report artifacts and a working fresh-clone local stack. The November 28 production image corresponds to `e5f2014`; later test/documentation commits do not change its application runtime. Local results in this guide were recorded before the final merge. Do not replace actual CI results with expected counts or a historical run.
