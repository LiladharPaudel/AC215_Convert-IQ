# ConverterIQ — Milestone 4 Testing and CI

> **Testing baseline — November 25, 2026.** Based on milestone4 commit `9656087`, including PR #15 and PR #16. Coverage figures are from the team CI reports.

## 1. Find and run the tests

| Scope | Exact path | Tool | What is checked |
|---|---|---|---|
| Backend unit | `backend/tests/unit/` | pytest | episode parsing, model helpers, RAG components and validation |
| Backend integration | `backend/tests/integration/` | pytest / HTTPX | endpoints, structured logging, API contract |
| Live API | `backend/tests/integration/test_live_api.py` | pytest + Docker Compose | actual CNN loaded; health/backend; eight real sample categories; invalid file 422 |
| ML | `ml/modeling/test_*.py` | pytest + pytest-cov | fault mapping, inference guards, metric helpers, baselines, mocked W&B |
| Frontend component | `frontend/src/**/*.test.{js,jsx}` | Vitest + React Testing Library + jsdom | 36 tests across 9 modules: API, App, UploadZone, Results, DiagnosisPanel, AssistantPanel, History, About, BackendNotice |
| Browser E2E | `frontend/e2e/diagnosis.spec.js`, `bad-file.spec.js` | Playwright Chromium | 7 tests: API state, verdict/timeline, healthy sample, history, invalid files, empty state |
| Docker component builds | `.github/workflows/ci-build.yml` | Docker | independently builds/smoke-tests `ml`, `api` and `web` images |

The source of truth is the actual file and the **passing Actions run on the final submitted `milestone4` commit**, not a screenshot copied from a different branch.

## 2. Testing strategy and limits

- **Unit tests:** exercise isolated helpers, input validation, metrics and UI components quickly; external Gemini and ChromaDB calls are mocked when appropriate.
- **Integration tests:** exercise FastAPI routes and contracts; live tests run over HTTP against the actual Compose deployment.
- **System tests:** Playwright operates the browser against the real React/Nginx → FastAPI/CNN stack.
- **Build smoke tests:** a separate CI matrix builds each container and checks ML package imports, the API's real `CnnBackend` startup, and the web's static files/Nginx.
- **Outside CI:** model quality/calibration must be established by held-out evaluation, not inferred from line coverage. Vertex AI / W&B and real cloud RAG credentials are not required to run CI.

## 3. Coverage and counts from merged A+B status

| Area | Reported coverage | CI threshold | Tests / explanation |
|---|---:|---:|---|
| Backend | **94.91%** (approximately 94.9%) | >=50% | Team reports 87 backend tests; separate 12 live API cases |
| ML | **52.39%** (approximately 52.4%) | >=50% | 41 lightweight tests; TensorFlow model training not run in this job |
| Frontend | **97.41% statements & lines**, **89.01% branches**, **70.83% functions** | >=50% on all four measures | 36 Vitest tests in nine files |
| Browser E2E | Not a statement-coverage metric | 7 cases | Playwright browser checks against running Compose |

The team's status reports **about 180 tests** (87 backend + 12 live + 41 ML + 36 frontend + 7 E2E = 183 as a nominal sum). This count is approximate because backend integration test collection may overlap the separately executed live tests. Report the actual passing/skipped totals from the final CI run rather than treating the approximate figure as an exact unique-test count.

**What coverage means:** the fraction of statements/lines/branches/functions exercised by automated tests; it is **not** CNN classification accuracy. The threshold is a pass/fail CI quality gate, not proof of correctness.

## 4. GitHub Actions — verified topology

```mermaid
flowchart TD
    Push[Push or pull request] --> Root[ci.yml]
    Root --> Backend[ci-backend.yml]
    Backend --> BackendTests[Ruff + pytest + coverage >=50%]
    BackendTests --> Live[Live API job: Compose + CNN + HTTP tests]
    Root --> ML[ci-ml.yml: 41 tests + coverage >=50%]
    Root --> Frontend[ci-frontend.yml: npm ci + ESLint + Vitest coverage + Vite build]
    Root --> Builds[ci-build.yml: independent matrix]
    Builds --> ImageML[Build/smoke ml]
    Builds --> ImageAPI[Build/smoke api, assert CnnBackend]
    Builds --> ImageWeb[Build/smoke web]
    Frontend --> E2E[ci-e2e.yml: Compose + Playwright]
```

The five reusable workflows expand to **eight jobs**: two backend jobs, one ML job, one frontend job, three image-build jobs, one E2E job. The E2E job depends on the frontend workflow. `ci-e2e.yml` contains an outdated step description saying “rules backend”; the actual `docker-compose.yml` config sets `MODEL_BACKEND=cnn`. Do not interpret that comment as runtime behavior.

**Artifacts from successful runs:** `backend-coverage` (XML), `ml-coverage` (XML), `frontend-coverage` (Vitest report), and `playwright-report` (HTML). Coverage output and build failures are also visible in GitHub Actions job logs.

## 5. Exact local commands

### 5.1 Run the integrated stack (no GCP credentials for prediction)

```bash
# repository root, Docker Desktop running
docker compose up -d --build
curl -fsS http://localhost:8000/api/health
# MUST report model_backend=cnn; do not mistake rules fallback for a valid CNN test
# frontend: http://localhost:5173
# API reference: http://localhost:8000/docs
docker compose down
```

`docker-compose.yml` makes `.env` optional and sets the local API to load the CNN copy in `models/cnn/`; optional Gemini assistant calls still require Vertex access and an index.

### 5.2 Backend lint, unit and integration tests

```bash
cd backend
uv sync --locked
uv run ruff check .
uv run pytest --cov=app --cov-report=term-missing --cov-report=xml --cov-fail-under=50
```

The separate **live API** job first starts Compose, then runs:

```bash
cd backend
API_BASE_URL=http://localhost:8000 uv run pytest tests/integration/test_live_api.py -v
```

Without a running API, some live tests skip; an isolated `pytest` pass is not proof that the CNN loaded. Always check `/api/health` reports `model_backend=cnn`.

### 5.3 ML tests

```bash
cd ml
uv run --no-project --python 3.11 \
  --with numpy --with scikit-learn --with pytest --with pytest-cov \
  python -m pytest modeling -v --cov --cov-report=term --cov-report=xml
```

`ml/pyproject.toml` specifies `[tool.coverage.run] source=["modeling"]` and omits only `modeling/test_*.py`; `[tool.coverage.report] fail_under=50`. This ML CI job does not install TensorFlow.

### 5.4 Frontend unit, coverage and build

```bash
cd frontend
npm ci
npm run lint
npm run test
npm run test:coverage
npm run build
```

`frontend/vite.config.js` uses V8 coverage; thresholds of **50% each** for lines, statements, functions and branches. Test files live under `frontend/src/`; setup is in `frontend/src/test/setup.js`.

### 5.5 Browser E2E

```bash
# Terminal 1, repository root
docker compose up -d --build api web

# Terminal 2
cd frontend
npm ci
npx playwright install --with-deps chromium
BASE_URL=http://localhost:5173 npm run test:e2e
```

`frontend/playwright.config.js` defaults `BASE_URL` to `http://localhost:5173`, uses Chromium, and retries once in CI. In GitHub Actions, `.github/workflows/ci-e2e.yml` starts the stack and uploads `playwright-report`.

## 6. Untested code and limitations

| Code / behavior | What remains outside lightweight CI | Other evidence / mitigation |
|---|---|---|
| `ml/modeling/train_final_cnn.py` | Reported **0%** coverage; TensorFlow-dependent training excluded from ML job execution, but **included in denominator** | Separate historical DVC/Vertex training runs; not equivalent to a unit test |
| `ml/modeling/inference.py` | Reported **65%**; Keras graph reconstruction and CLI paths partly untested in lightweight ML job | Live API loads the actual CNN and checks 8 real sample categories |
| `ml/modeling/evaluate.py` | Reported **45%**; TensorFlow CLI and full model evaluation path partly untested | Offline evaluation evidence, not a CI code-coverage substitute |
| RAG calls to Gemini/Vertex AI | Unit tests mock calls; live external access not exercised in no-credentials CI | Manual authenticated test; log timeout/retries/model-version metadata |
| Model/version changes | Current automated live samples validate the **old** `582389c0` model | Recalibrate and re-evaluate Vertex-trained CNN before promoting; update expectations from ground truth |
| OOD / drift | No validated automated MSP/energy alert deployed | Input amplitude heuristic and confidence logging are insufficient for reliable new-condition detection |
| History/UI | History in `App.jsx` exists in React state, not persistent storage | E2E tests verify reopening within the session |
| Image upload | `/api/predict/image` is still HTTP 501 | Document as planned/not implemented |

Reported ML per-file coverage: `fault_mapping.py` 100%, `wandb_tracking.py` 100%, `train_baselines.py` 98%, `inference.py` 65%, `evaluate.py` 45%, `train_final_cnn.py` 0% (from Leela’s 11/23 handoff; not newly computed). Frontend uncovered line references and exact coverage metrics are in Ching’s `SECTION_B_FOR_WENWEN.md`; update against final report if code changes.

## 7. Evidence / source links

- [PR #15 — Section A](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/15)
- [PR #16 — Section B](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/16)
- [GitHub Actions — select final `milestone4` run](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions)
- [Section B frontend demo](https://share.vidyard.com/watch/NdM1KPiasrsJAqf5Jrhhg3)
- [Project Links](PROJECT_LINKS.md) | [Design](DESIGN.md) | [Root README](../README.md)

**Final submission gate:** after Section C merges, confirm Actions green on final `milestone4` commit, verify artifacts, then repeat fresh-clone `docker compose up -d --build` and `/api/health` with CNN backend.
