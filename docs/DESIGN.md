# ConverterIQ — Milestone 4 Design

> **MS4 design — updated December 1, 2026.** This describes the merged A/B baseline (`9656087`) together with the separately reviewed Vertex model integration (`e5f2014`, testing/evidence `a2a226b`). The Cloud Run deployment has been verified; the final combined branch and CI must still be reviewed. See [project links](PROJECT_LINKS.md) and [test guide](TESTING.md).

## 1. Problem, user and goals

ConverterIQ supports a power-converter engineer who has a recorded episode of three-phase current and needs to identify the likely operating condition or fault, inspect the waveform, and optionally obtain a source-grounded explanation.

**Primary user journey:** upload a JSON or CSV episode (or choose a sample), view the verdict/confidence, replay three-phase waveforms and a cycle-by-cycle timeline, reopen a previous diagnosis from the in-memory History tab, and optionally request a retrieval-grounded explanation. The image-upload endpoint remains a 501 placeholder.

**Milestone 4 goals:** make the integrated application runnable from a fresh clone using Docker Compose (AMD64 override on Apple Silicon) without cloud credentials for basic prediction; keep backend, ML and frontend components testable; add GitHub Actions CI with meaningful coverage; and document the architecture and tests. The TF also requested that the recalibrated Vertex-trained CNN be deployed to Cloud Run; this was completed November 28.

**Non-goals for this milestone:** Kubernetes, automated retraining/promotion, sophisticated production OOD alerting, automatic deploy-on-merge and the MS5 showcase (unless the TF separately requires a limited update).

## 2. UI wireframe and user flow

### 2.1 Logical wireframe

The following is a **logical wireframe**, derived from `frontend/src/App.jsx`, `UploadZone.jsx`, `Results.jsx`, `History.jsx`, `About.jsx`, and `BackendNotice.jsx`; it is not a pixel-exact screenshot.

```text
+-----------------------------------------------------------------------+
| ConverterIQ                 Diagnose  History  How it works   API status |
+-----------------------------------------------------------------------+
|                                                                       |
|  Upload or choose sample episode                                      |
|  +---------------------------------------------------------------+    |
|  | Drag/drop JSON or CSV, or select a real sample                 |    |
|  | [Choose file]                                  [Analyze]       |    |
|  +---------------------------------------------------------------+    |
|  Upload errors / loading state / amber RULES fallback banner                |
|                                                                       |
|  On success:                                                          |
|  +--------------------------------+  +---------------------------+   |
|  | Diagnosis + confidence         |  | Waveform and cycle timeline|  |
|  | Fault category / alternatives  |  | First fault cycle          |  |
|  +--------------------------------+  +---------------------------+   |
|                                                                       |
|  History tab (session-only); optional assistant with cited passages     |
+-----------------------------------------------------------------------+
```

**Design rationale:** present the CNN diagnosis first; keep the explanatory assistant optional so a missing Vertex AI credential or unavailable ChromaDB does not prevent fault prediction. Show loading and malformed-file errors close to the upload action. When the service reports `model_backend="rules"`, **`BackendNotice.jsx` displays an amber banner** in the main page and the diagnosis result; this is implemented and tested in Section B.

### 2.2 User-flow diagram

```mermaid
flowchart TD
    A[Open ConverterIQ] --> B[Check API health and model]
    B --> C[Upload JSON/CSV or choose a sample]
    C --> D{Input valid?}
    D -- No --> E[Show actionable validation error]
    E --> C
    D -- Yes --> F[POST /api/predict]
    F --> G[Display verdict and confidence]
    G --> H[Inspect waveform, cycle labels, alternatives]
    H --> I{RAG available?}
    I -- Yes --> J[Ask question /api/rag/explain]
    J --> K[Display answer and supporting passages]
    I -- No --> L[Continue diagnosis without assistant]
```

### 2.3 UI screenshots

The following actual application screenshots are retained from MS3 as historical UI evidence; they illustrate the diagnosis layout, waveform and cycle timeline, not current MS4 confidence or model-version verification.

![Healthy episode diagnosis](ms3/frontend-cnn-healthy.jpg)

*Healthy episode — historical MS3 UI.*

![Grid phase disconnection diagnosis](ms3/frontend-cnn-grid-phase-disconnection.jpg)

*Grid phase disconnection — historical MS3 UI.*

Current MS4 runtime verification is documented in [section 8.2](#82-calibration-and-runtime-acceptance) and the [testing guide](TESTING.md).

## 3. Solution architecture (system responsibilities)

```mermaid
flowchart LR
    User[Engineer / browser] --> Web[React frontend\nNginx/Vite]
    Web -->|HTTP /api/*| API[FastAPI backend]
    API --> Parse[Episode parser + feature extraction]
    Parse --> Serve[Model serving adapter]
    Serve --> CNN[Calibrated 1D CNN\n48 codes to 8 categories]
    Serve -. load failure only .-> Rules[Rules fallback]
    API --> RAG[RAG API / assistant]
    RAG --> Chroma[(ChromaDB knowledge index)]
    RAG --> Vertex[Vertex AI\nembeddings + Gemini generation]
    API --> Logs[Structured JSON events]
    DVC[DVC-tracked model/data] -. verified artifact provenance .-> LocalCopy[models/cnn/ copy]
    LocalCopy --> CNN
```

**Runtime boundary:** the basic local `docker compose up` stack runs the `web`, `api`, and `chromadb` services. The API's CNN is loaded from `models/cnn/` files baked into the local API image; prediction does not require GCP credentials. `docker-compose.yml` explicitly sets `MODEL_BACKEND=cnn` and the current model version. The RAG assistant is optional and requires an indexed knowledge base and appropriate Vertex AI access to produce new embeddings/answers.

**Offline vs online:** training, DVC versioning, Vertex AI jobs, W&B tracking, and temperature fitting are *offline* development workflows; API requests must not trigger training or DVC downloads. The existing Cloud Run backend is an independent deployment path and does **not** automatically change when local Compose changes.

### 3.1 Why these components?

| Decision | Rationale | Trade-off / verification |
|---|---|---|
| React frontend + FastAPI API | Separate interactive waveform/UI concerns from model execution and API contract | Keep client/server versions compatible; test end to end |
| Docker Compose for local integration | One reproducible multi-container startup for reviewers and developers | First CNN build is larger/slower due to TensorFlow |
| CNN loaded once on API startup | Avoid retraining or repeatedly loading weights per request | Explicitly surface `model_backend` if loading falls back |
| Batched cycle inference | Run the episode's cycles in one CNN forward-pass batch | Validate input shape and response size limits |
| Separate rules backend | API still serves on a CNN load failure | Rule-based predictions are **not** equivalent to the CNN; fallback must be visible |
| Temperature scaling | Fit confidence on validation logits without changing the 48-class argmax; aggregated 8-category ranks can change | Temperature is **model-specific**; refit when weights change |
| DVC and an annotated local model copy | Reproducible source artifact plus credential-free fresh clone | Copy may drift: check checksum, W&B artifact/run and temperature |
| Optional Chroma + Vertex RAG | Retrieve source passages before Gemini generates explanations | External model latency/auth can fail; prediction should remain usable |
| Separate CI jobs and coverage gates (course API minimum 50%; project also gates ML and frontend) | Make builds, lint and tests inspectable by component | Coverage is not proof of model correctness or reliability |

## 4. Technical architecture: prediction data flow

The API implementation in `backend/app/main.py`, `backend/app/parsing.py` and `backend/app/serving.py` follows this sequence:

```mermaid
sequenceDiagram
    actor User
    participant UI as React UI
    participant API as FastAPI /api/predict
    participant Parser as parsing.py
    participant Serve as serving.py
    participant Model as CNN
    User->>UI: Select JSON / CSV episode
    UI->>API: POST multipart/form-data file
    API->>Parser: Parse and validate records
    alt Invalid file
        Parser-->>API: ParseError
        API-->>UI: HTTP 422 (or 413 if >60 MB)
        UI-->>User: Show error
    else Valid episode
        Parser-->>API: N cycles x 60 values
        API->>Serve: predict_episode(episode)
        Serve->>Model: asinh-scaled N x 20 x 3 batch
        Model-->>Serve: N x 48 logits
        Note over Serve: softmax(logits/T), aggregate 48 to 8
        Serve-->>API: Cycle predictions + confidence
        Note over API: RMS, imbalance, distortion, episode aggregation
        API-->>UI: Verdict, cycles, waveform, model_backend
        UI-->>User: Diagnosis and waveform timeline
    end
```

**Input shape:** one cycle contains 60 phase-major values: A0–A19, B0–B19, C0–C19, reshaped to `(20,3)` for the CNN. The parser accepts `.json`, `.csv`, `.tsv` and `.txt` inputs (with JSON/CSV as documented primary formats). **If more than 5,000 cycles are supplied, `parse_episode()` silently truncates to the first 5,000; it does not raise a too-many-cycles error.** This is a current behavior to document and potentially improve. The service uses training-derived per-channel scales for `asinh` preprocessing, obtains the CNN's 48 logits, applies temperature-scaled softmax, and sums probabilities into eight product fault categories. The eight-category probabilities are **not separately calibrated**.

**Episode aggregation:** `backend/app/main.py` aggregates cycle predictions into an episode verdict, including confidence, alternatives and `first_fault_cycle`. The response also includes `model_backend` and `model_version`, so clients can distinguish CNN from rules.

**Failure behavior:** malformed inputs return `422`; uploads over 60 MB return `413`. When the CNN cannot **load at startup**, `serving.py` falls back to the rules backend and logs the change; this does not mean low confidence or OOD automatically triggers rules. Inspect `/api/health` and the prediction response to verify which backend is actually serving.

## 5. RAG data flow and sequence

**Index construction (offline or one-off):** documents -> chunking -> Vertex AI text embeddings -> ChromaDB index. ChromaDB stores vectors and associated text/metadata; it does not generate Gemini embeddings by itself.

**Question-answering (runtime):** user question -> query embedding from the configured embedding model -> similarity search in ChromaDB -> retrieved passages + verdict context -> Gemini generation -> answer and citations.

```mermaid
sequenceDiagram
    actor User
    participant UI as Assistant UI
    participant API as FastAPI /api/rag/explain
    participant DB as ChromaDB
    participant Vertex as Vertex AI embedding API
    participant Gemini as Gemini generation API
    User->>UI: Ask about predicted fault
    UI->>API: POST verdict, question, episode features
    API->>DB: Check knowledge-base availability
    alt Knowledge base unavailable
        API-->>UI: HTTP 503
    else Available
        API->>Vertex: Embed query
        Vertex-->>API: Query vector
        API->>DB: Search most similar passages
        DB-->>API: Passages + metadata
        API->>Gemini: Query + verdict + retrieved evidence
        Gemini-->>API: Generated answer
        API-->>UI: Answer + cited passages
    end
```

**MS4 robustness implementation (implemented in Section A):** `backend/app/rag/config.py` sets `GEMINI_TIMEOUT_S=30` and `GEMINI_RETRY_ATTEMPTS=3` by default. `embedder.py` builds a shared `google.genai.Client(vertexai=True)` with `types.HttpOptions(timeout=30000, retry_options=types.HttpRetryOptions(attempts=3))`; the retry behavior is provided by the Google SDK, not a hand-written retry loop. `call_gemini()` logs one structured `gemini_call` event per embed/generate invocation, including operation, model, latency and success/failure; retries inside the SDK contribute to that latency. `vectordb.run_load()` writes `embedding_model` and `embedding_dim` in Chroma collection metadata, and `vectordb.status()` marks a **known mismatch** as unavailable with a `re-embed needed` reason. Legacy collections without recorded metadata **remain usable**, so this safeguard does not verify their compatibility. The current default embedding model is `gemini-embedding-001` (768 dimensions), separate from generation model `gemini-2.5-flash`. Changing only the **generation** model does not by itself require document re-embedding.

**Indexing is not part of normal `docker compose up`:** run the profiled `rag-index` service separately after supplying suitable Google Cloud credentials and knowledge-base documents. A fresh clone works for **CNN prediction** without those credentials; the Gemini-based assistant is optional.

## 6. API contract

| Method | Endpoint | Request | Response / behavior |
|---|---|---|---|
| GET | `/api/health` | None | `{status, model_version, model_backend}`; useful for detecting fallback |
| GET | `/api/model` | None | Model card: input shape, classes, backend, taxonomy, version |
| POST | `/api/predict` | Multipart JSON/CSV file | Episode verdict, confidence, alternatives, cycles, waveform, first fault cycle, runtime/backend metadata |
| GET | `/api/rag/status` | None | Knowledge base availability/status; MS4 version also records embedding-model compatibility |
| POST | `/api/rag/explain` | JSON: verdict, episode and question/context | Gemini answer and retrieved passages; 503 if index unavailable; 502 for generation failure |
| POST | `/api/predict/image` | Multipart image | **HTTP 501 Not Implemented** (`backend/app/main.py`); do not claim image-based diagnosis works |

For detailed request/response examples, see [`../backend/API.md`](../backend/API.md) and the running API's `/docs` page. The API schema should be rechecked after any additional changes (including model promotion).

## 7. Code organization and ownership

| Path | Responsibility |
|---|---|
| `frontend/src/App.jsx`, `frontend/src/api.js`, `frontend/src/components/` | React navigation, upload, prediction/results and optional assistant |
| `frontend/nginx.conf`, `frontend/Dockerfile` | Local web proxy and image |
| `backend/app/main.py`, `parsing.py`, `schemas.py` | HTTP endpoints, validation and response schemas |
| `backend/app/serving.py` | CNN startup loading, per-episode inference adapter, rules fallback |
| `backend/app/model.py`, `features.py` | Rules backend and waveform-derived features |
| `backend/app/rag/` | Document indexing, vector store, retrieval and answer generation |
| `ml/modeling/inference.py`, `fault_mapping.py`, `fault_mapping.json` | CNN transformations, logits/calibration, 48-to-8 mapping |
| `ml/modeling/train_final_cnn.py`, `evaluate.py` | Offline training and evaluation |
| `models/cnn/` | MS4 local runtime model copy (`.keras`, `channel_scale.npy`, `temperature.json`) and `metadata.json` with run ID, DVC pointer, checksums and temperature |
| `docker-compose.yml` | Local web, API and Chroma integration |
| `.github/workflows/ci*.yml` | Lint, unit/integration/live tests and independent image builds |
| `dvc.yaml`, `dvc.lock`, `ml/vertex/`, `ml/pipeline/` | Versioned data/model and cloud training workflows |
| `mlops/` | MS4 build-only `build_vertex_cloudrun.sh`, Cloud Run Dockerfile, deployment guide and monitoring scripts |
| `ml/artifacts/vertex-fine-leaf-3.dvc`, `ml/ms4/`, `ml/results/ms4/vertex-fine-leaf-3/` | Separate promoted package, comparison script and model/testing/deployment evidence |
| `backend/tests/unit/test_vertex_artifacts.py` | Artifact checks and negative build-validation cases |
| `docs/DESIGN.md`, `docs/TESTING.md` | Design rationale, architecture and test reproducibility |

## 8. Model provenance and deployment verification

The selected Vertex AI Custom Job `872159363618308096` (W&B `fine-leaf-3`, run ID `9gt02kv9`, artifact `run-9gt02kv9-final_cnn_k5_alpha040.keras:v0`) ran 70 epochs and restored epoch 65 (validation macro-F1 0.6567). The GCS and W&B model downloads were byte-identical. The MS4 temperature is fit on 58,227 validation examples only; 57,639 held-out test examples are used for evaluation, not for fitting. Split checks found no crossing blocks or fault episodes and aligned labels. Repeated comparison output matched byte-for-byte.

| Artifact / configuration | Verified value |
|---|---|
| Serving version | `cnn-k5-a040-T1.01-40ba3cb5` |
| CNN MD5 | `40ba3cb5896549a5a9bb00688cb55be9` |
| Channel scale MD5 | `37d72b55f1a87d684be259b2df8486de` |
| Temperature JSON MD5 | `9d8f9689be8df1c62b7a5520bd462825` |
| Temperature | `1.0121313057324515` |
| DVC pointer | `ml/artifacts/vertex-fine-leaf-3.dvc` |
| DVC directory MD5 | `001589ef36c6a35e397f2be36976e6d5.dir` |
| Production revision | `converter-iq-api-00003-fah`, 100% traffic (Nov 28) |
| Runtime source commit | `e5f2014`, clean at build; testing/evidence commit `a2a226b` follows |

### 8.1 Model and knowledge-base lifecycle

```mermaid
flowchart TD
    A[Vertex training fine-leaf-3] --> B[W&B artifact and GCS byte match]
    B --> C[Export validation and test logits]
    C --> D[Fit temperature on validation only]
    D --> E[Independent held-out evaluation]
    E --> F[DVC package: CNN, scale, temperature]
    F --> G[Git serving copy and metadata]
    G --> H[Local API image]
    G --> I[Cloud AMD64 image]
    R[Recovered RAG JSONL: verified checksum] --> I
    I --> J[Artifact Registry digest]
    J --> K[Cloud Run candidate, zero production traffic]
    K --> L[API, consistency and RAG tests]
    L --> M[Production revision, 100 percent traffic]
```

The local Compose API talks to a separate ChromaDB service. The Cloud Run API image contains an embedded Chroma index. Its 21 vectors were recovered from the previous image and checked against that image's build metadata; the two source documents were unchanged. Recovered logs identify `gemini-embedding-001` at 768 dimensions. The new image rebuilt the index and the candidate retrieved five passages and generated an answer using `gemini-2.5-flash`. Log events recorded embedding (749.1 ms) and generation (3321.1 ms) for that single request. These checks support artifact reuse but do not constitute a broad RAG quality or failure-mode evaluation.

### 8.2 Calibration and runtime acceptance

| Held-out 48-class metric | T=1 | Old T=1.139507 | New T=1.012131 |
|---|---:|---:|---:|
| Accuracy | 0.796423 | 0.796423 | 0.796423 |
| Macro-F1 | 0.655726 | 0.655726 | 0.655726 |
| NLL | 0.383694 | 0.386469 | 0.383806 |
| ECE (15 bins) | 0.053786 | 0.055718 | 0.054070 |
| Brier | 0.214437 | 0.214226 | 0.214357 |

The validation NLL decreased from 0.398681 to 0.398666. The new T is closer to 1 and improves test NLL/ECE relative to applying the old model's T, but **does not improve test NLL/ECE relative to the uncalibrated Vertex model**. It is retained as the validation-fitted calibration, not as evidence of a general calibration improvement. The grouped eight categories are not separately calibrated.

The 12 live regression cases passed separately in local Compose, the local Cloud Run image, the zero-traffic cloud candidate and production. Eight real episodes matched on labels, cycle labels, fault IDs and returned episode confidence (maximum difference 0.0). This is a finite-sample check. The new real CNN test also loaded the actual serving files, and eight artifact-validation tests passed. Earlier PR #17 and #18 revisions passed all 16 checks including E2E. PR #19 reports 50 ML tests and 68.73% modeling coverage. Verify the latest PR revisions and the final integrated CI separately.

Evidence: [model metadata](../models/cnn/metadata.json), [model provenance](../ml/results/ms4/vertex-fine-leaf-3/model_provenance.json), [calibration comparison](../ml/results/ms4/vertex-fine-leaf-3/temperature_comparison.json), [RAG provenance](../ml/results/ms4/vertex-fine-leaf-3/rag_provenance.json), [deployment verification](../ml/results/ms4/vertex-fine-leaf-3/deployment_verification.json), [testing verification](../ml/results/ms4/vertex-fine-leaf-3/testing_verification.json). For authorized deployment and rollback, see [deployment guide](../mlops/README_DEPLOY.md).

## 9. Current limitations / deferred work

- The CNN can assign a fault label to some leading healthy cycles; an episode-level correct label does not guarantee exact fault-onset detection. The Grid Phase Disconnection sample is a clearer healthy-to-fault demonstration.
- The API's current `in_distribution` input check is a simple amplitude-range heuristic, **not** a validated general OOD detector. MSP/energy experiments are offline, with high FPR95 for phase-A dropout; production drift/alert thresholds need further validation.
- Fallback currently means **CNN startup load failure**; it is not automatically triggered by low confidence, OOD input or Gemini timeout.
- The verified local serving copy enables credential-free prediction; repeat the provenance and runtime checks whenever it is replaced.
- Cloud Monitoring fallback-rate/OOD dashboards and alerts may be extended in MS5, per the TF's November 24 guidance; required MS4 documents, tests and frontend integration take precedence.

## 10. MS4 design review checklist

- [ ] Check Mermaid rendering in GitHub and relative links after the review branches merge.
- [x] UI wireframe checked against Section B; fallback notice implemented; photo endpoint returns 501.
- [x] Prediction and RAG flows documented against the A/B baseline; candidate RAG invocation verified.
- [x] Vertex provenance and temperature verified against the selected artifact and metadata.
- [x] Live API regression passed locally and in production; local/cloud outputs compared for eight samples.
- [x] Local Compose and Cloud Run runtime boundaries distinguished.
- [ ] Confirm final integrated CI, E2E results and artifacts before submission.

## 11. Section B implementation verification (merged via PR #16)

- **React navigation:** `frontend/src/App.jsx` has Diagnose, History and How it works tabs. Health/model status is fetched on mount. History is held in React state (`useState([])`); it is **not persistent** after page reload.
- **Upload and API:** `frontend/src/api.js` posts `FormData` to `/api/predict`; sample episodes are under `frontend/public/samples/`. JSON/CSV input is parsed in `backend/app/parsing.py`. `frontend/nginx.conf` proxies `/api/` to the Compose service name `api`, not `localhost` from inside the container.
- **Result view:** `Results.jsx` renders current-waveform playback, per-cycle RMS/unbalance/distortion, a clickable timeline, diagnosis and optional assistant. The `Grid Phase Disconnection` sample has **29 cycles** and is checked by Playwright.
- **Fallback notice:** `BackendNotice.jsx` checks the returned `model_backend`. It shows an amber warning when the backend is `rules`; `App.jsx` shows it from health and `Results.jsx` shows it on the result. The notice is informational; the UI does not automatically switch models.
- **Optional RAG:** `frontend/src/api.js` calls `/api/rag/status` and `/api/rag/explain`; missing cloud credentials do not prevent CNN prediction.
- **System tests:** `frontend/e2e/diagnosis.spec.js` and `frontend/e2e/bad-file.spec.js` implement 7 Playwright browser cases, separate from 36 Vitest tests in 9 files. See [TESTING.md](TESTING.md).

**Known limitations:** The current UI History is in-memory only. `/api/predict/image` remains HTTP 501. The API's `in_distribution` field is a coarse amplitude heuristic and **not** a validated MSP/energy OOD detector. Future model updates must repeat the independent calibration, artifact and deployment checks described above.
