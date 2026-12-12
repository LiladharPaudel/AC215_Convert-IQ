# ConverterIQ Backend API

**Application:** `ConverterIQ API`
**API version:** `0.4.0` (declared in `backend/app/main.py`)
**Base URL:** the running FastAPI service (for example, `http://localhost:8000` locally). Replace this with the actual deployment URL in production.

This document describes the endpoints implemented in `backend/app/main.py` and the request/response contracts in `backend/app/schemas.py`. File-upload parsing behavior is also described from the project's `backend/app/parsing.py`. **Examples are illustrative, not recorded outputs from a deployed service.**

## Quick reference

| Method | Path | Purpose | Status |
| --- | --- | --- | --- |
| `GET` | `/api/health` | Service health and active model backend | Implemented |
| `GET` | `/api/model` | Active model metadata and classes | Implemented |
| `POST` | `/api/predict` | Predict per-cycle and episode-level faults from a logger export | Implemented |
| `GET` | `/api/rag/status` | Check whether the RAG knowledge base is available | Implemented; RAG is optional |
| `POST` | `/api/rag/explain` | Generate an explanation grounded in retrieved passages | Implemented; requires available RAG services |
| `POST` | `/api/predict/image` | Predict from an oscilloscope photograph | **Not implemented: returns `501`** |

FastAPI also normally exposes interactive OpenAPI documentation at `/docs` and the schema at `/openapi.json` when running with default settings.

## Model backend and taxonomy

At application startup, `load_backend()` selects the prediction backend. The source comment documents `MODEL_BACKEND=cnn|rules`, with **rules** used if unset or if the CNN cannot load. Check `/api/health` or `/api/model` rather than assuming the CNN is active.

- `model_backend` / `backend`: `"cnn"` or `"rules"`.
- `taxonomy`: identifies the backend's label set. The CNN schema comments identify `converteriq_product_8_including_healthy`; the rules default is `rules-v0`.
- The actual class names are returned by `GET /api/model`; clients should not assume they are the same for both backends.
- A cycle's `fault_id` is the CNN's most probable **original 48-class fault code** when provided. This is distinct from the product-level eight-class label, and can be `null`.

## 1. Health check

### `GET /api/health`

No request body.

```bash
curl -sS "$BASE_URL/api/health"
```

Response: `200 OK` (illustrative field values):

```json
{
  "status": "ok",
  "model_version": "<active-model-version>",
  "model_backend": "cnn"
}
```

The endpoint reports the **loaded** backend, not the backend requested by configuration.

## 2. Model information

### `GET /api/model`

```bash
curl -sS "$BASE_URL/api/model"
```

Response: `200 OK` (`ModelCard`):

| Field | Type | Meaning |
| --- | --- | --- |
| `version` | string | Active model version |
| `kind` | string | Model type as reported by the backend |
| `input_shape` | integer array | `[20, 3]`: 20 samples per phase, three phases |
| `classes` | string array | Actual class names for the loaded backend |
| `note` | string | Backend-supplied model note |
| `backend` | string | `cnn` or `rules` |
| `taxonomy` | string | Identifier for the returned class taxonomy |

## 3. Fault prediction

### `POST /api/predict`

Upload a recorded episode using **`multipart/form-data`** with a file part named **`file`**. This is **not** a JSON request body.

```bash
export BASE_URL="http://localhost:8000"
curl -sS -X POST "$BASE_URL/api/predict" \
  -F "file=@frontend/public/samples/episode_ac_grid_short_circuit.json"
```

### Input file format

The parser accepts:

- `.json`: a list of records, each containing `mea_value` with **60 numeric values**, or a list of 60-value arrays. A top-level object with a `records` or `data` list is also supported.
- `.csv`, `.tsv`, or `.txt`: 60 numeric values per row; rows that cannot be converted to floats (such as headers) are skipped.

For the Zenodo record format, each cycle resembles:

```json
[
  {
    "timestamp": 1778621652.8690739,
    "device": "test1",
    "id_mea": 2,
    "id_error": 0,
    "experiment_id": "experiment_3",
    "mea_value": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
  }
]
```

**The 60 zero values above are an illustrative shape example, not a real converter recording.** For real inference, use a recorded sample file such as the Zenodo episodes. The original record may include additional fields such as `_id` and `store_timestamp`; the parser uses `mea_value` for inference and does not use the ground-truth `id_error` to generate predictions.

Sampling order is **phase-major**: indices `0–19` are phase A, `20–39` phase B, and `40–59` phase C. The API processes records in the order supplied; it **does not sort by timestamp**. Submit them in chronological order if the timeline matters.

Constraints enforced by the current implementation:

- Upload limit: **60 MiB** (`60 × 1024 × 1024` bytes); larger uploads return `413`.
- At least one cycle is required.
- Every cycle must contain **exactly 60 values** and all values must be finite numbers.
- The parser processes at most the first **5,000 cycles** (`MAX_CYCLES`), truncating longer episodes after validation.

### Response: `PredictResponse`

`200 OK`, with the following structure (the labels and numbers below are **illustrative**, not validated predictions):

```json
{
  "episode": {
    "filename": "episode_ac_grid_short_circuit.json",
    "n_cycles": 30,
    "samples_per_phase": 20,
    "phases": 3,
    "sample_rate_hz": 1000,
    "source": "file"
  },
  "verdict": {
    "label": "AC Grid Short Circuit",
    "healthy": false,
    "confidence": 0.87,
    "alternatives": [
      {"label": "Grid Disturbance", "probability": 0.09}
    ],
    "first_fault_cycle": 19
  },
  "cycles": [
    {
      "index": 0,
      "rms": [100.0, 99.0, 101.0],
      "unbalance": 0.01,
      "distortion": 0.04,
      "label": "Healthy / Normal Operation",
      "confidence": 0.93,
      "healthy": true,
      "fault_id": 0
    }
  ],
  "waveform": [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
  "in_distribution": true,
  "inference_ms": 12.5,
  "model_version": "<active-model-version>",
  "model_backend": "cnn",
  "taxonomy": "converteriq_product_8_including_healthy",
  "ood": {
    "method": "energy",
    "threshold": -10.154226,
    "flagged_fraction": 0.0,
    "flagged": false,
    "episode_min_fraction": 0.5
  }
}
```

**Response shape note:** The example abbreviates `cycles` and `waveform` to show their structure; the zero-valued waveform row is a placeholder illustrating the required shape, not a real model output. An actual response includes **one `cycles` entry and one 60-number `waveform` row for every processed cycle**. In the returned `waveform`, numeric samples are rounded to two decimal places. Do not treat the example's diagnostic label, confidence, fault ID, or timing as a guarantee for this sample file.

#### Key response fields

| Field | Type | Description |
| --- | --- | --- |
| `episode.filename` | string | Submitted filename |
| `episode.n_cycles` | integer | Number of processed cycles |
| `episode.samples_per_phase` | integer | Default `20` |
| `episode.phases` | integer | Default `3` |
| `episode.sample_rate_hz` | integer | Default `1000` |
| `episode.source` | string | `file` for this endpoint |
| `verdict.label` | string | Aggregated episode-level classification |
| `verdict.healthy` | boolean | Whether the episode-level result is healthy |
| `verdict.confidence` | number | Mean confidence of cycles selected for the verdict |
| `verdict.alternatives` | array | Up to two alternative labels with averaged probabilities |
| `verdict.first_fault_cycle` | integer or null | Zero-based first cycle classified with the winning fault label; null for healthy verdict |
| `cycles[].index` | integer | Zero-based cycle position |
| `cycles[].rms` | 3-number array | RMS currents in amperes, ordered A/B/C |
| `cycles[].unbalance` | number | Relative phase RMS imbalance |
| `cycles[].distortion` | number | Non-fundamental energy fraction |
| `cycles[].label` | string | Per-cycle classification |
| `cycles[].confidence` | number | Per-cycle prediction confidence |
| `cycles[].healthy` | boolean or null | Per-cycle healthy flag; usable for timeline coloring |
| `cycles[].fault_id` | integer or null | Original fault code when supplied by CNN |
| `waveform` | array of arrays | `n_cycles × 60` phase-major samples |
| `in_distribution` | boolean | `false` if the amplitude check fails or, for the CNN, `ood.flagged` is true |
| `inference_ms` | number | Server-side prediction/feature-processing elapsed time in milliseconds |
| `model_version` | string | Active model version |
| `model_backend` | string | Active backend (`cnn` or `rules`) |
| `taxonomy` | string | Label taxonomy identifier |
| `ood` | object or null | CNN energy-score check (below); `null` for the rules backend or when no matching threshold is loaded |
| `ood.flagged_fraction` | number | Share of cycles whose energy score is above `ood.threshold` |
| `ood.flagged` | boolean | `true` when `flagged_fraction` is above `ood.episode_min_fraction` (0.5) |

#### Out-of-distribution (OOD) check

Added after the MS4 TF feedback. For the CNN, each cycle gets an energy score, `-T * logsumexp(logits / T)` (larger = less like the training data), from the same forward pass as the prediction. The threshold in `models/cnn/ood_threshold.json` is the 95th percentile on the 58,227 validation cycles, made by `ml/ms4/fit_ood_threshold.py`:

| Check | Result |
| --- | --- |
| Normal cycles above the threshold (validation / test) | 5.0% / 4.99% |
| Synthetic phase-A dropout cycles above the threshold | 63%; AUROC test vs dropout 0.75 |
| Synthetic phase-B dropout cycles above the same threshold | 13,969 / 57,639 (24.24%) |
| Synthetic phase-C dropout cycles above the same threshold | 44,017 / 57,639 (76.37%) |
| Real sample episodes in `backend/sample_data/real_candidates` | none flagged |

Each synthetic dropout zeros one channel across all 20 time steps of the same test cycles. Sensitivity was lowest for phase B. These are cycle-level detection rates.

The threshold is used only when its `model_md5` matches the loaded model and its fitted temperature equals the serving temperature; otherwise the check is off (`ood: null`) and a WARNING `ood_load` event is logged. Predictions are never changed by it. **This is a screening hint, not a safety alarm:** phase-A dropout is a synthetic stress test, not real unknown faults, and the false-alarm rate on normal cycles is about 5%. The `predict` log event records `amplitude_ok`, `ood_flagged` and `ood_fraction`.

**Reproducing the MS5 comparison.** From the project root run
`python ml/ms5/check_phase_dropout.py --data-dir /path/to/validation-and-test-files`
in the ML environment. Both scores use the same 48 logits and serving temperature. Each has its own
95th-percentile validation cutoff. Energy flagged 36,391 / 13,969 / 44,017 of
57,639 cycles for A / B / C respectively. MSP (1 minus maximum calibrated
probability) flagged 1,725 / 1,549 / 1,757. On the original cycles the counts
were 2,877 for Energy and 2,869 for MSP.

**Broader stress test.** Append `--stress-report /tmp/ood_results.csv` to the
command above to reproduce the [per-case results](../ml/ms5/ood_stress_results.csv).
The 70 transformations cover complete and partial channel loss, frozen readings,
DC offsets, drift, gain, noise, spikes, clipping, polarity reversal, swapped
channels, sample lag/hold, injected harmonics and a compound shift. The original
test set is the control. Each case starts from the same 57,639 cycles. Amplitudes
expressed in “scale” use the frozen preprocessing scale for the affected channel.
Noise and spikes use a fixed seed. The scenario strengths are experimental settings.

With clean-input Energy flags at 4.99%, the same detector flagged 55.63–87.69%
under pairwise channel swaps, 20.52–41.96% under single-sample lag, and 4.20%
when all channels were multiplied by 1.5. When all three channels were zeroed,
every input became the same all-zero waveform and both methods flagged zero.
MSP also exceeded Energy for a negative one-scale C offset (60.61% vs 49.24%).
The upload validator now returns HTTP 422 before inference when all three phases are exactly zero throughout the analyzed episode. A zero cycle within an otherwise nonzero episode remains valid input. The stress results above describe the scores of the CNN itself.

Percentages use all cycles in each case. For clipping, some inputs already fall
within the clipping range; `changed_cycles` gives the number actually modified.
New/lost Energy flags are paired against each original cycle. Scenarios share
source data. Results describe sensitivity to these transformations; they do not
estimate detection of unknown physical faults, unseen converter hardware or
real operating regimes. Those require separately sourced and labeled evaluations.

**Checking a GKE rollout.** In Logs Explorer, scope to the new API pod and
container using the resource labels. Filter on
`resource.type="k8s_container" AND jsonPayload.event="ood_load"`.
Verify `enabled=true`, the expected calibration temperature and threshold.
Run the sample request in section 3 against the deployed URL. Check that
`ood` is populated and that the corresponding `predict` event reports the
CNN backend and the same OOD flagged fraction. Record the deployed revision,
pod, timestamp and response alongside the two log events.

#### Episode verdict aggregation

The backend identifies cycles marked `healthy=false`. If faulty cycles account for **at least 10%** of the episode (and at least one cycle), it chooses the **most frequent faulty label** as the verdict. Otherwise it returns the backend's healthy label. The verdict confidence is the mean confidence among cycles selected for that verdict. This is aggregation of predictions, **not a comparison with ground-truth `id_error`**.

### Prediction errors

| HTTP status | Condition |
| --- | --- |
| `413 Payload Too Large` | Uploaded file exceeds 60 MiB |
| `422 Unprocessable Entity` | Unsupported extension, malformed/empty JSON, invalid cycle width, non-finite values or other parser error; missing multipart `file` also produces FastAPI validation error |
| `5xx` | Unexpected model/server failure (exact status depends on the failure) |

FastAPI errors generally use a JSON object with a `detail` field. For example:

```json
{"detail": "File is larger than 60 MB."}
```

## 4. RAG status

### `GET /api/rag/status`

```bash
curl -sS "$BASE_URL/api/rag/status"
```

Response: `200 OK` (`RagStatus`, illustrative):

```json
{
  "available": false,
  "collection": "<configured-collection>",
  "chunks": 0,
  "reason": "<runtime explanation or null>"
}
```

| Field | Type | Description |
| --- | --- | --- |
| `available` | boolean | Whether the RAG knowledge base is usable |
| `collection` | string | Vector-store collection name |
| `chunks` | integer | Number of indexed chunks |
| `reason` | string or null | Unavailability explanation if provided |

RAG availability is separate from prediction availability: `/api/predict` can operate even when RAG services are unavailable.

## 5. RAG explanation

### `POST /api/rag/explain`

Send `Content-Type: application/json`. The request includes the existing prediction's `verdict` and `episode` objects, a question, and optional context statistics. The simplest frontend flow is to obtain a `/api/predict` response first and reuse its `verdict` and `episode`.

Request schema (`ExplainRequest`):

| Field | Required | Type / default |
| --- | --- | --- |
| `verdict` | Yes | `Verdict` object from `/api/predict` |
| `episode` | Yes | `EpisodeInfo` object from `/api/predict` |
| `question` | No | String; default: `Explain this verdict to a field technician and list what to inspect first.` |
| `mean_unbalance` | No | Number or null |
| `mean_distortion` | No | Number or null |
| `in_distribution` | No | Boolean or null |
| `k` | No | Integer, default `5`, allowed range `1–10` |

Illustrative request:

```json
{
  "verdict": {
    "label": "AC Grid Short Circuit",
    "healthy": false,
    "confidence": 0.87,
    "alternatives": [],
    "first_fault_cycle": 19
  },
  "episode": {
    "filename": "episode_ac_grid_short_circuit.json",
    "n_cycles": 30
  },
  "question": "What should a technician inspect first?",
  "mean_unbalance": 0.12,
  "mean_distortion": 0.08,
  "in_distribution": true,
  "k": 5
}
```

The omitted `EpisodeInfo` fields above have documented Pydantic defaults (`samples_per_phase=20`, `phases=3`, `sample_rate_hz=1000`, `source="file"`).

Example call after saving such a request to `explain_request.json`:

```bash
curl -sS -X POST "$BASE_URL/api/rag/explain" \
  -H "Content-Type: application/json" \
  --data @explain_request.json
```

Response: `200 OK` (`ExplainResponse`, illustrative):

```json
{
  "answer": "<generated explanation for the technician>",
  "passages": [
    {
      "source": "<document identifier>",
      "chunk_index": 3,
      "distance": 0.21,
      "text": "<retrieved document excerpt>"
    }
  ],
  "model": "<configured-generative-model>",
  "latency_ms": 420.0
}
```

Passages are retrieved supporting material, not guaranteed to be present; the response can contain an empty `passages` array.

Errors:

- `422`: Missing/invalid request fields, including `k` outside `1–10`.
- `503`: Knowledge base unavailable; response detail: `The knowledge base is not loaded. Run the RAG indexing pipeline first.`
- `502`: Failure while generating the answer (for example, model quota, credentials, or network access). The server includes the exception type and message in the error detail.

## 6. Image prediction (not yet available)

### `POST /api/predict/image`

Accepts a multipart `file` field but **always raises `501 Not Implemented`** in the supplied `main.py`. It does not run image recognition.

```bash
curl -i -X POST "$BASE_URL/api/predict/image" \
  -F "file=@scope_photo.jpg"
```

Response:

```json
{
  "detail": "Reading waveforms from a scope photo ships in milestone 4. For now, upload the logger's .json or .csv export."
}
```

## Notes for frontend and deployment

- For the episode timeline, use **`cycles[].healthy`** to mark healthy versus fault cycles; avoid assuming a specific string label when the backend can be CNN or rules.
- Read `taxonomy` and `classes` from `/api/model` to determine the active label set.
- `fault_id` is optional and should not be assumed present for rules-based inference.
- The API configures CORS with wildcard origins, methods, and headers. This is what the supplied source does; deployment security requirements may call for tighter settings.
- Structured prediction/explanation events are emitted through `log_event`; the exact logging destination is configured outside these two API source files.
- The provided files **do not establish** the live Cloud Run URL, authentication requirements imposed by infrastructure, or whether the cloud deployment currently has a working CNN/RAG backend. Verify those in the deployed environment before publishing operational claims.

## Implementation references

- `backend/app/main.py`: routes, runtime backend selection, status codes, verdict aggregation.
- `backend/app/schemas.py`: Pydantic request and response contracts.
- `backend/app/parsing.py`: JSON/CSV episode parsing, sample shape, and cycle limits.
