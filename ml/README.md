# ConverterIQ ML pipeline

Containerized data processing, model training and inference for converter
fault classification from three-phase current snapshots. Two stages, two
folders:

```
ml/data/id_mea_2.json          src/preprocess.py                 modeling/train_baselines.py
 386,705 raw records     ──►   episode-aware 70/15/15 split ──►  modeling/train_final_cnn.py
 (Zenodo export)               saturation filter                 modeling/inference.py
                               (N,20,3) tensors                  data/processed/final_cnn_k5_alpha040.keras
                               data/processed/*.npy              modeling/*_results.json
```

| Folder | Role | Documentation |
|---|---|---|
| `src/` | Stage 1: ingestion and preprocessing. Reproduces the notebook's split exactly | this file, section "Preprocessing" |
| `modeling/` | Stage 2: classical baselines, the frozen final CNN, and an inference script that turns one waveform into structured output for the backend and the LLM layer | [`modeling/README.md`](modeling/README.md) |
| `experiments/` | Historical experiment results (including EDA and candidate selection) and run logs | [`notebook_results.md`](experiments/notebook_results.md) |
| `data/` | Raw JSON (git-ignored), processed arrays (git-ignored), trained model + channel scale (committed) | — |

The original exploratory notebooks were removed in MS4 after conversion to reproducible Python scripts. The historical results remain in the experiment record.

## Dataset

| | |
|---|---|
| Source | Simulated three-phase currents from the [Power Converter Fault Diagnosis Dataset](../README.md#dataset-and-sample-recordings) on Zenodo (CC BY 4.0). Place `id_mea_2.json` in `ml/data/`. |
| Records | 386,705 snapshots; each is 60 values = 20 samples x 3 phases, phase-major (`A0..A19 B0..B19 C0..C19`) at 1 kHz |
| Labels | `id_error` 0 = healthy (71.5% of rows) plus 47 fault codes |
| Structure | Strict healthy -> fault -> healthy pattern; 16,813 fault episodes, 0 fault->fault transitions |
| Split unit | **Block** = one healthy run + the following fault run. Stratified by fault label, 70/15/15 -> 11,770 / 2,522 / 2,522 blocks |
| Leakage checks | No block in two splits; no fault episode spans a split; all 48 labels present in every split |
| Quality rule | Rows with any value within 1% of 2^30 are rail/clipping artifacts, excluded **after** the split is fixed (604 rows, 0 episodes lost) |
| Model rows | train 270,235 · val 58,227 · test 57,639 |
| Scaling | Signed `asinh(x / s_c)`, `s_c` = training-set median |x| per phase (3840.26 / 3853.79 / 3835.45), saved as `data/processed/channel_scale.npy` |

## Preprocessing (`src/preprocess.py`)

1. Stream `row_id`, `timestamp`, `id_error` from the raw JSON and flag saturated rows.
2. Reconstruct label runs and healthy->fault blocks.
3. Stratified block split with seed 42; assert the three leakage checks.
4. Apply the saturation filter; write `split_manifest.csv` and `model_manifest.csv`.
5. Build `(N, 20, 3)` float32 tensors and compute `channel_scale`.

Writes `data/processed/{X,y}_{train,val,test}.npy`, `channel_scale.npy`,
`preprocess_summary.json`, and a timestamped log under `data/processed/logs/`.
Verified against the notebook: identical row counts and channel scale.

## Models, hyperparameters and results

Documented in [`modeling/README.md`](modeling/README.md). Historical model-selection summary (held-out test, opened once; not the MS4 Vertex CNN evaluation):

| Model | Accuracy | Balanced acc. | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|
| Decision tree | 0.861 | 0.640 | 0.641 | 0.860 |
| Random forest | **0.884** | 0.623 | 0.634 | **0.869** |
| **1D CNN k5 α0.40** | 0.794 | **0.740** | **0.657** | 0.826 |

CNN: Conv1D 32->64->128 (kernel 5) -> Flatten -> Dense 64 -> Dropout 0.3 -> Softmax 48, 218,928 params, Adam 1e-3, batch 256,
class weights `balanced^0.40`, selection on validation macro-F1. Selected because accuracy is dominated by the 71% healthy class;
balanced accuracy and macro-F1 measure fault detection. The full search (6 stage-2 and 4 stage-3 candidates) and the confusion
analysis are in `experiments/notebook_results.md`.

## Versions

| Component | Version |
|---|---|
| Model artifact | `data/processed/final_cnn_k5_alpha040.keras` (committed) + `channel_scale.npy` |
| Python / TensorFlow | 3.11 / `tensorflow-cpu>=2.16`, pinned in `uv.lock` |
| Data | `id_mea_2.json`, 386,705 records |

## Deployment contract: train offline, deploy the artifact

Training is an offline job and is never part of a build or deployment. The deployable
unit is the saved model plus its scaler:

| Artifact | Path | Produced by |
|---|---|---|
| Trained CNN | `ml/data/processed/final_cnn_k5_alpha040.keras` (committed, 2.6 MB) | `modeling/train_final_cnn.py` (service `ml-train`) |
| Channel scale | `ml/data/processed/channel_scale.npy` (committed) | `src/preprocess.py`, re-saved by training |
| Inference wrapper | `modeling/inference.py` | loads both, returns structured JSON for one cycle |

- **Milestone 2 (historical):** the live backend uses the rule-based stand-in in `backend/app/model.py`
  (`rules-v0`). The trained CNN exists, is committed, and can be exercised with
  `docker compose run --rm ml-infer ...`, but it is not yet behind the API.
- **Milestone 3:** `backend/app/model.py` loads the committed `.keras` and `channel_scale.npy`
  at startup (or an ONNX export of them) and calls the same logic as `inference.py`. The 48 raw
  codes are mapped onto the 8 product labels. No training code or raw data enters the backend
  image; `ml-train` is only ever run by hand to produce a new artifact, which is then committed
  and picked up by the next backend build.

For the MS4 serving configuration, use the recalibrated Vertex-trained CNN in `models/cnn/` (see the [model provenance and serving files](../models/cnn/README.md) and [deployment guide](../mlops/README_DEPLOY.md)). The training commands below are offline workflows, not deployment steps.

## Run it

Raw JSON at `ml/data/id_mea_2.json` (git-ignored). From the repo root:

```bash
docker compose run --build --rm ml-preprocess          # stage 1, ~2 min -> data/processed/
docker compose run --build --rm ml-baselines           # decision tree + random forest -> modeling/baseline_results.json
docker compose run --build --rm ml-train               # retrain only when you want a new artifact (~1 h CPU); not part of deployment
docker compose run --build --rm ml-evaluate            # test metrics (raw + T=1.1395) -> data/processed/test_metrics.json
docker compose run --build --rm ml-infer --input data/examples/one_cycle.json --output data/examples/one_cycle_out.json
```

Without Docker (needs `uv`), from `ml/`: `uv sync`, then `uv run python -m src.preprocess`,
`uv run python modeling/train_baselines.py --data-dir data/processed --output modeling/baseline_results.json`, etc.

## Evidence on the branch

- `experiments/preprocess_run/preprocess-*.log`: stage 1 inside the container, reproducing the notebook counts.
- `modeling/baseline_results.json`, `modeling/experiment_results.json`: results of the training scripts.
- `data/processed/final_cnn_k5_alpha040.keras`: the trained model used by `inference.py`.
- `experiments/notebook_results.md`: all search candidates and failure modes.

## Historical next-iteration plan

1. Confused fault families (16-19, 32-38): inspect whether separable in a 20-sample window; merge into product-level labels if not.
2. Calibrate confidences (temperature scaling on validation); the UI displays them.
3. Chronological split to estimate drift between early and late experiments.
4. Wire `modeling/inference.py` into `backend/app/model.py` (Milestone 3), mapping 48 codes onto the 8 product labels.
5. OOD detection per the plan in `modeling/README.md`; current uncertainty flags are heuristics.
