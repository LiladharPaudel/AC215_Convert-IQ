# ConverterIQ MS3 — CNN calibration, lightweight OOD baseline, and 48→8 labels

## Scope and status

This contribution **does not retrain** the frozen MS2 1D CNN (`ml/data/processed/final_cnn_k5_alpha040.keras`). It reuses the train-derived `channel_scale.npy`. Experiments were run on the original MS2 validation/test splits, with calibration fit on validation only. The supplied scripts were unit-tested locally; the project team also ran real CNN Docker inference and shared a successful `context.json`. Full repository-wide integration, backend wiring and DVC/GCS integration are **not** claimed here.

### Measured results (reported from the user's actual Docker runs)

| Evaluation | Before / method A | After / method B | Notes |
|---|---:|---:|---|
| Optimal temperature (validation logits) | — | 1.139507291388083 | Positive scalar, fitted on 58,227 validation samples |
| Test accuracy | 0.794427 | 0.794427 | Unchanged |
| Test ECE-15 | 0.055887 | 0.053469 | Lower is better |
| Test Brier score | 0.217186 | 0.216042 | Lower is better |
| Test NLL | 0.390099 | 0.390268 | Slight worsening on test |
| Phase-A-dropout AUROC | MSP 0.4235 | Energy 0.9027 | 1,000 original ID + same 1,000 synthetically corrupted OOD examples; seed=42 |
| Phase-A-dropout FPR95 | MSP 0.9620 | Energy 0.9210 | High false-positive rates; NOT production-grade OOD alarms |

**OOD caveat:** Phase-A dropout is a *synthetic sensor-corruption stress test*, not real-world unknown fault detection. AUROC alone does not establish a usable operating threshold. Do **not** deploy either OOD score as a safety alarm without further validation.

**Mapping caveat:** Product taxonomy is a *semantic grouping defined for ConverterIQ*, NOT the paper's hybrid UMAP fault-space clusters. The 8 labels include Healthy. Fault ID 12 (grid impedance) is intentionally grouped with grid disturbances. Verify that CNN output column `k` is exactly original `id_error=k`; this has not been conclusively established from the label generation script.

## Key paths

- `ml/modeling/inference.py`: legacy-compatible JSON output plus calibrated 48-class and aggregated 8-class predictions.
- `ml/modeling/fault_mapping.json`, `fault_mapping.py`: 48 original fault IDs to eight product groups.
- `ml/modeling/test_*.py`: unit tests, independent of TensorFlow for test execution.
- `ml/ms3/export_ms3_predictions.py`: export validation/test logits and probabilities.
- `ml/ms3/temperature_scaling_logits.py`: fit temperature on validation logits and evaluate on test.
- `ml/ms3/plot_reliability.py`: reliability plots.
- `ml/ms3/evaluate_dropout_msp.py`, `evaluate_dropout_energy.py`: fixed-seed sensor dropout benchmark.

## Reproducible runtime

Run commands from **repository root**, not `ml/modeling`. This repository already has `ml/Dockerfile`, `ml/pyproject.toml`, `ml/uv.lock` and a trained model. The tested Mac workflow used Linux AMD64 because the locked `tensorflow-cpu==2.21.0` did not have the required Linux ARM64 wheel.

```bash
docker build --platform linux/amd64 -t converteriq-ml:ms3 -f ml/Dockerfile ml
mkdir -p ml/results/ms3/inference
```

After restoring MS2's original (not pre-scaled) `X_val.npy`, `y_val.npy`, `X_test.npy`, `y_test.npy` to `ml/data/processed/`, generate prediction artifacts:

```bash
docker run --rm --platform linux/amd64 \
  -v "$(pwd)/ml/data:/ml/data:ro" \
  -v "$(pwd)/ml/ms3:/ml/ms3:ro" \
  -v "$(pwd)/ml/results:/ml/results" \
  converteriq-ml:ms3 python ms3/export_ms3_predictions.py \
  --data-dir data/processed --out-dir results/ms3
```

Fit temperature from **original logits**:

```bash
docker run --rm --platform linux/amd64 \
  -v "$(pwd)/ml/ms3:/ml/ms3:ro" \
  -v "$(pwd)/ml/results:/ml/results" \
  converteriq-ml:ms3 python ms3/temperature_scaling_logits.py \
  --val-logits results/ms3/val_logits.npy --val-labels results/ms3/y_val.npy \
  --test-logits results/ms3/test_logits.npy --test-labels results/ms3/y_test.npy \
  --out results/ms3/calibration_logits
```

Generate reliability diagram:

```bash
docker run --rm --platform linux/amd64 \
  -v "$(pwd)/ml/ms3:/ml/ms3:ro" \
  -v "$(pwd)/ml/results:/ml/results" \
  converteriq-ml:ms3 python ms3/plot_reliability.py \
  --val-logits results/ms3/val_logits.npy --val-labels results/ms3/y_val.npy \
  --test-logits results/ms3/test_logits.npy --test-labels results/ms3/y_test.npy \
  --temperature-json results/ms3/calibration_logits/temperature.json \
  --out results/ms3/reliability
```

OOD benchmark (phase-A sensor dropout; output saved locally):

```bash
docker run --rm --platform linux/amd64 \
  -v "$(pwd)/ml/data:/ml/data:ro" \
  -v "$(pwd)/ml/ms3:/ml/ms3:ro" \
  -v "$(pwd)/ml/results:/ml/results" \
  converteriq-ml:ms3 python ms3/evaluate_dropout_msp.py \
  --data-dir data/processed --id-logits results/ms3/test_logits.npy \
  --temperature-json results/ms3/calibration_logits/temperature.json \
  --out results/ms3/ood_dropout --n-samples 1000 --seed 42

docker run --rm --platform linux/amd64 \
  -v "$(pwd)/ml/data:/ml/data:ro" \
  -v "$(pwd)/ml/ms3:/ml/ms3:ro" \
  -v "$(pwd)/ml/results:/ml/results" \
  converteriq-ml:ms3 python ms3/evaluate_dropout_energy.py \
  --data-dir data/processed --id-logits results/ms3/test_logits.npy \
  --temperature-json results/ms3/calibration_logits/temperature.json \
  --dropout-dir results/ms3/ood_dropout \
  --out results/ms3/ood_dropout/energy_comparison.json
```

## Single-waveform inference

Input `ml/data/sample_waveform.json` must contain `waveform` with exactly 20 rows and 3 columns (or `mea_value` of length 60, phase-major). The LLM-ready context JSON from MS2 is **not** raw waveform input.

```bash
docker run --rm --platform linux/amd64 \
  -v "$(pwd)/ml/modeling:/ml/modeling:ro" \
  -v "$(pwd)/ml/data:/ml/data:ro" \
  -v "$(pwd)/ml/results:/ml/results" \
  converteriq-ml:ms3 python modeling/inference.py \
  --input data/sample_waveform.json \
  --output results/ms3/inference/context.json \
  --model data/processed/final_cnn_k5_alpha040.keras \
  --scale data/processed/channel_scale.npy \
  --temperature-json results/ms3/calibration_logits/temperature.json
```

Existing JSON keys `model_output`, `signal_features`, `uncertainty` are preserved and `product_output` is added. Output can be supplied to the backend/agent team as a stable example, but backend/agent implementation is a separate task. Note: only 48-way calibration was evaluated; **8-way aggregated probabilities were not independently calibrated**. Existing low-confidence and margin thresholds remain unvalidated after calibration.

## Tests

```bash
# In a local environment with numpy and pytest:
python -m pytest ml/modeling/test_fault_mapping.py ml/modeling/test_inference_integration.py -q
```

The existing Docker image may not include `pytest`; do not silently change shared project dependencies. Full real-model smoke check is the single-waveform inference command above.

## Git commit policy

**Commit:** scripts, mapping files, tests, this README, the *validation-fitted* `temperature.json`, a small `context.json` example (after reviewing content), optional metrics JSON/CSV and reliability PNG. If copying results into `docs/` (recommended), label them as measurements from the MS3 experiments.

**Do not commit:** `X_*.npy`, `y_*.npy`, large logits/probs arrays, virtual environments, transient caches, model backup copies, keys, credentials, or private data. **Do not add an ignore rule that hides already tracked MS2 model or scale artifacts.** Check `git status`, `git diff --cached --stat`, and `git diff --cached --name-only` before committing.

**Environment caveat:** The existing Dockerfile's `uv sync --frozen ... || uv sync` fallback can resolve unlocked dependencies on failure. For a later coordinated reproducibility change, prefer an explicit locked sync after verifying the lockfile/platform combination, rather than changing team infrastructure unexpectedly in this ML-only commit.
