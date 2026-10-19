# ConverterIQ ML pipeline

Containerized data processing and model training for converter fault
classification from three-phase current snapshots. The notebooks in
`notebooks/` are the exploration record; `src/` is the same logic as
reproducible scripts, run inside the `ml` container.

```
data/id_mea_2.json          src/preprocess.py                     src/train.py
 386,705 raw records  ──►   episode-aware 70/15/15 split    ──►   baselines + 1D CNN
 (Zenodo export)            saturation filter                     val macro-F1 selection
                            (N,20,3) tensors, asinh scale          held-out test report
                            data/processed/                        experiments/<run>/
```

## Dataset

| | |
|---|---|
| Source | Zenodo three-phase converter current dataset, file `id_mea_2.json` (raw JSON, not committed; place at `ml/data/`) |
| Records | 386,705 snapshots; each is 60 values = 20 samples × 3 phases, phase-major (`A0..A19 B0..B19 C0..C19`) at 1 kHz |
| Labels | `id_error` 0 = healthy (71.5% of rows) plus 47 fault codes, ≈1,500–2,500 rows each |
| Structure | Strict healthy → fault → healthy pattern; 16,813 fault episodes, 0 fault→fault transitions |
| Split unit | **Block** = one healthy run + the following fault run (one experiment). Stratified by fault label, 70/15/15 → 11,770 / 2,522 / 2,522 blocks |
| Leakage checks | No block in two splits; no fault episode spans a split; all 48 labels present in every split |
| Quality rule | Rows with any value within 1% of ±2³⁰ are rail/clipping artifacts → excluded **after** the split is fixed (604 rows, 0 episodes lost) |
| Model rows | train 270,235 · val 58,227 · test 57,639 |
| Scaling | Signed `asinh(x / s_c)`, `s_c` = training-set median |x| per phase (≈3,840 / 3,854 / 3,835). Chosen over z-scoring because the top 1% of values are 10³–10⁵× the median |

## Models

Selection metric is **validation macro-F1**; accuracy is dominated by the healthy class.

| Model | Input | Key settings |
|---|---|---|
| Dummy (most frequent) | 60-d flat | reference floor |
| Decision tree | 60-d flat | `class_weight=balanced`, unlimited depth, seed 42 |
| Random forest | 60-d flat | 200 trees, `class_weight=balanced_subsample`, seed 42 |
| **1D CNN (final)** | (20, 3) asinh-scaled | Conv1D 32→64→128 (kernel 5, same padding, ReLU) → Flatten → Dense 64 → Dropout 0.3 → Softmax 48; no batch-norm, no pooling |

### CNN hyperparameters

| Hyperparameter | Value | How chosen |
|---|---|---|
| kernel_size | 5 | Stage-2 sweep over {5, 7} |
| class-weight exponent α | 0.40 | `w_c = balanced_c^α`, renormalised to mean 1; sweep over {0.35, 0.40, 0.45}. α=0.45 gave +0.002 macro-F1 but a higher healthy false-alarm rate |
| optimizer / lr | Adam, 1e-3 | ReduceLROnPlateau ×0.5, patience 3, min 1e-6, on val macro-F1 |
| batch size | 256 | |
| epochs | ≤70, EarlyStopping patience 8 on val macro-F1 | Stage-2 (35 epochs) had not converged; Stage-3 extended the 4 finalists |
| parameters | 218,928 | |
| seed | 42 (NumPy, sklearn, TF) | |

### Results (from the notebook run, held-out test set)

| Model | Accuracy | Balanced acc. | Macro-F1 | Weighted-F1 | Healthy false-alarm |
|---|---:|---:|---:|---:|---:|
| Decision tree | 0.861 | 0.640 | 0.641 | 0.860 | – |
| Random forest | **0.884** | 0.623 | 0.634 | **0.869** | – |
| **1D CNN k5 α0.40** | 0.794 | **0.740** | **0.657** | 0.826 | 18.5% |

The CNN wins on the metrics that matter for fault detection (balanced accuracy,
macro-F1) at the cost of a higher false-alarm rate on healthy rows. The six
Stage-2 and four Stage-3 candidates are tabulated in `experiments/notebook_results.md`.

## Versions

| Component | Version |
|---|---|
| Model artifact | `final_cnn_k5_alpha040.keras` (notebook); scripts write `experiments/<run>/model.keras` |
| Python | 3.11 |
| TensorFlow | `tensorflow-cpu>=2.16` (pinned in `uv.lock`) |
| scikit-learn, numpy, pandas, ijson | pinned in `uv.lock` |
| Data | `id_mea_2.json`, 386,705 records |

## Run it

The raw JSON must be at `ml/data/id_mea_2.json` (it is git-ignored). From the repo root:

```bash
docker compose run --build --rm ml-preprocess                      # ~2 min, writes ml/data/processed/
docker compose run --build --rm ml-train --epochs 3 --limit 20000 --skip-rf   # smoke test, ~3 min on CPU
docker compose run --rm ml-train                                   # full run, ~1 h on CPU
```

Without Docker (needs `uv`):

```bash
cd ml
uv sync
uv run python -m src.preprocess
uv run python -m src.train --epochs 3 --limit 20000 --skip-rf
```

Each training run writes `experiments/<run_name>/` with `train.log`, `config.json`,
`history.csv`, `metrics.json`, `test_report.csv`, `model.keras`. Preprocessing logs go
to `data/processed/logs/`.

## Experiment log

- `experiments/notebook_results.md`: all candidates from the two-stage CNN search and
  the final comparison, with the observed failure modes.
- `experiments/<run_name>/`: output of each scripted run (committed for the smoke-test
  run used as Milestone 2 evidence; full-run model files are not committed).

## Next iteration

1. **Confused fault families.** Classes 16–19 and 32–38 collapse into one another
   (up to 71% confusion). Inspect whether these are distinguishable at all from a
   20-sample current window; if not, merge them into families for the product-facing
   label set.
2. **Calibration.** Softmax confidence is used in the UI; add temperature scaling on
   the validation set so the displayed confidence is meaningful.
3. **Chronological split.** The current split is random at block level. Add a
   time-ordered split to estimate drift between early and late experiments.
4. **Serving.** Export the Keras model to ONNX and wire it into
   `backend/app/model.py`, mapping the 48 raw codes onto the 8 product labels
   the UI already displays (Milestone 3).
