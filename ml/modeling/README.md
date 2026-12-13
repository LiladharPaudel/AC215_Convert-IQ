# ConverterIQ — Modeling Deliverables

## MS5 model selection and release checks

The serving model is the Vertex-trained `fine-leaf-3` CNN. The [serving metadata](../../models/cnn/metadata.json) identifies its package. The table below compares three models on the held-out test split. The release workflow uses a separate set of 58,227 validation cycles to compare a candidate against the deployed reference and frozen baseline.

### Why retain this CNN?

Random Forest had the highest overall test accuracy (88.41%). The CNN had the best balanced accuracy (73.52%) and macro-F1 (65.57%). These metrics give each of the 48 classes equal weight. The application combines the calibrated probabilities into eight [display categories](fault_mapping.json). The gate examines each original class so a decline within a group remains visible.

| Validation run | Macro-F1 | ECE (15 bins) | Decision |
| --- | ---: | ---: | --- |
| [3 epochs](../results/ms5/gate-runs/plumbing-3ep-20261212063422/gate-report.json) | 0.4214 | 0.0308 | Reject. Macro-F1 and 36 class recall checks failed. |
| [70 epochs](../results/ms5/gate-runs/full-70ep-20261212065346/gate-report.json) | 0.6591 | 0.0550 | Reject. ECE and eight class recall checks failed. |
| [Live model as candidate](../results/ms5/gate-runs/dryrun-live-20261213/gate-report.json) | 0.6567 | 0.0522 | Pass. The team closed the dry-run PR after CI without releasing it. |

The [release policy](../ms5/model_quality_gate/README.md) and [per-class floors](../ms5/model_quality_gate/validation_recall.csv) explain the thresholds. The candidate temperature is fitted on validation data. Use the held-out results below when reporting generalization.

### How the API screens unfamiliar recordings

The CNN produces one set of logits per cycle. The [serving code](../../backend/app/serving.py) uses these logits for classification and energy scoring. The current [threshold](../../models/cnn/ood_threshold.json) is `-10.154226`. More than half the cycles must exceed it for an episode warning. A model or temperature mismatch disables this screen.

The [70-shift benchmark](../ms5/ood_stress_results.csv) compares Energy with maximum softmax probability (MSP). Under simulated phase-B dropout, Energy flagged 24.24% of test cycles and MSP flagged 2.69%. Both missed complete signal loss on all three phases. The [API validator](../../backend/app/parsing.py) rejects entirely zero recordings before inference. See [the API guide](../../backend/API.md#out-of-distribution-ood-check) for reproduction steps and limitations.

### Experiment tracking

[W&B tracking](wandb_tracking.py) is optional. Set `WANDB_ENABLED=0` to disable it or `WANDB_MODE=offline` to log locally. The MS4 links below document the source training run and later evaluation. The [MS5 workflow](../../docs/ms5/ML_WORKFLOW.md) records gate reports in GitHub Actions. The [promotion script](../ms5/promote_candidate.py) writes `wandb_run: null` for a new bundle. Use its training run ID and gate report for traceability.

## MS4 — Verified model comparison (December 1, 2026)

The current serving model is the Vertex AI-trained `fine-leaf-3`
1D-CNN, model version `cnn-k5-a040-T1.01-40ba3cb5`.

### Experimental configuration

| Parameter | Decision Tree | Random Forest | Vertex 1D-CNN |
|---|---|---|---|
| Input | Flattened 60 values | Flattened 60 values | 20 timesteps, 3 channels |
| Training samples | 270,235 | 270,235 | 270,235 |
| Test samples | 57,639 | 57,639 | 57,639 |
| Classes | 48 | 48 | 48 |
| Random seed | 42 | 42 | 42 |
| Class weighting | balanced | balanced_subsample | alpha = 0.40 |
| Model configuration | sklearn decision tree | 200 trees | kernel size 5 |
| Training epochs | N/A | N/A | 70 (best epoch 65) |

The classical baselines were rerun locally with Python 3.11.4,
NumPy 2.4.6, scikit-learn 1.9.1 and W&B 0.31.0.
The CNN was trained on Vertex AI.

### Held-out test performance

| Model | Accuracy | Balanced Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|
| Decision Tree | 86.11% | 64.00% | 64.05% | 85.97% |
| Random Forest | **88.41%** | 62.28% | 63.44% | **86.86%** |
| Vertex 1D-CNN | 79.64% | **73.52%** | **65.57%** | 82.73% |

![MS4 comparison](../results/ms4/baseline-comparison/model_comparison.png)

Random Forest achieves the highest overall accuracy and weighted F1, while the Vertex 1D-CNN achieves the highest balanced accuracy and macro-F1. Relative to Random Forest, the CNN improves balanced accuracy by 11.25 percentage points and macro-F1 by 2.13 percentage points, at the cost of lower overall accuracy and weighted F1.

These results support retaining the CNN for imbalanced fault classification, where performance across classes matters. Performance on specific critical fault classes requires further per-class evaluation.

### Reproducibility and data identity

The eight classical baseline metrics differ from the original
`baseline_results.json` by less than 0.1 percentage points.
Maximum absolute difference: 0.0913 percentage points.

The original baseline JSON is retained unchanged. The W&B-enabled
rerun is stored separately in
[baseline_results_ms4_wandb.json](baseline_results_ms4_wandb.json).

The CNN and baseline test feature/label files were checked using
SHA-256, and the exported CNN test labels match the baseline labels.

### Calibration of the promoted CNN

Temperature `1.0121313057324515` was fitted on validation logits
only. The held-out test set was not used to optimize temperature.

| Test metric | Raw (T=1) | Calibrated |
|---|---:|---:|
| Accuracy (48-class) | 79.6423% | 79.6423% |
| NLL | 0.383694 | 0.383806 |
| ECE (15 bins) | 5.3786% | 5.4070% |
| Brier score | 0.214437 | 0.214357 |

Temperature scaling slightly improved validation NLL but did not
improve held-out test NLL or ECE relative to T=1.
The 48-class top-1 predictions are unchanged.

### Experiment tracking and evidence

- [Classical baselines: solar-star-4](https://forge.coreweave.com/wandb/chingc28-harvard-university/converter-iq/runs/zffp1p82)
- [Selected CNN training: fine-leaf-3](https://forge.coreweave.com/wandb/chingc28-harvard-university/converter-iq/runs/9gt02kv9)
- [CNN test evaluation: focirm7a](https://forge.coreweave.com/wandb/chingc28-harvard-university/converter-iq/runs/focirm7a)
- [Model comparison JSON](../results/ms4/baseline-comparison/model_comparison.json)
- [Reproducibility JSON](../results/ms4/baseline-comparison/reproducibility_comparison.json)
- [W&B run verification](../results/ms4/baseline-comparison/wandb_run_verification.json)
- [Model and dataset verification](../results/ms4/baseline-comparison/model_data_verification.json)
- [W&B screenshots and project links](../../docs/PROJECT_LINKS.md)

The CNN test evaluation run was logged retrospectively from previously
exported logits, without additional training or inference.

### Limitations

The final three-model comparison was completed after deployment and was not an automated pre-deployment quality gate. The original logits export manifest recorded the model path but not its checksum at export time. Subsequent verification established that the current model file matches the W&B training artifact and recorded deployment model identity.

The [MS3 reliability study](../../docs/MS3_MODEL_RELIABILITY.md) evaluated OOD scores offline. The MS5 API now uses the energy screen described above.

---

## Historical MS2 modeling record

The following sections preserve the earlier modeling documentation.
The verified MS4 comparison above supersedes the historical
performance table for the current deployed model.

## Scope for MS2

MS2 focused on an in-distribution, 48-class classifier for three-phase instantaneous current (`id_mea=2`). Its confidence heuristics predate the separate energy check in the serving layer.

## Modeling Work Completed

- Performed EDA on the `id_mea=2` current dataset.
- Reshaped each 60-value measurement record into a `(20, 3)` three-phase waveform.
- Built an episode-aware/block-aware train/validation/test split to reduce leakage from near-duplicate adjacent cycles.
- Removed saturation-like artifact rows after the split was fixed.
- Applied train-only signed `asinh` preprocessing.
- Trained and evaluated a Decision Tree baseline.
- Trained and evaluated a Random Forest baseline.
- Developed and compared multiple 1D CNN configurations.
- Selected the final CNN using validation macro-F1.
- Evaluated the selected model once on the held-out test set.
- Exported representative validation examples for LLM integration.
- Added a reusable inference script that converts a raw waveform into structured model output for downstream LLM/RAG use.

## Dataset and Input Format

Current modeling scope:

- Measurement group: `id_mea = 2`
- Signal: instantaneous three-phase grid current
- Number of classes: 48
- Label `0`: healthy / nominal
- Labels `1–47`: fault classes

Each model input is one electrical cycle with:

- 20 timesteps
- 3 channels: Phase A, Phase B, Phase C
- Shape: `(20, 3)`

Final valid split sizes after quality filtering:

- Train: `(270235, 20, 3)`
- Validation: `(58227, 20, 3)`
- Test: `(57639, 20, 3)`

## Data Files and Versioning

The large processed arrays are **not committed to GitHub** because they are generated intermediate artifacts and are too large for normal Git-based source control.

These files remain outside the repository:

```text
X_train.npy
X_val.npy
X_test.npy
y_train.npy
y_val.npy
y_test.npy
```

They are expected under:

```text
ml/data/processed/
```

when retraining or re-evaluating the models.

The processed arrays are generated by `ml/src/preprocess.py` (run with `docker compose run --build --rm ml-preprocess`). The repository stores the code, experiment configuration, model artifacts, and lightweight metadata needed to reproduce or run the modeling component.

For inference, the full train/validation/test arrays are **not required**. The inference pipeline only needs:

```text
final_cnn_k5_alpha040.keras
channel_scale.npy
inference.py
one input waveform
```

## Preprocessing

The current measurements are heavy-tailed, so the CNN uses signed `asinh` scaling:

```text
x_scaled = asinh(x / channel_scale)
```

`channel_scale` is computed from the training data only and saved as:

```text
ml/data/processed/channel_scale.npy
```

The same scale must be reused unchanged for validation, test, and inference.

No per-record RMS normalization or additional standardization is applied.

## Classical Baselines

The TF specifically requested a Random Forest comparison, so the modeling deliverables retain both Decision Tree and Random Forest baselines.

The baseline script is:

```text
train_baselines.py
```

Historical comparison as previously documented. The CNN row refers to the pre-MS4 model, while the classical baseline values match the later rerun. Use the verified MS4 table above for the current comparison:

| Model | Accuracy | Balanced Accuracy | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| Decision Tree | 0.861066 | 0.640033 | 0.640501 | 0.859717 |
| Random Forest | 0.884141 | 0.622790 | 0.634413 | 0.868589 |
| Final 1D CNN | 0.794427 | 0.740446 | 0.657315 | 0.826432 |

### Interpretation

The Random Forest achieves the highest overall accuracy and weighted F1.

The final 1D CNN achieves the highest balanced accuracy and macro-F1. Therefore, the CNN is preferred for **balanced multi-class fault classification**, while the Random Forest remains an important classical baseline.

## Final CNN

Final architecture:

```text
Conv1D(32)
→ Conv1D(64)
→ Conv1D(128)
→ Flatten
→ Dense(64, ReLU)
→ Dropout(0.3)
→ Dense(48, Softmax)
```

Final configuration:

- Kernel size: `5`
- Class-weight exponent: `alpha = 0.40`
- Optimizer: Adam
- Learning rate: `1e-3`
- Batch size: `256`
- Model-selection metric: validation macro-F1

Saved model:

```text
ml/data/processed/final_cnn_k5_alpha040.keras
```

## Modeling Files

### `train_baselines.py`

Reproduces the final Decision Tree and Random Forest baselines using the processed train/test arrays.

Final baseline configurations:

```text
Decision Tree:
random_state = 42
class_weight = "balanced"

Random Forest:
n_estimators = 200
random_state = 42
n_jobs = -1
class_weight = "balanced_subsample"
```

The script writes baseline metrics to:

```text
baseline_results.json
```

### `train_final_cnn.py`

Trains the frozen final CNN configuration using the processed train and validation arrays.

This script is intended to reproduce the selected final configuration only. It does not repeat the full earlier hyperparameter search.

### `inference.py`

Loads the saved CNN and preprocessing scale and produces structured model output for downstream LLM/RAG use.

Output includes:

- Top-3 predicted fault classes
- Top-1 confidence
- Top-1 / Top-2 probability margin
- Confidence-based uncertainty flags

For the LLM integration prototype, the inference script also computes lightweight signal summaries (RMS per phase and phase-imbalance percentage). These were **not used as engineered input features for model training** and should not be described as a separate feature-extraction modeling stage.

Pipeline:

```text
raw waveform
→ saved channel_scale.npy
→ asinh preprocessing
→ final CNN
→ top-k predictions
→ lightweight signal summaries for LLM context
→ uncertainty flags
→ structured JSON
```

### `baseline_results.json`

Contains the reproducible Decision Tree and Random Forest metrics generated by `train_baselines.py`.

### `experiment_results.json`

Contains the overall modeling experiment summary, including the final Decision Tree / Random Forest / CNN comparison and final model-selection information.

## LLM Integration Contract

The CNN remains the primary numerical classifier.

The LLM is used as an interpretation layer and receives structured model context rather than independently reclassifying the raw waveform.

The current CNN was trained directly on the preprocessed `(20, 3)` waveform input. No separate handcrafted feature-extraction pipeline was used for CNN training.

Representative LLM integration examples are stored separately under:

```text
examples/llm/
```

## Running the Baselines

If the processed arrays are available locally:

```bash
python ml/modeling/train_baselines.py \
  --data-dir ml/data/processed \
  --output ml/modeling/baseline_results.json
```

## Running Final CNN Training

If the processed arrays are available locally:

```bash
python ml/modeling/train_final_cnn.py \
  --data-dir ml/data/processed
```

## Running Inference

Example:

```bash
python ml/modeling/inference.py \
  --input <input_waveform.json> \
  --output <output_context.json> \
  --model ml/data/processed/final_cnn_k5_alpha040.keras \
  --scale ml/data/processed/channel_scale.npy
```

Accepted input formats:

```json
{
  "waveform": [
    [0.0, 0.0, 0.0]
  ]
}
```

with a full `(20, 3)` waveform, or:

```json
{
  "mea_value": []
}
```

with 60 values ordered as:

```text
A0...A19, B0...B19, C0...C19
```

## OOD Plan After MS2

The original plan below predates the [MS5 results](../ms5/ood_stress_results.csv).

Planned extensions include:

1. Define a meaningful OOD evaluation protocol, such as held-out operating conditions, held-out fault families, or chronological distribution shift.
2. Evaluate the existing classifier under the selected OOD protocol.
3. Add validation-based confidence calibration.
4. Compare a max-softmax baseline with a stronger OOD score such as an energy-based score.
5. Expose an explicit `UNKNOWN` or `UNCERTAIN` state to the application.

## MS2 Modeling Deliverables

The modeling-side MS2 deliverables are:

```text
ml/modeling/
├── README.md
├── train_baselines.py
├── train_final_cnn.py
├── inference.py
├── baseline_results.json
└── experiment_results.json
```

Model artifacts used for inference:

```text
ml/data/processed/
├── channel_scale.npy
└── final_cnn_k5_alpha040.keras
```

Large train/validation/test arrays are intentionally excluded from Git and managed as generated data artifacts.
