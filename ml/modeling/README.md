# ConverterIQ — MS2 Modeling Deliverables

This folder contains the EDA/modeling-side deliverables for Milestone 2.

## Scope for MS2

The current MS2 model is an **in-distribution 48-class classifier** for the `id_mea=2` three-phase instantaneous current measurement group.

Out-of-distribution (OOD) detection is **not part of the current trained CNN**. It is planned as a post-MS2 extension. The current MS2 goal is to provide a reproducible modeling workflow, classical baseline comparison, final CNN selection, and a reusable inference interface for the LLM/RAG layer.

The current uncertainty flags in `inference.py` are confidence heuristics only. They should **not** be described as a validated OOD detector.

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

The processed arrays are generated from the project data-preprocessing workflow. The repository stores the code, experiment configuration, model artifacts, and lightweight metadata needed to reproduce or run the modeling component.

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

Final held-out test results:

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

OOD handling is intentionally deferred until after MS2.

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
