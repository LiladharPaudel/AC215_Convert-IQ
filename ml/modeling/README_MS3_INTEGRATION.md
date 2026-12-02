# ConverterIQ MS3: calibrated CNN inference + 48-to-8 product categories

## Scope

- Replaces `ml/modeling/inference.py` while retaining its existing input JSON formats and original output keys.
- Applies the **validation-fitted original-logits temperature** (from `ml/results/ms3/calibration_logits/temperature.json`) before softmax.
- Aggregates all **48 calibrated class probabilities** into **8 product-category probabilities**, not just the top-1 fault code.
- No model retraining. The final Dense(48, softmax) layer is reconstructed as an equivalent linear Dense(48) head with copied weights to recover original logits.
- `low_confidence` (0.60) and `close_top_classes` (0.10) are preserved for compatibility but **not revalidated after calibration**. Do not interpret these as validated alarm thresholds or deploy OOD alerts from them.
- Product mapping is an **application taxonomy** grounded in the supplied original fault-description table, NOT the paper's UMAP hybrid clusters. Fault ID 12 is included in the broader Grid Disturbance group by design. The `0..47` model output index to original `id_error` mapping has been checked: `ml/src/preprocess.py` trains with `y = id_error` and sparse categorical loss, so output column *i* is `id_error` *i*, and `backend/tests/test_serving.py::test_real_cnn_artifact` exercises the mapping on the committed model.

## Copy these files into `ml/modeling/`

- `inference.py` (backup the existing file before replacement)
- `fault_mapping.json`
- `fault_mapping.py`
- `test_fault_mapping.py`
- `test_inference_integration.py`

The committed `ml/results/` should generally include lightweight summary files, not large `.npy` predictions.

## Run in existing Docker image, from repository root

The existing image (`converteriq-ml:ms3`, linux/amd64) was built **before** these changes. Mount the updated modeling directory rather than rebuilding immediately.

```bash
mkdir -p ml/results/ms3/inference

docker run --rm --platform linux/amd64 \
  -v "$(pwd)/ml/modeling:/ml/modeling:ro" \
  -v "$(pwd)/ml/data:/ml/data:ro" \
  -v "$(pwd)/ml/results:/ml/results" \
  converteriq-ml:ms3 \
  python modeling/inference.py \
  --input data/sample_waveform.json \
  --output results/ms3/inference/context.json \
  --model data/processed/final_cnn_k5_alpha040.keras \
  --scale data/processed/channel_scale.npy \
  --temperature-json results/ms3/calibration_logits/temperature.json
```

Replace `data/sample_waveform.json` with the actual input JSON path. Accepted payloads:

```json
{"sample_id":"example", "waveform":[[1,2,3],[4,5,6]]}
```

Here `waveform` **must** contain 20 rows of three samples; the short example above illustrates only the structure. Alternatively, `mea_value` contains 60 elements ordered A0..A19, B0..B19, C0..C19.

## Tests in Docker

```bash
docker run --rm --platform linux/amd64 \
  -v "$(pwd)/ml/modeling:/ml/modeling:ro" \
  converteriq-ml:ms3 \
  python -m pytest modeling/test_fault_mapping.py modeling/test_inference_integration.py -q
```

Note: `pytest` may not be installed in the current ML image. In that case, run the pure-NumPy tests in your existing local pytest environment, or add `pytest` to the ML container's development dependencies in a coordinated project change. Do not change `uv.lock` implicitly.

## API interface

At backend startup, load the CNN, scale, mapping and temperature **once**, then reconstruct a logits model once:

```python
from tensorflow import keras
from inference import get_logits_model, load_temperature, predict_context
from fault_mapping import load_mapping
import numpy as np

model = keras.models.load_model(MODEL_PATH, compile=False)
logits_model = get_logits_model(model)
scale = np.load(SCALE_PATH)
temperature = load_temperature(TEMPERATURE_JSON_PATH)
mapping = load_mapping(MAPPING_PATH)

# For each request (waveform array already normalized to shape (20,3)):
context = predict_context(model, scale, waveform,
                          temperature=temperature, mapping=mapping,
                          logits_model=logits_model)
```

For backend imports, ensure `ml/modeling/` is included in Python's module search path, or package it appropriately. These files **do not modify the team's backend**.

## Output additions

Original `model_output.top_predictions`, `top1_confidence`, `top1_top2_margin`, `signal_features` and `uncertainty` are retained. Existing confidence fields are now **calibrated**.

New:

- `model_output.temperature`, `model_output.calibration_applied`
- `product_output.top_product` — most probable product category
- `product_output.product_predictions` — all 8 categories with `product_id`, `key`, `label`, `probability`, sorted by probability
- `product_output.taxonomy`
- `uncertainty.thresholds_validated_after_calibration` — always `false`

**Do not mistake a product probability for an independently calibrated 8-category probability.** Summing calibrated 48-way probabilities is mathematically coherent, but the resulting 8-way calibration has not been separately evaluated.
