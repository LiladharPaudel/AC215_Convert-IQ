# ConverterIQ model promotion gate

Use this evaluation step after training and temperature calibration and before promoting a candidate to serving. It evaluates the 48 original labels, including healthy class 0, on 58,227 validation cycles. Keep quality_gate.py and policy.json together. Runtime dependencies are NumPy, SciPy and scikit-learn, available in the MS4 calibration environment.

## Pipeline inputs

For each exact model bundle (candidate and currently serving), run its preprocessing and CNN on the pinned X_val.npy in original row order, without shuffle or augmentation. Export the pre-softmax logits with columns in original class order 0–47, and supply that bundle's serving temperature.json. Bind each export to its model, preprocessing, temperature and input digest in the pipeline's artifact lineage. The evaluator checks both split files by SHA-256. Row order and model identity for externally supplied logits must be guaranteed by the inference step. Reuse live logits only when their bundle and split match the current deployment.

## Decision

All three checks must pass. For macro-F1 use the higher of the frozen MS4 score and the current live score as the minimum. For top-label ECE use the lower as the maximum. Use 15 equal-width probability bins, left-inclusive and with 1 in the last bin. For each class use the greater of frozen and live recall as reference r. Require recall >= max(r - 0.03, 0.90 * r). The 3 percentage point and 10% relative tolerances are proposed project settings. The relative bound protects classes starting at low recall. The floor reflects acceptable regression, not an absolute claim of strong recall. Equality passes. The script uses full precision; macro-F1 and ECE comparisons carry a 1e-6 tolerance (float32 logits re-measured on a different CPU/TensorFlow build differ by ~1e-9, enough to fail the live model against itself at 1e-12), recall floors use 1e-12. The CSV shows the initial floors when the reference model is also live.

## Run in GitHub Actions or a Vertex evaluation component

Map these environment variables to downloaded pipeline artifacts. Run from the directory containing this package.

```bash
python quality_gate.py \
  --x-val "$X_VAL" --y-val "$Y_VAL" \
  --candidate-logits "$CANDIDATE_LOGITS" --candidate-temperature "$CANDIDATE_T" \
  --live-logits "$LIVE_LOGITS" --live-temperature "$LIVE_T" \
  --report gate-report.json
```

Use a fresh report path for each run. A zero exit status permits promotion of the exact evaluated candidate bundle. Any nonzero status must block promotion and retain the live bundle. Configure the deploy job to depend on successful evaluation. Archive the report when present, including on metric rejection. It lists all failed checks, both metric sets and the effective thresholds. If the live bundle changes before promotion, compare against the new live bundle first.

## Verified examples

The MS4 logits and serving temperature as both inputs passed. Changing only the candidate temperature to 10 failed ECE while preserving classification performance. Replacing candidate logits with all zeros failed macro-F1, ECE and per-class checks. These negative controls are synthetic. Use the validation split for this release check. The MS4 temperature was fitted on this same split, so its ECE is a validation reference, not an independent estimate of calibration.
