# Experiment record — notebook `02_split_and_baseline_WY.ipynb`

Historical record: the original exploratory notebook was removed from the MS4 branch after conversion to Python scripts. Its recorded results are retained here unchanged; use `ml/src/` and `ml/modeling/` for executable workflows.

All numbers below are copied from the notebook outputs (validation set unless stated).
Selection metric: macro-F1. Seed 42 throughout.

## Classical baselines (validation)

| Model | Accuracy | Balanced acc. | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|
| Dummy, most frequent | 0.715 | 0.021 | 0.017 | 0.596 |
| Decision tree (balanced) | 0.856 | 0.635 | 0.638 | 0.854 |
| Random forest (200, balanced_subsample) | 0.879 | 0.621 | 0.632 | 0.862 |

## CNN stage 1 — architecture choices (exploratory)

| Configuration | Accuracy | Balanced acc. | Macro-F1 | Finding |
|---|---:|---:|---:|---|
| No BN, no class weight, global avg pooling | 0.844 | 0.464 | 0.454 | Stable but favours healthy / easy classes |
| Global avg pooling, α=0.50 | – | – | – | Class weighting helps minority recall; pooling loses temporal detail |
| No BN, no pooling, Flatten | – | – | – | Kept for stage 2 |

## CNN stage 2 — kernel × α sweep, fixed 35 epochs

| Name | kernel | α | Accuracy | Balanced acc. | Macro-F1 | Weighted-F1 | pred. healthy | best epoch | params |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| k7_a0.45 | 7 | 0.45 | 0.775 | 0.728 | 0.6407 | 0.810 | 0.577 | 35 | 239,600 |
| k5_a0.45 | 5 | 0.45 | 0.778 | 0.718 | 0.6384 | 0.811 | 0.585 | 35 | 218,928 |
| k5_a0.40 | 5 | 0.40 | 0.796 | 0.702 | 0.6369 | 0.822 | 0.612 | 35 | 218,928 |
| k7_a0.40 | 7 | 0.40 | 0.800 | 0.693 | 0.6342 | 0.824 | 0.622 | 35 | 239,600 |
| k5_a0.35 | 5 | 0.35 | 0.817 | 0.672 | 0.6337 | – | – | 35 | 218,928 |
| k7_a0.35 | 7 | 0.35 | 0.830 | 0.660 | 0.6291 | – | – | 35 | 239,600 |

Every candidate peaked at the 35-epoch boundary → search had not converged.

## CNN stage 3 — four finalists, ≤70 epochs, early stopping on val macro-F1

| Name | kernel | α | Accuracy | Balanced acc. | Macro-F1 | Weighted-F1 | Healthy recall | False alarm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **k5_a040** | 5 | 0.40 | 0.790 | 0.741 | **0.6589** | 0.822 | 0.808 | 0.192 |
| k5_a045 | 5 | 0.45 | 0.778 | 0.745 | 0.6558 | 0.814 | 0.790 | 0.210 |
| k7_a045 | 7 | 0.45 | 0.778 | 0.743 | 0.6551 | 0.813 | 0.790 | 0.210 |
| k7_a040 | 7 | 0.40 | 0.794 | 0.726 | 0.6540 | 0.824 | 0.820 | 0.180 |

Selected `k5_a040`: highest macro-F1 with a lower false-alarm rate than the α=0.45 options.

## Final held-out test (opened once, after selection)

| Model | Accuracy | Balanced acc. | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|---:|
| Decision tree | 0.861 | 0.640 | 0.641 | 0.860 |
| Random forest | 0.884 | 0.623 | 0.634 | 0.869 |
| **1D CNN k5 α0.40** | 0.794 | 0.740 | 0.657 | 0.826 |

CNN healthy recall 0.815 (false-alarm 0.185). Per-class report saved by the notebook as
`data/processed/final_cnn_test_classification_report.csv`.

## Observed failure modes

- Classes 17 → 18 (71%), 19 → 18 (61%), 16 → 18 (48%): one fault family is nearly indistinguishable.
- Classes 32–37 → 38 (20–23%): a second family collapses onto label 38.
- Classes 46, 22, 2, 43 → 0 (18–29%): some faults look healthy in a 20-sample window.
- Classes 1, 2, 5 have high recall (0.77–0.89) but precision ≈0.23: healthy rows get pulled into them under class weighting.

## Planned next iteration

See `ml/README.md` → "Next iteration": merge or re-examine confused families, calibrate
confidences, add a chronological split, export to ONNX for the backend.
