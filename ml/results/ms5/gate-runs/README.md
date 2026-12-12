# Quality-gate runs (MS5 Section B evidence)

Two end-to-end runs of `.github/workflows/ml-retrain.yml` (image build → Vertex pipeline → logits export for candidate and live → temperature fit on validation → `ml/ms5/model_quality_gate/quality_gate.py`). Each folder holds the gate report (both metric sets, effective thresholds, violations, input digests) and the candidate's fitted temperature.

| Run | GitHub run | Vertex pipeline | Candidate (macro-F1 / ECE-15 / T) | Live (macro-F1 / ECE-15 / T) | Decision |
|---|---|---|---|---|---|
| plumbing, 3 epochs | 48942082454 | convert-iq-training-20261212063422 | 0.4214 / 0.0308 / 0.552 | 0.6567 / 0.0522 / 1.012 | **reject** — macro_f1 + 36 recall floors |
| full, 70 epochs | 48943793914 | convert-iq-training-20261212065346 | 0.6591 / 0.0550 / 1.047 | 0.6567 / 0.0522 / 1.012 | **reject** — ece15 + recall[8,17,19,32,33,34,35,36] |

Thresholds in force: macro-F1 ≥ 0.6567 (max of frozen baseline and live), ECE-15 ≤ 0.0522 (min of the two), per-class recall ≥ max(r − 0.03, 0.9·r) with r the better of frozen and live.

What the two runs show:
- The negative control behaves: an under-trained model is rejected on macro-F1 and most recall floors even though its ECE happens to be lower — one metric alone would not have caught it.
- The full retrain is a statistical tie on the headline metric (macro-F1 +0.0024) but regresses calibration slightly and loses recall on the rare, low-recall fault codes (largest drop: class 19, −0.070). The gate keeps the live model. A headline-only check would have promoted it.
- The live model's numbers computed by `ml/ms5/export_logits.py` on the DVC-pinned split equal the policy baseline in `policy.json` to every printed digit, so candidate and live are compared like for like.

Promotion was therefore not exercised on a real pass; `promote_candidate.py` is covered by its code path and the artifact-integrity tests that any promotion PR must satisfy. The live model remains `cnn-k5-a040-T1.01-40ba3cb5`.
