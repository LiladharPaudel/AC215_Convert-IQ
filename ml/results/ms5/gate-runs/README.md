# Quality-gate runs (MS5 Section B evidence)

Two end-to-end runs of `.github/workflows/ml-retrain.yml` (image build → Vertex pipeline → logits export for candidate and live → temperature fit on validation → `ml/ms5/model_quality_gate/quality_gate.py`). Each folder holds the gate report (both metric sets, effective thresholds, violations, input digests) and the candidate's fitted temperature.

| Run | GitHub run | Vertex pipeline | Candidate (macro-F1 / ECE-15 / T) | Live (macro-F1 / ECE-15 / T) | Decision |
|---|---|---|---|---|---|
| plumbing, 3 epochs | 48942082454 | convert-iq-training-20261212063422 | 0.4214 / 0.0308 / 0.552 | 0.6567 / 0.0522 / 1.012 | **reject** — macro_f1 + 36 recall floors |
| full, 70 epochs | 48943793914 | convert-iq-training-20261212065346 | 0.6591 / 0.0550 / 1.047 | 0.6567 / 0.0522 / 1.012 | **reject** — ece15 + recall[8,17,19,32,33,34,35,36] |
| dry run, live model as candidate | 49054744418 | none (candidate = models/cnn/) | 0.6567 / 0.0522 / 1.012 | 0.6567 / 0.0522 / 1.012 | **pass** — no violations; OOD threshold refitted (−10.154); promotion PR #55 generated, CI green, closed unmerged |

Thresholds in force: macro-F1 ≥ 0.6567 (max of frozen baseline and live), ECE-15 ≤ 0.0522 (min of the two), per-class recall ≥ max(r − 0.03, 0.9·r) with r the better of frozen and live.

What the two runs show:
- The negative control behaves: an under-trained model is rejected on macro-F1 and most recall floors even though its ECE happens to be lower — one metric alone would not have caught it.
- The full retrain is a statistical tie on the headline metric (macro-F1 +0.0024) but regresses calibration slightly and loses recall on the rare, low-recall fault codes (largest drop: class 19, −0.070). The gate keeps the live model. A headline-only check would have promoted it.
- The live model's numbers computed by `ml/ms5/export_logits.py` on the DVC-pinned split equal the policy baseline in `policy.json` to every printed digit, so candidate and live are compared like for like.

Promotion was then exercised with the live model as its own candidate (`candidate=live`): the gate passed, the OOD threshold was refitted, a DVC pointer was pushed, and the workflow opened PR #55 containing exactly the nine promotion files; after a close/reopen to start CI, the artifact-integrity and live API tests were green. The PR was closed unmerged, so the live model remains `cnn-k5-a040-T1.01-40ba3cb5`.

Three defects the dry runs caught before any real promotion: (1) the gate's 1e-12 epsilon failed the live model against itself by 4e-9 (float32 on a different CPU/TF build) — tolerance now 1e-6 on macro-F1/ECE, recall floors unchanged (PR #49, agreed with the policy owner); (2) the promote job staged the runner's scratch folder and the auth action's `gha-creds-*.json` — now stages only the promotion paths and ignores both (PR #52); (3) `test_vertex_artifacts` hard-coded the MS4 package folder, so any promoted model failed three build-validation cases — now derived from the pointer (PR #54).
