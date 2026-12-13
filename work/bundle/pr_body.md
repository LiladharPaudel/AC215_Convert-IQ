Automated model promotion from the `ml-retrain` workflow.

**Candidate** `cnn-k5-a040-T1.01-40ba3cb5` **Dry run**: the candidate *is the current live model* (`models/cnn/`), re-exported, re-calibrated and re-gated to exercise the promotion path end to end. Close this PR without merging.

**Quality gate: pass** (`ml/ms5/model_quality_gate/quality_gate.py`, policy `357725064c6b`)

| metric | candidate | live | threshold |
|---|---|---|---|
| macro-F1 (48 classes) | 0.6567 | 0.6567 | >= 0.6567 |
| ECE-15 | 0.0522 | 0.0522 | <= 0.0522 |
| per-class recall | all 48 above floor | | floor = max(r-0.03, 0.9r) |

**What this PR changes**
- `models/cnn/`: model, channel scale, temperature, refitted OOD threshold (`model_md5` matches)
- `models/cnn/metadata.json`: checksums, version `cnn-k5-a040-T1.01-40ba3cb5`, DVC pointer `ml/artifacts/vertex-20261213-40ba3cb5.dvc`
- `docker-compose.yml`: `MODEL_VERSION=cnn-k5-a040-T1.01-40ba3cb5`
- `ml/results/ms5/vertex-20261213-40ba3cb5/`: gate report, temperature, test metrics, promotion record

**Before merging**: CI must be green (the artifact-integrity tests check every file above). Merging into the integration branch, then into `main`, is what deploys it through deploy-on-merge. Reject by closing this PR; the live model is untouched until merge.
