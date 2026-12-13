# Automated ML workflow (Milestone 5, Section B)

The [retraining workflow](../../.github/workflows/ml-retrain.yml) evaluates a candidate and can propose a release for review. GitHub authenticates with Workload Identity Federation. The running service continues to use its deployed package throughout training and review.

## Trigger

- Push to `milestone5` or `main` touching a watched path. These include `ml/src/**`, `ml/pipeline/**`, the training, evaluation and inference scripts in `ml/modeling/`, `ml/Dockerfile`, `ml/pyproject.toml`, `ml/uv.lock`, `ml/data/*.dvc` and `dvc.lock`. The workflow lists the exact paths.
- For an eligible push, include `[skip retrain]` in the head commit message to suppress training. For a merge, put it in the merge title. Runs are serialized.
- Manual dispatch accepts `candidate` (`train` or `live`), `epochs` (default 70) and `promote` (default true). Choose `live` to skip training and evaluate the checked-out serving package against itself. Disable `promote` for evaluation without a PR. A dry run with promotion enabled writes artifacts and can create a PR.

The separate [authentication check](../../.github/workflows/gcp-auth-check.yml) verifies GitHub access to Google Cloud. See the [successful run](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/runs/48930764743).

## Jobs

```
train ──► gate ──► promote (only if the gate passed)
```

### Train

For a push or a manual run with `candidate=train`, the workflow builds the ML image and runs preprocessing, training and evaluation on Vertex AI. It snapshots the outputs under a unique run ID before another execution can overwrite the shared output folder. For `candidate=live`, the workflow stages the serving bundle directly and skips Vertex training.

### Gate

The workflow uses [one exporter](../../ml/ms5/export_logits.py) for the candidate and the reference bundle at `models/cnn/` in the checked-out commit. The reference comes from Git. Confirm its version against `/api/health` before a real promotion, particularly if `milestone5` is ahead of `main`.

The [gate](../../ml/ms5/model_quality_gate/quality_gate.py) verifies the pinned validation inputs by SHA-256. It evaluates 58,227 cycles across the 48 original classes after fitting the candidate temperature on validation logits. The held-out test set is reserved for reporting.

| Validation metric | Passing condition | Absolute tolerance |
| --- | --- | --- |
| Macro-F1 | At least the higher of frozen and reference macro-F1 | `1e-6` |
| Top-label expected calibration error (15 bins) | At most the lower of the two errors | `1e-6` |
| Recall for each class | At least `max(r - 0.03, 0.90 * r)`, where `r` is the higher recall for that class | `1e-12` |

All checks must pass. The [policy](../../ml/ms5/model_quality_gate/README.md) explains why small numerical differences between builds need a tolerance. The workflow saves available evidence in the `candidate-<run id>` artifact. On rejection the gate job fails, promotion is skipped and the deployed model stays in place. A pass triggers a fresh energy threshold fit tied to the candidate model and temperature.

### Promotion and deployment

A passing push run proceeds to promotion. A manual run also requires `promote=true`. The [promotion script](../../ml/ms5/promote_candidate.py) packages the model, scale and temperature in DVC. It updates `models/cnn/` including the OOD threshold and metadata, the Compose version, the DVC pointer and the results. The workflow opens a PR into `milestone5`.

Check for CI on the promotion PR. In the dry run a reviewer closed and reopened the generated PR to start the checks. Verify the artifact checks and live API tests before deciding. Close any dry-run PR without merging. For an approved release, merge the promotion into `milestone5` and coordinate the separate merge into `main`. The [deployment workflow](../../.github/workflows/cd-gke.yml) reads the DVC pointer and model version from `models/cnn/metadata.json`.

The promotion script records the run ID and source commit. It sets `wandb_run` to `null`. Use the [gate evidence](../../ml/results/ms5/gate-runs/README.md) to trace MS5 runs and the [modeling guide](../../ml/modeling/README.md#experiment-tracking) for optional W&B logging.

## Local dry run of the gate (no Vertex)

```bash
dvc pull preprocess
python ml/ms5/export_logits.py --model models/cnn/final_cnn_k5_alpha040.keras --scale models/cnn/channel_scale.npy --data-dir ml/data/processed --out /tmp/live
cd ml/ms5/model_quality_gate && python quality_gate.py --x-val ../../data/processed/X_val.npy --y-val ../../data/processed/y_val.npy \
  --candidate-logits /tmp/live/val_logits.npy --candidate-temperature ../../../models/cnn/temperature.json \
  --live-logits /tmp/live/val_logits.npy --live-temperature ../../../models/cnn/temperature.json --report /tmp/gate.json
```
Live against itself must print `pass`.

## GCP setup (done once by the project owner)

Service account `github-actions@omega-scope-507518-s3.iam.gserviceaccount.com` with `aiplatform.user`, `artifactregistry.writer`, `container.developer`, `storage.objectAdmin`, `logging.viewer`, and `serviceAccountUser` on the compute service account the pipeline runs as. Workload Identity pool `github`, provider `github-oidc`, attribute condition `assertion.repository == 'LiladharPaudel/AC215_Convert-IQ'`. Repository variables `GCP_WIF_PROVIDER` and `GCP_SA_EMAIL` (resource names, not secrets). `gcp-auth-check.yml` proves the login.

## Dry run and operational notes

Both training runs completed on Vertex AI. The three-epoch candidate failed macro-F1 and 36 recall checks. The 70-epoch candidate improved macro-F1 from 0.6567 to 0.6591, but ECE rose from 0.0522 to 0.0550 and eight classes missed their recall floors. The gate rejected both.

On December 13, [run 49054744418](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/runs/49054744418) used `candidate=live`. It passed the gate, refitted the OOD threshold and generated [PR #55](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/55). CI passed after reopening. The team closed the PR unmerged. The dry run verified the path through PR creation and testing. It did not deploy a new candidate.
