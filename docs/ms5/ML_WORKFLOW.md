# Automated ML workflow (Milestone 5, Section B)

One GitHub Actions workflow, `.github/workflows/ml-retrain.yml`, turns a training-code or data change into a gated model promotion. Nothing in it uses a key file: GitHub logs in to GCP through Workload Identity Federation.

## Trigger

- Push to `milestone5` or `main` that changes training code or data pointers: `ml/src/**`, `ml/modeling/train_final_cnn.py`, `evaluate.py`, `inference.py`, `ml/pipeline/**`, `ml/Dockerfile`, `ml/pyproject.toml`, `ml/data/*.dvc`, `dvc.lock`.
- Or the **Run workflow** button with `epochs` (3 for a plumbing run, 70 for a full one) and `promote` (open a PR if the gate passes).
- `[skip retrain]` in the commit message skips it. Runs are serialised (one at a time).

## Jobs

```
train ──► gate ──► promote (only if the gate passed)
```

**train** (up to 5.5 h): builds the `ml` image for this commit and pushes it to Artifact Registry (`:<sha>` and `:latest`), stages the raw JSON in the bucket if missing, submits the Vertex AI pipeline (`ml/pipeline/pipeline.py --submit --wait --image …`) and blocks until it finishes, then snapshots the outputs to `gs://<bucket>/candidates/<run id>/` because the next run overwrites `vertex/processed/`.

**gate** (~10 min): pulls the DVC-pinned validation and test split, downloads the candidate, exports pre-softmax logits for the candidate **and** for the live model with the same script (`ml/ms5/export_logits.py`), fits the candidate temperature on validation only (`ml/ms3/temperature_scaling_logits.py`), and runs `ml/ms5/model_quality_gate/quality_gate.py`: macro-F1 must be at least the higher of the frozen MS4 baseline and the live model; top-label ECE at most the lower; each of the 48 classes keeps recall within 3 points or 10% of the better reference. If it passes, the OOD energy threshold is refitted for the candidate (`ml/ms4/fit_ood_threshold.py`). The gate report, temperature and bundle are uploaded as the `candidate-<run id>` artifact and summarised on the run page. A rejection fails the job and the live model is kept.

**promote**: `ml/ms5/promote_candidate.py` writes everything the serving side and the artifact tests expect: `models/cnn/` files, `metadata.json` (checksums, version `cnn-k5-a040-T<t>-<md5[:8]>`, DVC pointer), `MODEL_VERSION` in `docker-compose.yml`, a new DVC pointer pushed to the remote, and `ml/results/ms5/<name>/` with the evidence. It opens a pull request into the integration branch. **Merging that PR, then `main`, is the deployment** (Section A's deploy-on-merge). Closing it rejects the candidate with no effect on the live app.

## Why this shape

- The gate compares against the model that is actually live (`models/cnn/`), not a stored number, so it still works after several promotions.
- Candidate and live logits come from one script on one pinned split; the policy checks the split's SHA-256.
- Promotion is a reviewable PR, not a direct deploy. CI on the PR re-runs the artifact-integrity tests (checksums, version string, compose pin, OOD `model_md5`), so an inconsistent promotion cannot merge.
- The OOD threshold is model-specific; the API disables the check if the md5 does not match, so it is refitted in the same run.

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

## Dry run and operational notes (added Dec 13)

- `candidate = live` (manual input) skips training and sends `models/cnn/` through gate and promote; it is how the promotion path was proven without changing the live app (run 49054744418, PR #55 closed unmerged).
- A promotion PR is opened with the workflow's own token, and GitHub does not start workflows for such PRs. A reviewer closes and reopens it (or pushes an empty commit) to run CI before deciding. This is deliberate: no long-lived token is stored in the repo.
- Rejections are the normal outcome for a retrain on unchanged data and settings: the 70-epoch run tied the live model on macro-F1 but regressed ECE and eight rare-class recalls and was held back (run 48943793914).
- `[skip retrain]` in a merge title prevents a Vertex run when the change to training code is not meant to retrain.
