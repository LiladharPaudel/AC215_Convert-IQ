# models/cnn: the CNN the app serves

A serving copy of the trained 1-D CNN, so `docker compose up`, CI and anyone who clones
the repo can run the same model as Cloud Run without Google Cloud credentials.

| File | What it is | Copied from | md5 |
|---|---|---|---|
| `final_cnn_k5_alpha040.keras` | Trained CNN (Keras) | `ml/data/processed/` (DVC) | `582389c07f2c9cb0d450f0ff12f00b9e` |
| `channel_scale.npy` | Per-channel input scaling | `ml/data/processed/` (DVC) | `37d72b55f1a87d684be259b2df8486de` |
| `temperature.json` | Calibration temperature (T = 1.1395) | `ml/results/ms3/calibration_logits/` | `6a38858c06899874b0afab7b4affbddc` |

**Source of truth:** DVC. The originals live in the DVC bucket, and their fingerprints are
recorded in `dvc.lock`. These files are copies; don't edit them here.

**Used by:** the local backend image (`backend/Dockerfile`, via `docker compose`) and the CI
live-API job. **Not used by Cloud Run:** `mlops/deploy_backend_cloudrun.sh` takes the model
from DVC directly.

**After retraining and promoting a new model** (new `dvc.lock`), refresh this copy:

1. `dvc pull` the new model and scale (needs Google Cloud access).
2. Copy the three files here again (same commands as above, from the paths in the table).
3. Check `md5sum models/cnn/*` against `dvc.lock` and update the md5 column above.
4. Commit with a message like "Refresh CNN copy to model <first 8 characters of md5>".