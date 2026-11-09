#!/usr/bin/env bash
# Build the ml image with Cloud Build, stage the processed arrays in GCS, submit a Vertex AI Custom Job.
#   bash ml/vertex/submit_train_job.sh                 # 70 epochs
#   bash ml/vertex/submit_train_job.sh --epochs 3      # quick plumbing run
#   SKIP_BUILD=1 bash ml/vertex/submit_train_job.sh    # reuse the last image
set -euo pipefail
cd "$(dirname "$0")/../.."                           # repo root

PROJECT=omega-scope-507518-s3
REGION=us-central1
REPO=convert-iq
IMAGE="$REGION-docker.pkg.dev/$PROJECT/$REPO/ml:latest"
BUCKET=gs://omega-scope-507518-s3-convert-iq
DATA_PREFIX="$BUCKET/vertex/processed"
SA=201684242028-compute@developer.gserviceaccount.com
EPOCHS=70
while [ $# -gt 0 ]; do case "$1" in --epochs) EPOCHS="$2"; shift 2;; *) echo "unknown arg $1"; exit 1;; esac; done

say() { printf '\n\033[1;36m== %s\033[0m\n' "$*"; }

say "1/5 Artifact Registry repo"
gcloud artifacts repositories describe "$REPO" --location="$REGION" >/dev/null 2>&1 \
  || gcloud artifacts repositories create "$REPO" --repository-format=docker --location="$REGION" --description="ConverterIQ images"

say "2/5 build + push ml image with Cloud Build"
if [ "${SKIP_BUILD:-0}" = 1 ]; then echo "    skipped"; else gcloud builds submit ml --tag "$IMAGE" --quiet; fi

say "3/5 stage processed arrays in GCS (dvc pull first if missing)"
[ -f ml/data/processed/X_train.npy ] || dvc pull preprocess
gcloud storage rsync --exclude='.*\.keras$|logs/.*' ml/data/processed "$DATA_PREFIX"
gcloud storage ls "$DATA_PREFIX"

say "4/5 grant the job's service account access to the bucket"
gcloud storage buckets add-iam-policy-binding "$BUCKET" --member="serviceAccount:$SA" --role=roles/storage.objectAdmin --quiet >/dev/null
gcloud projects add-iam-policy-binding "$PROJECT" --member="serviceAccount:$SA" --role=roles/aiplatform.user --quiet >/dev/null

say "5/5 submit custom job (epochs=$EPOCHS)"
CFG=$(mktemp --suffix=.yaml)
sed "s/--epochs 70/--epochs $EPOCHS/" ml/vertex/train_job.yaml > "$CFG"
STAMP=$(date +%Y%m%d-%H%M%S)
gcloud ai custom-jobs create --region="$REGION" --display-name="convert-iq-cnn-train-$STAMP" --config="$CFG"
echo
echo "Watch:  gcloud ai custom-jobs list --region=$REGION --filter='displayName:convert-iq-cnn-train' --limit=3"
echo "Logs:   gcloud ai custom-jobs stream-logs <JOB_ID> --region=$REGION"
echo "Model will land at: $DATA_PREFIX/final_cnn_k5_alpha040.keras"
