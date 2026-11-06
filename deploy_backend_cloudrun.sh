#!/bin/bash

cd "$(dirname "$0")" || exit 1

#==================================================================
# Example usage:
# Run from a Bash shell (WSL, Git Bash, or Linux/macOS terminal):
#   chmod +x deploy_backend_cloudrun.sh
#   export PROJECT_ID="my-gcp-project"
#   export REGION="northamerica-northeast2"
#   export REPOSITORY="cloud-run-source-deploy"
#   export IMAGE="convert-iq-api"
#   export SERVICE="convert-iq-api"
#   export PUBLIC_ACCESS="true"
#   export MODEL_GCS_URI="gs://your-bucket/path/final_cnn.keras"
#   export MODEL_SCALE_GCS_URI="gs://your-bucket/path/channel_scale.npy"
#   ./deploy_backend_cloudrun.sh
#
# If you want a private service, set:
#   export PUBLIC_ACCESS="false"
#==================================================================

set -eu

PROJECT_ID="${PROJECT_ID:-your-project-id}"
REGION="${REGION:-us-central1}"
REPOSITORY="${REPOSITORY:-cloud-run-source-deploy}"
IMAGE="${IMAGE:-convert-iq-api}"
SERVICE="${SERVICE:-convert-iq-api}"
PUBLIC_ACCESS="${PUBLIC_ACCESS:-true}"
MODEL_GCS_URI="${MODEL_GCS_URI:-}"
MODEL_SCALE_GCS_URI="${MODEL_SCALE_GCS_URI:-}"

gcloud services enable cloudbuild.googleapis.com run.googleapis.com artifactregistry.googleapis.com

gcloud config set project "$PROJECT_ID"

gcloud artifacts repositories create "$REPOSITORY" \
  --location="$REGION" \
  --repository-format=docker \
  --description="ConverterIQ backend images" 2>/dev/null || true

gcloud builds submit \
  --tag "$REGION-docker.pkg.dev/$PROJECT_ID/$REPOSITORY/$IMAGE" \
  ./backend

if [ "$PUBLIC_ACCESS" = "true" ]; then
  gcloud run deploy "$SERVICE" \
    --image "$REGION-docker.pkg.dev/$PROJECT_ID/$REPOSITORY/$IMAGE" \
    --platform managed \
    --region "$REGION" \
    --set-env-vars "MODEL_GCS_URI=$MODEL_GCS_URI,MODEL_SCALE_GCS_URI=$MODEL_SCALE_GCS_URI" \
    --allow-unauthenticated
else
  gcloud run deploy "$SERVICE" \
    --image "$REGION-docker.pkg.dev/$PROJECT_ID/$REPOSITORY/$IMAGE" \
    --platform managed \
    --region "$REGION" \
    --set-env-vars "MODEL_GCS_URI=$MODEL_GCS_URI,MODEL_SCALE_GCS_URI=$MODEL_SCALE_GCS_URI"
fi

echo "Cloud Run URL:"
gcloud run services describe "$SERVICE" --region "$REGION" --format='value(status.url)'