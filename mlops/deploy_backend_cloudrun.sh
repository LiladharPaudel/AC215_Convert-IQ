#!/usr/bin/env bash
# Build the ConverterIQ backend image, push it to Artifact Registry, deploy it to Cloud Run.
# Same command for the first deploy and every redeploy. Run from anywhere (Git Bash, macOS, Linux).
#
#   bash mlops/deploy_backend_cloudrun.sh                    # CNN-backed image (model from DVC), Cloud Build
#   bash mlops/deploy_backend_cloudrun.sh --backend rules    # rules-only image, no model, no TensorFlow (fast)
#   bash mlops/deploy_backend_cloudrun.sh --local            # build + push with local Docker instead of Cloud Build
#   bash mlops/deploy_backend_cloudrun.sh --skip-build --tag <tag>   # redeploy an existing image (env change only)
#
# Prerequisites (once): gcloud auth login; gcloud auth application-default login (for dvc pull);
# dvc[gs] installed (uv tool install "dvc[gs]" --python 3.11). Without dvc the script falls back to
# copying the same content-addressed objects straight from the DVC remote with gcloud storage.
set -euo pipefail
cd "$(dirname "$0")/.."                                  # repo root

PROJECT=${PROJECT:-omega-scope-507518-s3}
REGION=${REGION:-us-central1}
REPO=convert-iq
IMAGE="$REGION-docker.pkg.dev/$PROJECT/$REPO/backend"
SERVICE=${SERVICE:-converter-iq-api}
DVC_REMOTE=gs://omega-scope-507518-s3-convert-iq/dvc

MODEL_REL=ml/data/processed/final_cnn_k5_alpha040.keras
SCALE_REL=ml/data/processed/channel_scale.npy
TEMP_REL=ml/results/ms3/calibration_logits/temperature.json
EMBEDDINGS_REL=backend/rag_data/outputs/embeddings-recursive-split.jsonl   # git-ignored, baked into the image

BACKEND=""
BUILDER=cloud
SKIP_BUILD=0
TAG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --backend)    BACKEND="$2"; shift 2;;
    --local)      BUILDER=local; shift;;
    --skip-build) SKIP_BUILD=1; shift;;
    --tag)        TAG="$2"; shift 2;;
    -h|--help)    sed -n '2,12p' "$0"; exit 0;;
    *) echo "unknown arg: $1" >&2; exit 1;;
  esac
done
# An existing image already has a backend: its tag (<backend>-<sha>) decides, unless --backend agrees.
TAG_BACKEND=""
if [ "$SKIP_BUILD" = 1 ]; then
  case "$TAG" in rules-*) TAG_BACKEND=rules;; cnn-*) TAG_BACKEND=cnn;; esac
fi
if [ -n "$BACKEND" ] && [ -n "$TAG_BACKEND" ] && [ "$BACKEND" != "$TAG_BACKEND" ]; then
  echo "--backend $BACKEND does not match image tag $TAG" >&2; exit 1
fi
BACKEND=${BACKEND:-${TAG_BACKEND:-cnn}}
case "$BACKEND" in cnn|rules) ;; *) echo "--backend must be cnn or rules" >&2; exit 1;; esac

say()  { printf '\n\033[1;36m== %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m!! %s\033[0m\n' "$*"; }
die()  { printf '\033[1;31mxx %s\033[0m\n' "$*" >&2; exit 1; }

md5_of()  { if command -v md5sum >/dev/null; then md5sum "$1" | cut -d' ' -f1; else md5 -q "$1"; fi; }
# md5 that dvc.lock records for a path (first occurrence; all stages agree)
lock_md5() { awk -v p="path: $1" 'index($0,p){f=1;next} f&&/md5:/{print $2; exit}' dvc.lock; }

command -v gcloud >/dev/null || die "gcloud not found"
GIT_SHA=$(git rev-parse --short HEAD 2>/dev/null || echo nogit)
[ -n "$(git status --porcelain 2>/dev/null)" ] && GIT_SHA="${GIT_SHA}-dirty"

MODEL_MD5=""
MODEL_VERSION="rules-v0"
if [ "$BACKEND" = cnn ]; then
  MODEL_MD5=$(lock_md5 "$MODEL_REL"); SCALE_MD5=$(lock_md5 "$SCALE_REL")
  [ -n "$MODEL_MD5" ] && [ -n "$SCALE_MD5" ] || die "could not read model md5s from dvc.lock"
  [ -f "$TEMP_REL" ] || die "$TEMP_REL missing"
  TEMPERATURE=$(sed -n 's/^ *"temperature": *\([0-9.]*\).*/\1/p' "$TEMP_REL" | head -n 1)
  [ -n "$TEMPERATURE" ] || die "could not read the temperature from $TEMP_REL"
  MODEL_VERSION="cnn-k5-a040-T$(printf '%.2f' "$TEMPERATURE")-${MODEL_MD5:0:8}"
fi
[ -z "$TAG" ] && TAG="${BACKEND}-${GIT_SHA}"

say "0/5 project $PROJECT, region $REGION, service $SERVICE, backend=$BACKEND, tag=$TAG"

if [ "$SKIP_BUILD" = 0 ]; then
  # Checked before anything changes in GCP. The file is git-ignored, so a fresh clone does not have it,
  # and without it the image would build fine with the assistant silently disabled.
  [ -s "$EMBEDDINGS_REL" ] || die "$EMBEDDINGS_REL missing: run 'docker compose run --rm rag-index' first"
  EMBEDDINGS_MD5=$(md5_of "$EMBEDDINGS_REL")

  say "1/5 enable APIs + Artifact Registry repo"
  gcloud services enable run.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com \
    --project "$PROJECT" --quiet
  gcloud artifacts repositories describe "$REPO" --location="$REGION" --project "$PROJECT" >/dev/null 2>&1 \
    || gcloud artifacts repositories create "$REPO" --repository-format=docker --location="$REGION" \
         --project "$PROJECT" --description="ConverterIQ images"
  # The RAG assistant calls Gemini/embeddings on Vertex AI as the service's runtime account.
  PNUM=$(gcloud projects describe "$PROJECT" --format='value(projectNumber)')
  gcloud projects add-iam-policy-binding "$PROJECT" \
    --member="serviceAccount:${PNUM}-compute@developer.gserviceaccount.com" \
    --role=roles/aiplatform.user --condition=None --quiet >/dev/null \
    || warn "could not grant roles/aiplatform.user to the runtime account; the assistant may return 502"

  say "2/5 model artifacts from DVC (one source of truth: dvc.lock)"
  if [ "$BACKEND" = cnn ]; then
    need_pull=0
    for f in "$MODEL_REL" "$SCALE_REL"; do
      want=$(lock_md5 "$f")
      if [ ! -f "$f" ] || [ "$(md5_of "$f")" != "$want" ]; then need_pull=1; fi
    done
    if [ "$need_pull" = 1 ]; then
      if command -v dvc >/dev/null; then
        dvc pull "$MODEL_REL" "$SCALE_REL"
      else
        warn "dvc not installed: copying the same objects from $DVC_REMOTE by md5"
        mkdir -p ml/data/processed
        for f in "$MODEL_REL" "$SCALE_REL"; do
          h=$(lock_md5 "$f")
          gcloud storage cp "$DVC_REMOTE/files/md5/${h:0:2}/${h:2}" "$f"
        done
      fi
    else
      echo "    already present and matching dvc.lock"
    fi
    for f in "$MODEL_REL" "$SCALE_REL"; do
      [ "$(md5_of "$f")" = "$(lock_md5 "$f")" ] || die "$f does not match dvc.lock"
      echo "    ok  $f  md5 $(lock_md5 "$f")"
    done
  else
    echo "    skipped (rules backend)"
  fi

  say "3/5 stage build context in mlops/.build"
  CTX=mlops/.build
  rm -rf "$CTX"; mkdir -p "$CTX/backend" "$CTX/ml_modeling" "$CTX/model"
  cp backend/pyproject.toml backend/uv.lock "$CTX/backend/"
  cp -r backend/app backend/rag_data backend/sample_data "$CTX/backend/"
  find "$CTX" -name '__pycache__' -type d -prune -exec rm -rf {} +
  cp ml/modeling/inference.py ml/modeling/fault_mapping.py ml/modeling/fault_mapping.json "$CTX/ml_modeling/"
  if [ "$BACKEND" = cnn ]; then
    cp "$MODEL_REL" "$SCALE_REL" "$TEMP_REL" "$CTX/model/"
  else
    touch "$CTX/model/.rules-only"
  fi
  cp mlops/Dockerfile.cloudrun "$CTX/Dockerfile"
  : > "$CTX/.gcloudignore"                                # upload the staged context as is
  cat > "$CTX/BUILD_INFO.json" <<EOF
{"git_commit": "$GIT_SHA", "image_tag": "$TAG", "backend": "$BACKEND", "model_version": "$MODEL_VERSION",
 "model_md5": "${MODEL_MD5}", "rag_embeddings_md5": "${EMBEDDINGS_MD5}", "built_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"}
EOF
  du -sh "$CTX" | sed 's/^/    /'

  WITH_CNN=$([ "$BACKEND" = cnn ] && echo 1 || echo 0)
  say "4/5 build + push $IMAGE:$TAG ($BUILDER)"
  if [ "$BUILDER" = cloud ]; then
    gcloud builds submit "$CTX" --project "$PROJECT" --config mlops/cloudbuild.yaml \
      --substitutions="_IMAGE=$IMAGE,_TAG=$TAG,_WITH_CNN=$WITH_CNN" --quiet
  else
    command -v docker >/dev/null || die "docker not found (drop --local to use Cloud Build)"
    gcloud auth configure-docker "$REGION-docker.pkg.dev" --quiet
    docker build --platform linux/amd64 --build-arg WITH_CNN="$WITH_CNN" \
      -t "$IMAGE:$TAG" -t "$IMAGE:latest" "$CTX"
    docker push "$IMAGE:$TAG"; docker push "$IMAGE:latest"
  fi
else
  say "1-4/5 skipped (--skip-build): redeploying $IMAGE:$TAG"
fi

say "5/5 deploy $SERVICE to Cloud Run"
gcloud run deploy "$SERVICE" \
  --project "$PROJECT" --region "$REGION" --platform managed \
  --image "$IMAGE:$TAG" \
  --allow-unauthenticated \
  --port 8080 --cpu 1 --memory 2Gi --cpu-boost \
  --concurrency 20 --timeout 300 --min-instances 0 --max-instances 3 \
  --set-env-vars "MODEL_BACKEND=$BACKEND,MODEL_VERSION=$MODEL_VERSION,GCP_PROJECT=$PROJECT,GCP_LOCATION=$REGION" \
  --labels "app=converter-iq,backend=$BACKEND" \
  --quiet

URL=$(gcloud run services describe "$SERVICE" --project "$PROJECT" --region "$REGION" --format='value(status.url)')
echo
echo "Live URL:  $URL"
echo "Docs:      $URL/docs"
echo "Smoke:     bash mlops/smoke_test.sh $URL --backend $BACKEND"
echo "Logs:      gcloud logging read 'resource.type=\"cloud_run_revision\" AND resource.labels.service_name=\"$SERVICE\" AND jsonPayload.event=\"predict\"' --project $PROJECT --limit 5"
