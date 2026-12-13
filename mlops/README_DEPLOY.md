# ConverterIQ deployment and Cloud Run backup

The [MS5 application](http://35.255.157.87) runs on GKE. Use the [GKE deployment guide](../docs/ms5/DEPLOYMENT.md) for releases, verification and rollback, and the [scaling demo](../docs/ms5/SCALING.md) for the replica test. Check the [GKE health endpoint](http://35.255.157.87/api/health) against the expected CNN backend and model version.

Cloud Run remains available as a **backend backup through grading**. The MS4 procedure below records the November 28 release. Its commands target Cloud Run and can change traffic. Do not use them to update GKE. The GKE deployment workflow reads the serving version and DVC pointer from [model metadata](../models/cnn/metadata.json).

## 1. MS4 Cloud Run deployment and model provenance

As verified on November 28, 2026, the existing Cloud Run service was upgraded to the Vertex-trained CNN and the new revision received 100% of production traffic.

| Setting | Verified value |
|---|---|
| GCP project / region | `omega-scope-507518-s3` / `us-central1` |
| Cloud Run service | `converter-iq-api` |
| Production URL | [API documentation](https://converter-iq-api-2ceexqz75q-uc.a.run.app/docs) |
| Production revision (Nov 28) | `converter-iq-api-00003-fah` |
| Previous revision | `converter-iq-api-00002-6bh` |
| Image tag | `cnn-ms4-40ba3cb5-e5f2014-20261128-190612` |
| Image source commit | `e5f2014` (clean working tree at build time) |
| Vertex training job / W&B run | `872159363618308096` / `fine-leaf-3` |
| Serving model version | `cnn-k5-a040-T1.01-40ba3cb5` |
| Calibration temperature | `1.0121313057324515` |
| DVC package | `ml/artifacts/vertex-fine-leaf-3.dvc` |
| DVC directory MD5 | `001589ef36c6a35e397f2be36976e6d5.dir` |
| RAG collection | `converter-faults-recursive-split` (21 chunks) |
| Embedding model / dimension | `gemini-embedding-001` / 768 |

The Git-tracked serving copy in `models/cnn/` contains the CNN, channel scale, calibration JSON and metadata. The DVC package versions the three binary/calibration artifacts together. `models/cnn/metadata.json` records their checksums and origin. The legacy MS3 training outputs and `dvc.lock` are retained as historical artifacts, not the MS4 deployment source. The validation-fitted temperature is close to 1; held-out test NLL and ECE did not improve compared with the uncalibrated Vertex model. See [calibration comparison](../ml/results/ms4/vertex-fine-leaf-3/temperature_comparison.json).

| File | Purpose |
|---|---|
| `build_vertex_cloudrun.sh` | MS4 build-only entry point: validate serving files against DVC package and metadata, verify recovered RAG embeddings, stage selected files and build an AMD64 image. Does not push or deploy. |
| `Dockerfile.cloudrun` | Cloud Run image with backend lock file, TensorFlow CPU 2.21.0, Keras 3.15.1 and embedded Chroma index. |
| `deploy_backend_cloudrun.sh`, `cloudbuild.yaml` | Historical deployment workflow; still references the earlier CNN and can modify IAM. Do not use it to redeploy the MS4 Vertex model. |
| `smoke_test.sh` | Additional API smoke check; not a replacement for automated unit and regression tests. |

## 2. Run locally (no cloud credentials required for CNN prediction)

From the repository root, with Docker running:

```bash
docker compose up -d --build
```

On Apple Silicon, use the AMD64 API override because the pinned `tensorflow-cpu` wheel was unavailable for Linux ARM64 in the tested environment:

```bash
docker compose -f docker-compose.yml -f docker-compose.amd64.yml up -d --build
```

Open <http://localhost:5173> for the frontend and <http://localhost:8000/docs> for Swagger. Check `curl -fsS http://localhost:8000/api/health`: the backend must be `cnn` and the version must match `models/cnn/metadata.json`. If CNN loading fails, the service can fall back to rules; health alone is not sufficient evidence that CNN inference is active.

Local Compose uses a separate Chroma service. A fresh clone does not include a populated RAG index; local Assistant generation requires valid Vertex credentials and configuration. After restoring the verified embeddings below, a local index can be loaded using `docker compose run --rm rag-index --load --method recursive-split` (on Apple Silicon, the `rag-index` service may also need a `platform: linux/amd64` override; the tested API override alone does not set the platform of `rag-index`). The index load does not call Vertex, but query embedding and generation do. See the main README for local RAG credentials setup; never commit credentials or mount them into the Cloud Run build context.

## 3. Prepare an authorized Cloud Run build

The remaining sections are for maintainers authorized to modify the shared GCP service. They are not prerequisites for grading the local application. Run from the repository root with Docker, Python 3, uv and the Google Cloud CLI installed. On a clean, reviewed commit containing the MS4 model and build script:

```bash
gcloud auth login
gcloud auth application-default login
gcloud config set project omega-scope-507518-s3
gcloud auth configure-docker us-central1-docker.pkg.dev --quiet
uvx --python 3.11 --from 'dvc[gs]==3.67.1' dvc pull -r gcs ml/artifacts/vertex-fine-leaf-3.dvc
git status --short
```

CLI authentication authorizes gcloud; Application Default Credentials (ADC) authorize DVC and Google SDKs. Existing authenticated sessions can be reused. The maintainer needs DVC remote read access, Artifact Registry read/write access, Cloud Run update permission and permission to act as the existing runtime service account. Preserve the existing service account, IAM and runtime settings. Vertex AI permissions are required for RAG generation at runtime, not for the image's embedded index load.

### Restore the exact verified RAG embeddings

The JSONL file is Git-ignored. The MS4 deployment reused the immutable MS3 Cloud Run image's embeddings rather than making a new embedding API call. The recovered historical logs identify `gemini-embedding-001` and 768 dimensions; the source documents matched the current repository, and the file checksum matched the original image's `BUILD_INFO.json`. See [RAG provenance](../ml/results/ms4/vertex-fine-leaf-3/rag_provenance.json).

To reproduce this exact artifact, use the following commands with access to Artifact Registry. Stop on any error or unexpected difference; do not overwrite a different existing embeddings file without investigating it.

```bash
OLD_IMAGE='us-central1-docker.pkg.dev/omega-scope-507518-s3/convert-iq/backend@sha256:e84c6f3f0c700f0fdd2597159d8302f8ec3698040b0e4dcb2165b2d5db6cd267'
RECOVERY_DIR=$(mktemp -d)
docker pull --platform linux/amd64 "$OLD_IMAGE"
CID=$(docker create --platform linux/amd64 "$OLD_IMAGE")
docker cp "$CID:/srv/rag_data/outputs/embeddings-recursive-split.jsonl" "$RECOVERY_DIR/"
docker cp "$CID:/srv/BUILD_INFO.json" "$RECOVERY_DIR/"
docker cp "$CID:/srv/rag_data/input-datasets" "$RECOVERY_DIR/"
docker rm "$CID"
diff -qr "$RECOVERY_DIR/input-datasets" backend/rag_data/input-datasets
python3 -I - "$RECOVERY_DIR" <<'PY'
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1])
content = (root / 'embeddings-recursive-split.jsonl').read_bytes()
digest = hashlib.md5(content).hexdigest()
info = json.loads((root / 'BUILD_INFO.json').read_text())
assert digest == info['rag_embeddings_md5'] == '676eb4837f9fce3a26d8366ee37f1ba2'
print('Verified embeddings MD5:', digest)
PY
```

Only after the comparison and checksum checks pass:

```bash
mkdir -p backend/rag_data/outputs
cp -n "$RECOVERY_DIR/embeddings-recursive-split.jsonl" backend/rag_data/outputs/
```

The build script verifies the destination file's MD5 and SHA-256, number of chunks and vector dimensions against provenance. If the original image is unavailable or the corpus/embedding model changes, regenerate the embeddings with authorized Vertex credentials, verify retrieval, and review/update the corresponding RAG provenance and build validation before deployment. Merely matching vector dimensions does not establish embedding model compatibility.

## 4. Build and validate the Cloud Run image locally

Use a unique image tag containing the model hash and Git revision:

```bash
IMAGE=us-central1-docker.pkg.dev/omega-scope-507518-s3/convert-iq/backend
TAG="cnn-ms4-40ba3cb5-$(git rev-parse --short HEAD)-$(date -u +%Y%m%d-%H%M%S)"
MODEL_VERSION=cnn-k5-a040-T1.01-40ba3cb5
bash mlops/build_vertex_cloudrun.sh "$TAG"
```

The script builds `linux/amd64`, verifies model and RAG checksums and writes `/srv/BUILD_INFO.json`. It stages the artifacts in `mlops/.build/`. The image does not train or download a model at startup. It builds the embedded Chroma index at `/srv/chroma` using the precomputed embeddings.

Validate the exact image before uploading (use an unused container name/port):

```bash
docker run -d --name converter-iq-ms4-check --platform linux/amd64 \
  -p 127.0.0.1:8088:8080 \
  -e MODEL_BACKEND=cnn -e MODEL_VERSION="$MODEL_VERSION" \
  -e GCP_PROJECT=omega-scope-507518-s3 -e GCP_LOCATION=us-central1 \
  "$IMAGE:$TAG"
```

After startup:

```bash
curl -fsS http://localhost:8088/api/health
curl -fsS http://localhost:8088/api/rag/status
docker exec converter-iq-ms4-check cat /srv/BUILD_INFO.json
docker exec converter-iq-ms4-check md5sum \
  /srv/model/final_cnn_k5_alpha040.keras /srv/model/channel_scale.npy \
  /srv/model/temperature.json /srv/rag_data/outputs/embeddings-recursive-split.jsonl
(cd backend && API_BASE_URL=http://localhost:8088 EXPECTED_MODEL_BACKEND=cnn \
  uv run --locked pytest tests/integration/test_live_api.py -v)
```

Expect CNN, the exact version, 21 RAG chunks, matching checksums, a clean build record and 12 passed (not skipped). This local check does not require mounting credentials and does not establish Gemini generation availability. Stop the temporary container when done: `docker stop converter-iq-ms4-check`.

## 5. Push and deploy with zero production traffic

Only after local validation and team authorization:

```bash
docker push "$IMAGE:$TAG"
DIGEST=$(gcloud artifacts docker images describe "$IMAGE:$TAG" \
  --project=omega-scope-507518-s3 --format='value(image_summary.fully_qualified_digest)')
echo "$DIGEST"
docker buildx imagetools inspect "$IMAGE:$TAG"
gcloud run services describe converter-iq-api --project=omega-scope-507518-s3 \
  --region=us-central1 --format='yaml(status.latestReadyRevisionName,status.traffic)'
```

Record the existing traffic allocation and rollback revision. Verify the registry digest and the AMD64 manifest; stop if another maintainer has deployed unexpectedly. Deploy the immutable digest and preserve existing environment settings:

```bash
CANDIDATE_TAG="ms4-$(git rev-parse --short HEAD)-$(date -u +%H%M%S)"
gcloud run services update converter-iq-api --project=omega-scope-507518-s3 \
  --region=us-central1 --image="$DIGEST" \
  --update-env-vars="MODEL_BACKEND=cnn,MODEL_VERSION=$MODEL_VERSION" \
  --no-traffic --tag="$CANDIDATE_TAG"
gcloud run services describe converter-iq-api --project=omega-scope-507518-s3 \
  --region=us-central1 --format='yaml(status.latestReadyRevisionName,status.traffic)'
```

Use the exact tagged URL and revision returned in the output. The tag permits direct testing despite zero production traffic; it is not a private access-control mechanism. Do not change IAM or switch traffic yet.

## 6. Verify the candidate and promote it

Set `CANDIDATE_URL` to the exact tagged URL from the deployment output (no trailing slash), then:

```bash
curl -fsS "$CANDIDATE_URL/api/health"
curl -fsS "$CANDIDATE_URL/api/rag/status"
(cd backend && API_BASE_URL="$CANDIDATE_URL" EXPECTED_MODEL_BACKEND=cnn \
  uv run --locked pytest tests/integration/test_live_api.py -v)
```

Check that the candidate revision's resolved image digest corresponds to the uploaded index's AMD64 manifest. Confirm all 12 live tests pass, compare predictions for the eight simulated test episodes against the locally validated image, and verify that `/api/rag/explain` returns a nonempty answer and five source passages using a real prediction as input. A healthy index is not sufficient: actual query embedding and generation must both succeed. Check Cloud Logging for successful `gemini_call` events (`embed` and `generate`) associated with the candidate revision and request ID.

After the team approves promotion and confirms no concurrent deployment, set `NEW_REVISION` to the exact tested revision name and run:

```bash
gcloud run services update-traffic converter-iq-api --project=omega-scope-507518-s3 \
  --region=us-central1 --to-revisions="$NEW_REVISION=100"
gcloud run services describe converter-iq-api --project=omega-scope-507518-s3 \
  --region=us-central1 --format='yaml(status.latestReadyRevisionName,status.traffic)'
PRODUCTION_URL=$(gcloud run services describe converter-iq-api \
  --project=omega-scope-507518-s3 --region=us-central1 --format='value(status.url)')
curl -fsS "$PRODUCTION_URL/api/health"
curl -fsS "$PRODUCTION_URL/api/rag/status"
(cd backend && API_BASE_URL="$PRODUCTION_URL" EXPECTED_MODEL_BACKEND=cnn \
  uv run --locked pytest tests/integration/test_live_api.py -v)
```

Confirm 100% traffic on the tested revision, correct version/backend, RAG status and 12 passed. Keep the former revision and image. If a serious regression occurs, coordinate a rollback to the recorded prior traffic allocation. For the November 28 rollout specifically, the prior revision was `converter-iq-api-00002-6bh` (100%); do not use this historical revision blindly for future rollouts.

```bash
# Example rollback for the November 28 rollout only; execute only if needed.
gcloud run services update-traffic converter-iq-api --project=omega-scope-507518-s3 \
  --region=us-central1 --to-revisions=converter-iq-api-00002-6bh=100
```

## 7. Evidence and testing

The November 28 production rollout achieved 12/12 live API tests; local/cloud comparison matched all eight sample episode labels, cycle labels and fault IDs, with maximum returned episode confidence difference 0.0. The candidate RAG request successfully retrieved five passages and generated an answer. The production URL's index status was checked after promotion. The candidate's successful Gemini calls took 749.1 ms (embedding) and 3321.1 ms (generation); these are single-request observations, not average or end-to-end latency.

- [Deployment verification](../ml/results/ms4/vertex-fine-leaf-3/deployment_verification.json)
- [Local/cloud sample comparison](../ml/results/ms4/vertex-fine-leaf-3/local_cloud_comparison.json)
- [Gemini structured logging](../ml/results/ms4/vertex-fine-leaf-3/cloud_gemini_logging.json)
- [Model provenance](../ml/results/ms4/vertex-fine-leaf-3/model_provenance.json)
- [Testing verification](../ml/results/ms4/vertex-fine-leaf-3/testing_verification.json)

For comprehensive manual test commands, see `docs/TESTING.md` in the final integrated MS4 submission. The local Backend suite with TensorFlow recorded 96 passed, 12 live-only skipped and 95.80% `app/` coverage; the 12 skipped tests were separately executed against running services. ML recorded 41 passed and 52.39% `modeling/` coverage; frontend recorded 36 passed and 97.41% line coverage. These are measured local results, not a claim that the final integrated CI has passed. The updated tests and evidence were committed after the runtime image build; the image provenance remains `e5f2014`.
