# Deployment on Kubernetes (Milestone 5, Section A)

ConverterIQ runs on Google Kubernetes Engine (GKE) at **http://35.255.157.87**. A merge into `main` that changes the app deploys it automatically after the CI checks pass.

**Change the live app only through a merge into `main`.** Do not run `kubectl apply` on the `k8s/` files by hand: the repo copies name the first images, and the workflow replaces those names during each deployment.

## What runs where

| Part | Details |
|---|---|
| Cluster | `convert-iq-gke` (GKE Autopilot), region `us-central1`, project `omega-scope-507518-s3` |
| Namespace | `convert-iq` |
| Backend | Deployment and Service `api`: FastAPI, the CNN model and the assistant. 1 pod, reached only from inside the cluster |
| Frontend | Deployment and Service `web`: React app on nginx. 1 pod, public through a load balancer on a reserved address |
| Settings | ConfigMap `api-config`: model backend, model version, project and region |
| Vertex AI access | Workload Identity for the Kubernetes service account `convert-iq-api`; no key files |
| Backup | Cloud Run service `converter-iq-api` (backend only), see [`mlops/README_DEPLOY.md`](../../mlops/README_DEPLOY.md) |

A request travels from the browser to the load balancer, then to `web` (nginx), which forwards `/api/` to `api`. The backend answers with the CNN model, or uses Vertex AI for the assistant.

Files: [`k8s/namespace.yaml`](../../k8s/namespace.yaml), [`k8s/api.yaml`](../../k8s/api.yaml), [`k8s/frontend.yaml`](../../k8s/frontend.yaml), [`cd-gke.yml`](../../.github/workflows/cd-gke.yml) and the `deploy` job in [`ci.yml`](../../.github/workflows/ci.yml).

## Automatic deployment

1. CI runs the checks for the parts that changed: lint, unit tests, live API tests, image builds and the browser test.
2. If no check fails, the `deploy` job logs in to Google Cloud with a short-lived token (Workload Identity Federation). There is no key file.
3. It downloads the model named in `models/cnn/metadata.json` from DVC. The build checks the checksums of the model and the document embeddings.
4. It builds the backend and frontend images and pushes them to Artifact Registry.
5. It updates the cluster and waits until the new pods are ready. The old pods keep running until then.
6. It checks the health and model version, then runs the live API tests against the public address.

Pull requests and merges into `milestone5` never deploy. Merges that change only `docs/` or the README do not deploy either.

### Start a deployment by hand

This runs all the checks and then deploys `main`. It needs the GitHub CLI and write access to the repo:

```bash
gh workflow run ci.yml --repo LiladharPaudel/AC215_Convert-IQ --ref main -f deploy=true
```

### Evidence

| Run | Started by | Result |
|---|---|---|
| [CI #119](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/runs/48927002870) | By hand, from the feature branch | Passed, 12 of 12 live tests |
| [CI #131](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/runs/48934189027) | Merge into `main` ([#44](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/44)) | Passed, 12 of 12 live tests, about 8 minutes including CI |

## Connect to the cluster

Needed only for scaling, logs and checks. It needs the Google Cloud CLI, `kubectl` and access to the project:

```bash
gcloud components install gke-gcloud-auth-plugin
```

```bash
gcloud container clusters get-credentials convert-iq-gke --region us-central1 --project omega-scope-507518-s3
```

```bash
kubectl get pods,svc -n convert-iq
```

Both pods, `api` and `web`, should be `Running` and `1/1` ready.

## Scaling

The commands and the results of our demo are in [SCALING.md](SCALING.md).

## Rollback

**Automatic.** If a step fails after the deployment has started, the workflow puts back the previous backend, frontend and model version, and the run is marked as failed. This is built in but has not been tested: no deployment has failed so far.

**Through Git (the normal way).**

1. On GitHub, open the pull request that caused the problem and click **Revert**.
2. Merge the revert into `milestone5`, then merge `milestone5` into `main`.
3. The normal deployment puts the reverted code live.

If the change touched training code or data, add `[skip retrain]` to the merge messages, or it starts a training run.

**Quickly, only if the live app is broken.** This goes back to the version before the current one. It has not been tested on our app.

**If the model changed too,** restore its version first. `MODEL_VERSION` is stored in the `api-config` ConfigMap, and `rollout undo` does not change it, so the app could report the wrong model version. The previous version is the `model_version` in `models/cnn/metadata.json` at the last good commit. Replace `PREVIOUS_MODEL_VERSION` with it:

```bash
kubectl patch configmap api-config -n convert-iq --type merge -p '{"data":{"MODEL_VERSION":"PREVIOUS_MODEL_VERSION"}}'
```

Then go back to the previous version of the app:

```bash
kubectl rollout undo deployment/api -n convert-iq
```

```bash
kubectl rollout undo deployment/web -n convert-iq
```

```bash
kubectl rollout status deployment/api -n convert-iq
```

Revert the change in Git afterwards, or the next deployment brings it back.

## Check that the app works

| Check | Expected result |
|---|---|
| http://35.255.157.87 | The app opens |
| http://35.255.157.87/api/health | `status` is `ok`, `model_backend` is `cnn`, and the model version is shown |
| Upload a sample recording | A diagnosis, with a warning if the input looks unusual |
| Upload a recording with all zeros | Rejected with a clear message (HTTP 422) |
| Ask the assistant a question | An answer that names its sources |

The interactive API docs (`/docs`) are not available on the GKE address, because nginx forwards only `/api/`. Use [`backend/API.md`](../../backend/API.md) instead.

## Known limits

- The app uses `http`, not `https`, so browsers may show "Not secure".
- The backend and the frontend have one pod each, so a pod restart can cause a short gap.
- The backend takes 30 seconds or more to load the model when a pod starts.
- Scaling of pods is manual.
- The automatic rollback and the quick manual rollback have not been tested.
