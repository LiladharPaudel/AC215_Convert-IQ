# ConverterIQ — Milestone 4 Evidence and Live Links

Status updated December 1, 2026. The model integration branch has been deployed; integrate PRs #18, #19 and #17 (including notebook cleanup), then check final CI. Some links require the team's GitHub, W&B or Google Cloud access. Never commit credentials.

## MS4 — direct navigation

| Resource | Link | Evidence |
|---|---|---|
| Integration branch | [milestone4](https://github.com/LiladharPaudel/AC215_Convert-IQ/tree/milestone4) | Final integrated submission after review |
| Section A | [PR #15](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/15) | Backend, CI, RAG robustness |
| Section B | [PR #16](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/16) | Frontend, E2E, fallback notice |
| Section C | [PR #17](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/17) | Design, testing, README and links |
| Milestone 4 presentation | [ConverterIQ_Milestone_4_Presentation.pdf](ConverterIQ_Milestone_4_Presentation.pdf) | Slides for the MS4 presentation |
| Model integration | [PR #18](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/18) | New CNN, calibration, deployment and tests |
| ML helper tests | [PR #19](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/19), [CI run](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/runs/46609237113) | 50 ML tests, 68.73% coverage; `train_final_cnn.py` 62% (fake TensorFlow) |
| Runtime image source | [e5f2014](https://github.com/LiladharPaudel/AC215_Convert-IQ/commit/e5f2014) | Clean worktree image build |
| Testing/evidence | [a2a226b](https://github.com/LiladharPaudel/AC215_Convert-IQ/commit/a2a226b) | Eight new artifact tests, real CNN test, deployment/test evidence |
| GitHub Actions | [Actions](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions) | Final integrated run link to be added after merge; download coverage and Playwright reports |
| Final integrated CI | [milestone4 run](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/runs/47198416902) | All eight jobs green after PRs #15–#19 merged |
| Historical CI | [Section A run](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/runs/45308486026) | Not final integrated CI |
| Section B demo | [Vidyard](https://share.vidyard.com/watch/NdM1KPiasrsJAqf5Jrhhg3) | Historical frontend-to-API demo, before Vertex promotion |
| Design / testing | [DESIGN.md](DESIGN.md) · [TESTING.md](TESTING.md) | Architecture, diagrams, manual commands and coverage scope |
| Deployment guide | [README_DEPLOY.md](../mlops/README_DEPLOY.md) | Current build, deployment, verification and rollback |

## MS4 post-meeting technical reference (December 6, 2026)

| Resource | Link | Purpose |
|---|---|---|
| Canvas submission | [`1ccebb3`](https://github.com/LiladharPaudel/AC215_Convert-IQ/commit/1ccebb3bb8ce0d19d994797c43a6be839a62bf10) | Original submitted revision, unchanged by this follow-up |
| Submitted commit CI | [Push run 47217281649](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/runs/47217281649) | Verified successful push run for the submitted SHA; open Summary, jobs and available artifacts |
| End-to-end data flow | [DESIGN.md §3.2](DESIGN.md#32-end-to-end-data-flow) | Raw ingestion, preprocessing, DVC, training, model promotion, API and UI |
| Coverage navigation | [TESTING.md §8.1](TESTING.md#81-find-coverage-in-github-actions-submitted-ms4-revision) | Frontend summary; backend and ML logs; downloadable reports and gates |
| Linting guide | [TESTING.md §8.2](TESTING.md#82-linting-configuration-and-ci-execution) | Commands, configuration and CI behavior |
| Backend lint | [Ruff configuration](../backend/pyproject.toml) · [Backend workflow](../.github/workflows/ci-backend.yml) | Selected Python lint rules and pytest coverage command |
| Frontend lint and coverage | [ESLint configuration](../frontend/eslint.config.js) · [npm scripts](../frontend/package.json) · [Vite configuration](../frontend/vite.config.js) · [Frontend workflow](../.github/workflows/ci-frontend.yml) | React/JS lint rules, zero warnings, V8 coverage thresholds and job summary |
| ML coverage | [ML configuration](../ml/pyproject.toml) · [ML workflow](../.github/workflows/ci-ml.yml) | Modeling coverage scope and 50% floor; ML Ruff absent in submitted revision; separate follow-up branch available |
| CI entry point | [ci.yml](../.github/workflows/ci.yml) | Reusable workflows, push/pull-request triggers; path filters absent in submitted revision; separate follow-up branch available |
| Team technical review | [TESTING.md §8.3](TESTING.md#83-shared-technical-review-checklist-post-meeting) | Individual walkthrough of coverage, linting and data flow |

Earlier CI links and historical experimental evidence below remain as recorded. The submitted commit's CI run above is distinct from earlier integrated runs and subsequent documentation-only runs.

## W&B / Vertex AI / DVC provenance

| Evidence | Link or exact identifier | What to show |
|---|---|---|
| W&B project | [converter-iq](https://forge.coreweave.com/wandb/chingc28-harvard-university/converter-iq) | Training/evaluation runs |
| Vertex first training | `wise-shape-1`, Custom Job `1440500497428512768` | Original 70-epoch training |
| Selected Vertex run | [fine-leaf-3](https://forge.coreweave.com/wandb/chingc28-harvard-university/converter-iq/runs/9gt02kv9), Custom Job `872159363618308096` | Training curves, best epoch 65, validation macro-F1 0.6567 |
| W&B model artifact | `run-9gt02kv9-final_cnn_k5_alpha040.keras:v0` (Artifacts tab of selected run) | Model downloaded and compared byte-for-byte with GCS |
| Historical Vertex evaluation | `restful-capybara-2`, Custom Job `160053236185694208` | MS3 evaluation and old temperature limitation |
| MS4 classical baselines | [solar-star-4](https://forge.coreweave.com/wandb/chingc28-harvard-university/converter-iq/runs/zffp1p82) (`zffp1p82`) | Decision Tree and Random Forest, eight test metrics |
| MS4 CNN test evaluation | [ms4-vertex-cnn-test-evaluation](https://forge.coreweave.com/wandb/chingc28-harvard-university/converter-iq/runs/focirm7a) (`focirm7a`) | 18 metrics, model/data checksums, retrospective logging |
| Promoted DVC package | [vertex-fine-leaf-3.dvc](../ml/artifacts/vertex-fine-leaf-3.dvc) | Directory MD5 `001589ef36c6a35e397f2be36976e6d5.dir`; remote `gcs` |
| Serving metadata | [metadata.json](../models/cnn/metadata.json) · [model README](../models/cnn/README.md) | CNN MD5 `40ba3cb5896549a5a9bb00688cb55be9`, T=1.0121313057324515 |
| Historical model reliability / OOD | [MS3_MODEL_RELIABILITY.md](MS3_MODEL_RELIABILITY.md) | MSP/energy study, high FPR95; not a production detector |

## MS4 machine-readable evidence

The relative paths below resolve when the review branches are integrated. Until then, open the corresponding files in the model integration branch.

| File | Evidence |
|---|---|
| [model_provenance.json](../ml/results/ms4/vertex-fine-leaf-3/model_provenance.json) | Source run, artifact hashes and deployment status |
| [split_verification.json](../ml/results/ms4/vertex-fine-leaf-3/split_verification.json) | Independent splits and label alignment |
| [temperature.json](../ml/results/ms4/vertex-fine-leaf-3/temperature.json) · [temperature_comparison.json](../ml/results/ms4/vertex-fine-leaf-3/temperature_comparison.json) | Validation fit, old/new/raw held-out metrics |
| [requirements-calibration.txt](../ml/results/ms4/vertex-fine-leaf-3/requirements-calibration.txt) | Calibration environment |
| [rag_provenance.json](../ml/results/ms4/vertex-fine-leaf-3/rag_provenance.json) | Recovered 21-vector index, source and checksums |
| [deployment_verification.json](../ml/results/ms4/vertex-fine-leaf-3/deployment_verification.json) | Build source, cloud revision, traffic, four live test runs |
| [local_cloud_comparison.json](../ml/results/ms4/vertex-fine-leaf-3/local_cloud_comparison.json) | Eight samples, maximum returned confidence difference 0.0 |
| [cloud_gemini_logging.json](../ml/results/ms4/vertex-fine-leaf-3/cloud_gemini_logging.json) | Candidate embedding and generation success |
| [testing_verification.json](../ml/results/ms4/vertex-fine-leaf-3/testing_verification.json) | Historical Nov 28 local run: backend 96 passed / 95.80%, ML 41 / 52.39%, frontend 36 / 97.41% lines; superseding ML results are in PR #19 |

## MS4 — model comparison and experiment tracking evidence

### W&B screenshots

| Evidence | What it verifies |
|---|---|
| [All W&B runs](ms4/wandb-all-runs.png) | Five experiment records |
| [Baseline summary](ms4/wandb-baseline-summary.png) | Six config parameters and eight metrics |
| [Decision Tree charts](ms4/wandb-decision-tree.png) | Four test metrics |
| [Random Forest charts](ms4/wandb-random-forest.png) | Four test metrics |
| [CNN evaluation overview](ms4/wandb-cnn-test-overview.png) | Finished status and retrospective logging |
| [CNN evaluation summary](ms4/wandb-cnn-test-summary.png) | Fifteen config parameters and eighteen metrics |

### Comparison and verification artifacts

| File | Evidence |
|---|---|
| [Model comparison PNG](../ml/results/ms4/baseline-comparison/model_comparison.png) | Three models and four comparable metrics |
| [Model comparison JSON](../ml/results/ms4/baseline-comparison/model_comparison.json) | Full-precision test results |
| [Baseline rerun JSON](../ml/modeling/baseline_results_ms4_wandb.json) | W&B-enabled baseline results |
| [Reproducibility comparison](../ml/results/ms4/baseline-comparison/reproducibility_comparison.json) | Eight metric differences, maximum 0.0913 pp |
| [W&B run verification](../ml/results/ms4/baseline-comparison/wandb_run_verification.json) | Two new finished runs and their configurations/metrics |
| [Model/data verification](../ml/results/ms4/baseline-comparison/model_data_verification.json) | CNN artifact and test dataset checksum checks |

These artifacts supplement the historical Vertex training and
evaluation records. The comparison was completed after deployment.

## Live application / monitoring

| Resource | Link or identifier |
|---|---|
| Local UI | http://localhost:5173 (start Compose first) |
| Local API | http://localhost:8000/docs |
| Production API | https://converter-iq-api-2ceexqz75q-uc.a.run.app/docs |
| Production health | https://converter-iq-api-2ceexqz75q-uc.a.run.app/api/health |
| Production RAG | https://converter-iq-api-2ceexqz75q-uc.a.run.app/api/rag/status |
| Tagged revision | https://ms4-e5f2014---converter-iq-api-2ceexqz75q-uc.a.run.app/docs |
| Cloud Run console | [Cloud Run](https://console.cloud.google.com/run?project=omega-scope-507518-s3), service `converter-iq-api`, region `us-central1`, revision `converter-iq-api-00003-fah` |
| Vertex AI console | [Vertex AI](https://console.cloud.google.com/vertex-ai?project=omega-scope-507518-s3), Training → Custom jobs → `872159363618308096` |
| Artifact Registry console | [Artifact Registry](https://console.cloud.google.com/artifacts?project=omega-scope-507518-s3), `convert-iq/backend`, tag `cnn-ms4-40ba3cb5-e5f2014-20261128-190612` |
| Cloud Logging | [Logs Explorer](https://console.cloud.google.com/logs/query?project=omega-scope-507518-s3), revision `converter-iq-api-00003-fah`, request ID `ms4-e5f2014-rag-smoke`, event `gemini_call` |
| Cloud Monitoring | [Monitoring](https://console.cloud.google.com/monitoring?project=omega-scope-507518-s3); historical [dashboard screenshot](ms3/monitoring-dashboard.png); exact authenticated dashboard link to be confirmed by team |

## Final review checklist

- [ ] Review and merge #18, #19, #17 (including notebook cleanup); confirm green `milestone4` CI after each merge and record the final run URL.
- [ ] Confirm independent builds, backend/ML/frontend tests and Playwright E2E; retain coverage artifacts.
- [ ] Verify relative links and Mermaid rendering in the integrated branch.
- [ ] Verify a fresh clone's CNN health/version; check production health and RAG status.
- [ ] Confirm authenticated console and W&B links under team access. Do not publish tokens or keys.
