# ConverterIQ — Milestone 4 Evidence and Live Links

> Link index for TF review. GitHub links below are from team handoffs; live services may require project access. Refresh the CI deep link after the **final Section C PR** merges. Do not commit secrets, tokens, or team notification email addresses.

## MS4 — direct navigation

| Resource | Link | Show |
|---|---|---|
| Integration branch | [milestone4](https://github.com/LiladharPaudel/AC215_Convert-IQ/tree/milestone4) | All A+B+C deliverables and final submitted commit |
| Section A PR | [#15](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/15) | Backend, CI, local CNN, coverage, RAG |
| Section B PR | [#16](https://github.com/LiladharPaudel/AC215_Convert-IQ/pull/16) | Frontend Vitest/Playwright, banner, Docker image and CI |
| All GitHub Actions | [Actions](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions) | Find **final passing milestone4 run**; download backend-coverage, ml-coverage, frontend-coverage and playwright-report |
| Section B Demo | [Vidyard](https://share.vidyard.com/watch/NdM1KPiasrsJAqf5Jrhhg3) | Live Compose frontend → API diagnosis |
| Section A historical CI | [RAG-robustness branch run](https://github.com/LiladharPaudel/AC215_Convert-IQ/actions/runs/45308486026) | Historical A-only evidence; **not the final integrated CI** |
| Design | [DESIGN.md](DESIGN.md) | Architecture, user flow, sequence diagrams, design rationale, contracts |
| Testing | [TESTING.md](TESTING.md) | Test directory, commands, 50% gates, known untested code |
| Sample model provenance | [models/cnn/README.md](../models/cnn/README.md) | Old model hash `582389c0`, T=1.1395; refresh once Vertex model is promoted |

## W&B / Vertex AI / DVC provenance

| Evidence | Grounded identifier / place to open | Status |
|---|---|---|
| W&B project | `chingc28-harvard-university/converter-iq` (open under team W&B account) | Add direct project/run URLs from team account |
| Vertex first training | W&B `wise-shape-1`, Custom Job `1440500497428512768` | Existing run, not current deployed model |
| Vertex reproduction | W&B `fine-leaf-3`, Custom Job `872159363618308096` | Existing run, not current deployed model |
| Vertex evaluation | W&B `restful-capybara-2`, Custom Job `160053236185694208` | Macro-F1 0.6557; old T did not improve ECE |
| DVC model | `dvc.lock`, `models/cnn/README.md` | Current copy points to old production model |
| Promoted Vertex CNN | **Add actual W&B artifact/run ID, artifact checksum, calibration T and validated metrics once performed** | Pending |
| Model reliability / OOD | [MS3_MODEL_RELIABILITY.md](MS3_MODEL_RELIABILITY.md) | MSP AUROC 0.4235, Energy AUROC 0.9027 on Phase-A dropout; FPR95 high |

## Live application / monitoring

| Resource | Link |
|---|---|
| Local UI (after Compose) | http://localhost:5173 |
| Local API schema (after Compose) | http://localhost:8000/docs |
| Cloud Run current API | https://converter-iq-api-2ceexqz75q-uc.a.run.app/docs |
| Cloud Run model health | https://converter-iq-api-2ceexqz75q-uc.a.run.app/api/health |
| Cloud Monitoring dashboard | **Add authenticated Console deep link** |
| Vertex AI Custom Jobs / Pipeline | **Add authenticated Console deep links** |

## Pre-evaluation checklist

- [ ] Open the **final** `milestone4` green Actions run, not an earlier feature branch run.
- [ ] Confirm build ml/api/web, backend tests, ML tests, frontend tests and browser E2E.
- [ ] Check `/api/health` reports the intended model version; verify model provenance.
- [ ] If Vertex promotion completes, replace old `582389c0` status throughout docs.
- [ ] Test links signed in as a team member; keep sensitive credentials out of the repository.
