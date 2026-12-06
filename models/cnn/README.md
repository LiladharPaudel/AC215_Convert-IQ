# ConverterIQ CNN Serving Artifacts

This directory contains a Git-tracked serving copy of
the Vertex AI-trained CNN and its calibration artifacts.
Local Docker Compose and CI can load the CNN without
Google Cloud credentials.

## Model version

`cnn-k5-a040-T1.01-40ba3cb5`

## Training provenance

- Platform: Vertex AI Custom Training
- Job ID: 872159363618308096
- W&B run: fine-leaf-3 (9gt02kv9)
- W&B artifact:
  run-9gt02kv9-final_cnn_k5_alpha040.keras:v0
- Training epochs: 70
- Best epoch: 65
- Best validation macro-F1: 0.6567

[W&B training run](https://forge.coreweave.com/wandb/chingc28-harvard-university/converter-iq/runs/9gt02kv9)

## Serving files

| File | MD5 |
|---|---|
| final_cnn_k5_alpha040.keras | 40ba3cb5896549a5a9bb00688cb55be9 |
| channel_scale.npy | 37d72b55f1a87d684be259b2df8486de |
| temperature.json | 9d8f9689be8df1c62b7a5520bd462825 |

The fitted temperature is 1.0121313057324515.
The rounded temperature in the model version is
for identification only.

## OOD threshold

`ood_threshold.json` holds the energy-score threshold for the API's
out-of-distribution check (95th percentile on the validation cycles,
made by `ml/ms4/fit_ood_threshold.py`). It records the model MD5; the API
uses it only when that matches the loaded model file. See
[the API docs](../../backend/API.md) for the field and the results.

## DVC source of truth

DVC pointer:
`ml/artifacts/vertex-fine-leaf-3.dvc`

Directory hash:
`001589ef36c6a35e397f2be36976e6d5.dir`

The original MS3 DVC pipeline and dvc.lock are preserved
as historical training records.

To retrieve this serving package from the DVC remote,
run from the repository root:

    dvc pull ml/artifacts/vertex-fine-leaf-3.dvc

Copy the three artifacts into models/cnn/ and verify
their checksums against metadata.json.

## Calibration and evaluation

Temperature was fitted on 58,227 validation samples.
The held-out test set contains 57,639 samples.

The new temperature reduces validation NLL compared
with the uncalibrated model, but does not improve
test NLL or ECE.

The CNN weights were not modified during calibration.

## Evidence

- [Model metadata](metadata.json)
- [Model provenance](../../ml/results/ms4/vertex-fine-leaf-3/model_provenance.json)
- [Temperature comparison](../../ml/results/ms4/vertex-fine-leaf-3/temperature_comparison.json)
- [Reproducible evaluation script](../../ml/ms4/compare_temperatures.py)

## Deployment status

The DVC serving package has been uploaded and verified.
The local serving copy matches the DVC package.

Local runtime regression testing and Cloud Run
redeployment have been completed and verified.

- Cloud Run revision: `converter-iq-api-00003-fah`
- Model version: `cnn-k5-a040-T1.01-40ba3cb5`
- Production traffic: 100% at deployment verification
- Local API regression tests: 12/12 passed
- Production API regression tests: 12/12 passed
- Local/cloud prediction consistency: 8/8 samples matched,
  with zero difference in returned episode confidence.

Deployment and verification evidence:

- [Deployment verification](../../ml/results/ms4/vertex-fine-leaf-3/deployment_verification.json)
- [Local/cloud comparison](../../ml/results/ms4/vertex-fine-leaf-3/local_cloud_comparison.json)
- [Testing verification](../../ml/results/ms4/vertex-fine-leaf-3/testing_verification.json)
- [Deployment and rollback instructions](../../mlops/README_DEPLOY.md)
