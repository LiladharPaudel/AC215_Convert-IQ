"""Vertex AI Pipeline for ConverterIQ: preprocess -> baselines, preprocess -> train -> evaluate.

Each component runs the ml image from Artifact Registry with the same command as the
local docker-compose job, so the pipeline and `docker compose run ml-*` execute identical
code. Data lives in the project bucket, mounted inside each container at /gcs/<bucket>/.

    python ml/pipeline/pipeline.py                 # compile to ml/pipeline/pipeline.json
    python ml/pipeline/pipeline.py --submit        # compile + submit (full 70-epoch train)
    python ml/pipeline/pipeline.py --submit --epochs 3
"""
import argparse
from pathlib import Path

from kfp import compiler, dsl

PROJECT = "omega-scope-507518-s3"
REGION = "us-central1"
BUCKET = "omega-scope-507518-s3-convert-iq"
IMAGE = f"{REGION}-docker.pkg.dev/{PROJECT}/convert-iq/ml:latest"
DATA_DIR = f"/gcs/{BUCKET}/vertex"                 # raw JSON at <DATA_DIR>/id_mea_2.json, arrays in <DATA_DIR>/processed
PIPELINE_ROOT = f"gs://{BUCKET}/pipeline-root"
SERVICE_ACCOUNT = "201684242028-compute@developer.gserviceaccount.com"


@dsl.container_component
def preprocess(data_dir: str):
    """Raw JSON -> episode-aware split -> (N,20,3) tensors + channel scale."""
    return dsl.ContainerSpec(image=IMAGE, command=["python", "-m", "src.preprocess"],
                             args=["--raw", f"{data_dir}/id_mea_2.json"])


@dsl.container_component
def baselines(data_dir: str):
    """Decision tree + random forest on the flattened 60-vector; writes baseline_results.json."""
    return dsl.ContainerSpec(image=IMAGE, command=["python", "modeling/train_baselines.py"],
                             args=["--data-dir", f"{data_dir}/processed", "--output", f"{data_dir}/processed/baseline_results.json"])


@dsl.container_component
def train_cnn(data_dir: str, epochs: int):
    """Final 1D CNN (k=5, alpha=0.40); saves final_cnn_k5_alpha040.keras next to the data."""
    return dsl.ContainerSpec(image=IMAGE, command=["python", "modeling/train_final_cnn.py"],
                             args=["--data-dir", f"{data_dir}/processed", "--epochs", epochs])


@dsl.container_component
def evaluate(data_dir: str, temperature: float):
    """Held-out test metrics for the trained CNN (raw and temperature-scaled); writes test_metrics.json."""
    return dsl.ContainerSpec(image=IMAGE, command=["python", "modeling/evaluate.py"],
                             args=["--data-dir", f"{data_dir}/processed", "--temperature", temperature])


@dsl.pipeline(name="convert-iq-training", description="ConverterIQ: preprocess, baselines, 1D CNN training, evaluation")
def convert_iq_pipeline(data_dir: str = DATA_DIR, epochs: int = 70, temperature: float = 1.1395):
    pre = preprocess(data_dir=data_dir)
    pre.set_env_variable("ML_DATA_DIR", DATA_DIR).set_cpu_limit("8").set_memory_limit("30G")  # env values must be literals

    base = baselines(data_dir=data_dir).after(pre)
    base.set_cpu_limit("8").set_memory_limit("30G")

    train = train_cnn(data_dir=data_dir, epochs=epochs).after(pre)
    train.set_env_variable("PYTHONUNBUFFERED", "1").set_cpu_limit("8").set_memory_limit("30G")

    ev = evaluate(data_dir=data_dir, temperature=temperature).after(train)
    ev.set_cpu_limit("4").set_memory_limit("16G")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--out", default=str(Path(__file__).with_name("pipeline.json")))
    a = ap.parse_args()

    compiler.Compiler().compile(pipeline_func=convert_iq_pipeline, package_path=a.out)
    print(f"compiled -> {a.out}")

    if a.submit:
        from google.cloud import aiplatform

        aiplatform.init(project=PROJECT, location=REGION, staging_bucket=f"gs://{BUCKET}")
        job = aiplatform.PipelineJob(
            display_name="convert-iq-training",
            template_path=a.out,
            pipeline_root=PIPELINE_ROOT,
            parameter_values={"data_dir": DATA_DIR, "epochs": a.epochs, "temperature": 1.1395},
            enable_caching=False,
        )
        job.submit(service_account=SERVICE_ACCOUNT)
        print(f"submitted: {job.resource_name}")
        print(f"console:   https://console.cloud.google.com/vertex-ai/pipelines/runs?project={PROJECT}")


if __name__ == "__main__":
    main()
