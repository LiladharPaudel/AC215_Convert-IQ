"""Compare temperatures on a frozen Vertex-trained CNN."""

import argparse
import json
import runpy
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.metrics import f1_score

parser = argparse.ArgumentParser()
parser.add_argument("--results-dir", type=Path, required=True)
args = parser.parse_args()

repo = Path(__file__).resolve().parents[2]
results = args.results_dir
logits_dir = results / "logits"

cal = runpy.run_path(
    str(repo / "ml/ms3/temperature_scaling_logits.py")
)
fm = runpy.run_path(
    str(repo / "ml/modeling/fault_mapping.py")
)

mapping = fm["load_mapping"]()

old_t = json.loads(
    (repo / "ml/results/ms3/calibration_logits/temperature.json")
    .read_text()
)["temperature"]

new_t = json.loads(
    (results / "calibration/temperature.json").read_text()
)["temperature"]

temperatures = {
    "uncalibrated": 1.0,
    "old_temperature": old_t,
    "new_temperature": new_t,
}

fault_to_product = np.empty(48, dtype=np.int64)

product_ids = np.array([
    g["product_id"] for g in mapping["groups"]
])

for group in mapping["groups"]:
    fault_to_product[group["fault_ids"]] = group["product_id"]

report = {"temperatures": temperatures}

for split in ["val", "test"]:
    z = cal["load_logits"](
        logits_dir / f"{split}_logits.npy"
    )
    y = cal["load_labels"](
        logits_dir / f"y_{split}.npy", len(z)
    )

    y8 = fault_to_product[y]
    report[split] = {}

    for name, t in temperatures.items():
        p = softmax(z / t, axis=1)
        pred = p.argmax(axis=1)

        m = cal["metrics"](z, y, t)

        m["macro_f1_48"] = float(
            f1_score(
                y, pred,
                labels=np.arange(48),
                average="macro",
                zero_division=0
            )
        )

        grouped = fm["aggregate_probs"](p, mapping)
        pred8 = product_ids[grouped.argmax(axis=1)]

        m["accuracy_8"] = float(np.mean(pred8 == y8))

        m["macro_f1_8"] = float(
            f1_score(
                y8, pred8,
                labels=np.arange(8),
                average="macro",
                zero_division=0
            )
        )

        report[split][name] = m

output = results / "temperature_comparison_reproduced.json"
output.write_text(json.dumps(report, indent=2) + "\n")

print(json.dumps(report, indent=2))
print("Saved:", output)
