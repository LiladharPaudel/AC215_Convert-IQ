"""Fit the OOD (out-of-distribution) energy threshold for the served CNN.

Energy score per cycle: -T * logsumexp(logits / T), with the served temperature T.
Larger means the model has seen fewer signals like this one.

The threshold is a percentile of the energy on the in-distribution VALIDATION cycles
(default 95th: about 5% of normal cycles score above it). The test set and a synthetic
phase-A dropout copy of it are used only to report how the threshold behaves; they are
never used to choose it.

This is a screening hint for the API, not a safety alarm (see docs/MS3_MODEL_RELIABILITY.md).

Run from the repo root (data files stay outside the repo):
  uv run --no-project --python 3.11 --with tensorflow-cpu --with numpy --with scikit-learn \
    python ml/ms4/fit_ood_threshold.py --data-dir ../ood_data
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ml" / "modeling"))
from inference import asinh_scale, energy_score, get_logits_model, load_temperature  # noqa: E402

# Checksums of the validation and test inputs the served model was evaluated on
# (ml/results/ms4/vertex-fine-leaf-3/model_provenance.json).
EXPECTED_MD5 = {
    "X_val.npy": "43e9765787ecb86a3c88a34ae11ea763",
    "X_test.npy": "c39fc009f90ed00af501b9ef0df0cea9",
}
EPISODE_MIN_FRACTION = 0.5  # episode is flagged when more than half of its cycles are above the threshold


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cycles(path: Path) -> np.ndarray:
    digest = md5(path)
    if digest != EXPECTED_MD5[path.name]:
        raise ValueError(f"{path.name}: md5 {digest} does not match the evaluated file")
    x = np.load(path)
    if x.ndim != 3 or x.shape[1:] != (20, 3) or not np.isfinite(x).all():
        raise ValueError(f"{path.name}: expected finite cycles with shape (N,20,3), got {x.shape}")
    return x.astype(np.float32)


def energies(logits_model, x: np.ndarray, scale: np.ndarray, temperature: float, batch: int) -> np.ndarray:
    z = logits_model.predict(asinh_scale(x, scale), batch_size=batch, verbose=0)
    return energy_score(np.asarray(z, dtype=np.float64), temperature)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, required=True, help="folder with X_val.npy and X_test.npy")
    p.add_argument("--model-dir", type=Path, default=REPO / "models" / "cnn")
    p.add_argument("--out", type=Path, default=REPO / "models" / "cnn" / "ood_threshold.json")
    p.add_argument("--percentile", type=float, default=95.0)
    p.add_argument("--batch-size", type=int, default=1024)
    a = p.parse_args()
    if not 50 <= a.percentile < 100:
        p.error("--percentile must be in [50, 100)")

    meta = json.loads((a.model_dir / "metadata.json").read_text(encoding="utf-8"))
    model_file = a.model_dir / "final_cnn_k5_alpha040.keras"
    model_md5 = md5(model_file)
    if model_md5 != meta["files"]["final_cnn_k5_alpha040.keras"]["md5"]:
        raise ValueError("Model file does not match models/cnn/metadata.json")
    temperature = load_temperature(a.model_dir / "temperature.json")
    scale = np.load(a.model_dir / "channel_scale.npy")

    from tensorflow import keras

    logits_model = get_logits_model(keras.models.load_model(model_file, compile=False))

    x_val = load_cycles(a.data_dir / "X_val.npy")
    x_test = load_cycles(a.data_dir / "X_test.npy")
    dropout = x_test.copy()
    dropout[:, :, 0] = 0.0  # phase A sensor dropout: synthetic stress test, not real unknown faults

    e_val = energies(logits_model, x_val, scale, temperature, a.batch_size)
    e_test = energies(logits_model, x_test, scale, temperature, a.batch_size)
    e_drop = energies(logits_model, dropout, scale, temperature, a.batch_size)

    threshold = float(np.percentile(e_val, a.percentile))
    y = np.r_[np.zeros(len(e_test)), np.ones(len(e_drop))]
    result = {
        "method": "energy",
        "score": "-T * logsumexp(logits / T); larger = more unusual",
        "temperature": temperature,
        "percentile": a.percentile,
        "threshold": round(threshold, 6),
        "episode_min_fraction": EPISODE_MIN_FRACTION,
        "model_version": meta["model_version"],
        "model_md5": model_md5,
        "fit_data": {"file": "X_val.npy", "md5": EXPECTED_MD5["X_val.npy"], "n_cycles": len(e_val)},
        "check": {
            "data": {"file": "X_test.npy", "md5": EXPECTED_MD5["X_test.npy"], "n_cycles": len(e_test)},
            "val_flag_rate": round(float(np.mean(e_val > threshold)), 4),
            "test_flag_rate": round(float(np.mean(e_test > threshold)), 4),
            "phase_a_dropout_flag_rate": round(float(np.mean(e_drop > threshold)), 4),
            "auroc_test_vs_phase_a_dropout": round(float(roc_auc_score(y, np.r_[e_test, e_drop])), 4),
        },
        "note": ("Threshold fit on in-distribution validation cycles only. Phase-A dropout is a synthetic "
                 "stress test, not real unknown faults. A screening hint, not a safety alarm."),
    }
    a.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
