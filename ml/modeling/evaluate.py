"""Evaluate the trained CNN on the held-out test set.

Loads the saved Keras model and channel_scale.npy, applies the same asinh scaling as
training and inference, and writes test metrics (accuracy, balanced accuracy, macro-F1,
weighted-F1, NLL, ECE-15) for the raw softmax and, if --temperature is given, for the
temperature-scaled probabilities as well. Used as the `evaluate` stage in dvc.yaml and
the `evaluate` component of the Vertex AI pipeline.

    python modeling/evaluate.py --data-dir data/processed --temperature 1.1395
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def asinh_scale(x, scale):
    return np.arcsinh(x / scale.reshape(1, 1, 3)).astype(np.float32)


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def ece(prob, y, bins=15):
    conf = prob.max(axis=1); pred = prob.argmax(axis=1); correct = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1); total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def metrics(prob, y):
    pred = prob.argmax(axis=1)
    eps = 1e-12
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "nll": float(-np.log(prob[np.arange(len(y)), y] + eps).mean()),
        "ece_15": ece(prob, y),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--model", type=Path, default=None, help="default: <data-dir>/final_cnn_k5_alpha040.keras")
    ap.add_argument("--temperature", type=float, default=None, help="validation-fitted temperature (e.g. 1.1395)")
    ap.add_argument("--output", type=Path, default=None, help="default: <data-dir>/test_metrics.json")
    a = ap.parse_args()
    model_path = a.model or a.data_dir / "final_cnn_k5_alpha040.keras"
    out_path = a.output or a.data_dir / "test_metrics.json"

    import tensorflow as tf  # noqa: E402

    X = np.load(a.data_dir / "X_test.npy"); y = np.load(a.data_dir / "y_test.npy")
    scale = np.load(a.data_dir / "channel_scale.npy")
    model = tf.keras.models.load_model(model_path)

    # Logits: rebuild the final Dense without its softmax and copy its weights, so temperature scaling applies to pre-softmax values.
    last = model.layers[-1]
    lin = tf.keras.layers.Dense(last.units, activation=None, name="logits")
    lin.build(last.input.shape); lin.set_weights(last.get_weights())
    logits_model = tf.keras.Model(model.inputs, lin(model.layers[-2].output))

    logits = logits_model.predict(asinh_scale(X, scale), batch_size=512, verbose=0)
    result = {
        "model": str(model_path.name), "n_test": int(len(y)), "evaluated_at": datetime.now().isoformat(timespec="seconds"),
        "raw": metrics(softmax(logits), y),
    }
    if a.temperature:
        result["temperature"] = a.temperature
        result["calibrated"] = metrics(softmax(logits / a.temperature), y)

    out_path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
