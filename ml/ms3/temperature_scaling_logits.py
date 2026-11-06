"""Fit scalar temperature on *original* ID validation logits, evaluate on ID test.

Example:
 python ms3/temperature_scaling_logits.py \
   --val-logits results/ms3/val_logits.npy \
   --val-labels results/ms3/y_val.npy \
   --test-logits results/ms3/test_logits.npy \
   --test-labels results/ms3/y_test.npy \
   --out results/ms3/calibration_logits

This does NOT retrain the model. OOD data are not used to fit T.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax


def load_logits(path: Path) -> np.ndarray:
    z = np.asarray(np.load(path), dtype=np.float64)
    if z.ndim != 2 or z.shape[0] == 0 or z.shape[1] != 48 or not np.isfinite(z).all():
        raise ValueError(f"Expected nonempty finite (N,48) logits: {path}")
    return z


def load_labels(path: Path, count: int) -> np.ndarray:
    raw = np.load(path)
    if raw.ndim > 2 or (raw.ndim == 2 and raw.shape[1] != 1):
        raise ValueError(f"Expected 1D integer labels: {path}")
    y = raw.reshape(-1)
    if len(y) != count or not np.issubdtype(y.dtype, np.integer) or np.any((y < 0) | (y >= 48)):
        raise ValueError(f"Expected {count} integer labels in [0,47]: {path}")
    return y.astype(np.int64)


def metrics(z: np.ndarray, y: np.ndarray, temperature: float, bins: int = 15) -> dict:
    p = softmax(z / temperature, axis=1)
    pred, conf = p.argmax(axis=1), p.max(axis=1)
    accuracy = float(np.mean(pred == y))
    logp = z / temperature - logsumexp(z / temperature, axis=1, keepdims=True)
    nll = float(-np.mean(logp[np.arange(len(y)), y]))
    brier = float(np.mean(np.sum(p * p, axis=1) - 2 * p[np.arange(len(y)), y] + 1))
    ece = 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    for i in range(bins):
        mask = (conf >= edges[i]) & ((conf < edges[i+1]) if i < bins-1 else (conf <= edges[i+1]))
        if mask.any():
            ece += float(mask.mean() * abs(np.mean(pred[mask] == y[mask]) - conf[mask].mean()))
    return {"accuracy": accuracy, "nll": nll, "ece_15": ece, "brier": brier}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--val-logits', type=Path, required=True)
    parser.add_argument('--val-labels', type=Path, required=True)
    parser.add_argument('--test-logits', type=Path, required=True)
    parser.add_argument('--test-labels', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    vz, tz = load_logits(args.val_logits), load_logits(args.test_logits)
    vy, ty = load_labels(args.val_labels, len(vz)), load_labels(args.test_labels, len(tz))
    def val_nll(log_t: float) -> float:
        t = np.exp(log_t)
        q = vz / t
        return float(np.mean(logsumexp(q, axis=1) - q[np.arange(len(vy)), vy]))
    optimum = minimize_scalar(val_nll, bounds=(np.log(.05), np.log(100.)), method='bounded', options={'xatol': 1e-7})
    if not optimum.success:
        raise RuntimeError(f"Temperature optimization failed: {optimum.message}")
    t = float(np.exp(optimum.x))
    result = {
        'temperature': t,
        'validation': {'before': metrics(vz, vy, 1.), 'after': metrics(vz, vy, t)},
        'test': {'before': metrics(tz, ty, 1.), 'after': metrics(tz, ty, t)},
        'note': 'Fit on ID validation logits only; ID test never used to optimize temperature.',
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'temperature.json').write_text(json.dumps(result, indent=2) + '\n')
    np.save(args.out / 'test_calibrated_probs.npy', softmax(tz / t, axis=1).astype(np.float32))
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
