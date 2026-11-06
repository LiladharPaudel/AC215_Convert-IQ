"""Minimal ConverterIQ OOD baseline: phase-A sensor dropout, calibrated MSP.

Uses 1000 fixed-seed paired test examples. OOD=positive, higher score means
more OOD. A synthetic sensor-failure stress test, NOT novel fault detection.

Run in ML container (WORKDIR=/ml); no model training or threshold fitting.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.metrics import roc_auc_score, roc_curve


def asinh_scale(x: np.ndarray, scale: np.ndarray) -> np.ndarray:
    scale = np.asarray(scale, dtype=np.float64)
    if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError('channel_scale must be three positive finite values')
    return np.arcsinh(x / scale.reshape(1, 1, 3)).astype(np.float32)


def msp_ood_score(logits: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[1] != 48 or not np.isfinite(logits).all():
        raise ValueError('Expected finite logits with shape (N,48)')
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('Temperature must be positive')
    return 1.0 - softmax(logits / temperature, axis=1).max(axis=1)


def ood_metrics(id_scores: np.ndarray, ood_scores: np.ndarray) -> dict:
    """FPR95: minimum ID false positive rate at >=95% OOD recall."""
    id_scores, ood_scores = np.asarray(id_scores), np.asarray(ood_scores)
    if id_scores.ndim != 1 or ood_scores.ndim != 1 or min(len(id_scores), len(ood_scores)) == 0:
        raise ValueError('Expected non-empty 1D score vectors')
    if not np.isfinite(id_scores).all() or not np.isfinite(ood_scores).all():
        raise ValueError('Non-finite scores')
    labels = np.r_[np.zeros(len(id_scores), dtype=int), np.ones(len(ood_scores), dtype=int)]
    scores = np.r_[id_scores, ood_scores]
    fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
    return {'auroc': float(roc_auc_score(labels, scores)),
            'fpr95': float(np.min(fpr[tpr >= 0.95])),
            'n_id': int(len(id_scores)), 'n_ood': int(len(ood_scores))}


def make_logits_model(model):
    """Use the trained final Dense layer weights without its softmax activation."""
    from tensorflow import keras
    final = model.layers[-1]
    if (not isinstance(final, keras.layers.Dense) or final.units != 48 or
            keras.activations.serialize(final.activation) != 'softmax'):
        raise ValueError('Expected final Dense(48, softmax) layer')
    features = keras.Model(model.inputs, model.layers[-2].output)
    inp = keras.Input(shape=(20, 3))
    linear = keras.layers.Dense(48, activation=None)
    logits_model = keras.Model(inp, linear(features(inp, training=False)))
    linear.set_weights(final.get_weights())
    return logits_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data/processed'))
    parser.add_argument('--id-logits', type=Path, default=Path('results/ms3/test_logits.npy'))
    parser.add_argument('--temperature-json', type=Path,
                        default=Path('results/ms3/calibration_logits/temperature.json'))
    parser.add_argument('--out', type=Path, default=Path('results/ms3/ood_dropout'))
    parser.add_argument('--n-samples', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch-size', type=int, default=256)
    args = parser.parse_args()
    if args.n_samples < 1 or args.batch_size < 1:
        parser.error('--n-samples and --batch-size must be positive')

    temperature = float(json.loads(args.temperature_json.read_text())['temperature'])
    x_test = np.load(args.data_dir / 'X_test.npy', mmap_mode='r')
    saved_logits = np.load(args.id_logits, mmap_mode='r')
    scale = np.load(args.data_dir / 'channel_scale.npy')
    if x_test.ndim != 3 or x_test.shape[1:] != (20, 3) or not len(x_test):
        raise ValueError('Expected X_test with shape (N,20,3)')
    if saved_logits.shape != (len(x_test), 48):
        raise ValueError('Saved logits do not match X_test size')
    n = min(len(x_test), args.n_samples)
    idx = np.sort(np.random.default_rng(args.seed).choice(len(x_test), size=n, replace=False))
    original = np.asarray(x_test[idx], dtype=np.float32)
    reference_logits = np.asarray(saved_logits[idx], dtype=np.float64)
    if not np.isfinite(original).all() or not np.isfinite(reference_logits).all():
        raise ValueError('Inputs must be finite')

    from tensorflow import keras
    model = keras.models.load_model(args.data_dir / 'final_cnn_k5_alpha040.keras', compile=False)
    logits_model = make_logits_model(model)
    id_recomputed = logits_model.predict(asinh_scale(original, scale), batch_size=args.batch_size, verbose=0)
    max_diff = float(np.max(np.abs(id_recomputed.astype(np.float64) - reference_logits)))
    if max_diff > 1e-3:
        raise ValueError(f'ID logits and original waveforms mismatch (max difference={max_diff:.6g})')

    dropout = original.copy()
    dropout[:, :, 0] = 0.0  # fixed phase A; no other perturbations
    ood_logits = logits_model.predict(asinh_scale(dropout, scale), batch_size=args.batch_size, verbose=0)
    id_scores = msp_ood_score(reference_logits, temperature)
    ood_scores = msp_ood_score(ood_logits, temperature)
    result = ood_metrics(id_scores, ood_scores)
    result.update({'temperature': temperature, 'seed': args.seed, 'corruption': 'phase_A_zero',
                   'score': '1 - max(softmax(logits/T))', 'positive_label': 'OOD',
                   'max_id_logits_disagreement': max_diff,
                   'limitation': 'Synthetic phase-A sensor dropout only; not unseen fault detection.'})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    with (args.out / 'metrics.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=result.keys())
        writer.writeheader()
        writer.writerow(result)
    np.save(args.out / 'sample_indices.npy', idx)
    print(f'ID={n}, OOD={n}, T={temperature:.4f}')
    print(f'AUROC={result["auroc"]:.4f}, FPR95={result["fpr95"]:.4f}')
    print(f'Saved: {args.out / "metrics.json"}')


if __name__ == '__main__':
    main()
