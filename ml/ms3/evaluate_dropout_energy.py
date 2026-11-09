"""Energy-score comparison for the existing 1,000-example phase-A dropout benchmark.

Reuses the ID logits and exact sample indices from evaluate_dropout_msp.py.
Recomputes only dropout logits with the frozen MS2 CNN. Higher energy = OOD.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from evaluate_dropout_msp import asinh_scale, make_logits_model, ood_metrics, msp_ood_score


def energy_score(logits: np.ndarray, temperature: float) -> np.ndarray:
    """OOD-positive energy: -T*logsumexp(logits/T), larger is more OOD."""
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[1] != 48 or not np.isfinite(logits).all():
        raise ValueError('Expected finite logits with shape (N,48)')
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('Temperature must be finite and positive')
    return -temperature * logsumexp(logits / temperature, axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data/processed'))
    parser.add_argument('--id-logits', type=Path, default=Path('results/ms3/test_logits.npy'))
    parser.add_argument('--temperature-json', type=Path,
                        default=Path('results/ms3/calibration_logits/temperature.json'))
    parser.add_argument('--dropout-dir', type=Path, default=Path('results/ms3/ood_dropout'))
    parser.add_argument('--out', type=Path, default=Path('results/ms3/ood_dropout/energy_comparison.json'))
    parser.add_argument('--batch-size', type=int, default=256)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')

    temperature = float(json.loads(args.temperature_json.read_text())['temperature'])
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('Temperature must be finite and positive')
    old_metrics = json.loads((args.dropout_dir / 'metrics.json').read_text())
    indices = np.load(args.dropout_dir / 'sample_indices.npy')
    if indices.ndim != 1 or len(indices) == 0 or indices.dtype.kind not in 'iu':
        raise ValueError('Expected nonempty integer sample indices')
    if len(np.unique(indices)) != len(indices):
        raise ValueError('Duplicate sample indices')
    if old_metrics.get('corruption') != 'phase_A_zero' or old_metrics.get('n_id') != len(indices):
        raise ValueError('Existing benchmark does not match phase-A dropout indices')
    if not np.isclose(float(old_metrics['temperature']), temperature, atol=1e-10, rtol=0):
        raise ValueError('Temperature mismatch with initial MSP benchmark')
    x_test = np.load(args.data_dir / 'X_test.npy', mmap_mode='r')
    saved_logits = np.load(args.id_logits, mmap_mode='r')
    if x_test.ndim != 3 or x_test.shape[1:] != (20, 3) or saved_logits.shape != (len(x_test), 48):
        raise ValueError('Input data and saved ID logits have incompatible shapes')
    if indices.min() < 0 or indices.max() >= len(x_test):
        raise ValueError('Sample indices outside X_test bounds')

    original = np.asarray(x_test[indices], dtype=np.float32)
    id_logits = np.asarray(saved_logits[indices], dtype=np.float64)
    if not np.isfinite(original).all():
        raise ValueError('Original waveforms contain nonfinite values')
    scale = np.load(args.data_dir / 'channel_scale.npy')

    from tensorflow import keras
    model = keras.models.load_model(args.data_dir / 'final_cnn_k5_alpha040.keras', compile=False)
    logits_model = make_logits_model(model)
    check_id = logits_model.predict(asinh_scale(original, scale), batch_size=args.batch_size, verbose=0)
    max_diff = float(np.max(np.abs(check_id.astype(np.float64) - id_logits)))
    if max_diff > 1e-3:
        raise ValueError(f'CNN or test data mismatch: max ID logit difference {max_diff:.5g}')

    dropout = original.copy()
    dropout[:, :, 0] = 0.0
    ood_logits = logits_model.predict(asinh_scale(dropout, scale), batch_size=args.batch_size, verbose=0)

    energy = ood_metrics(energy_score(id_logits, temperature), energy_score(ood_logits, temperature))
    msp = ood_metrics(msp_ood_score(id_logits, temperature), msp_ood_score(ood_logits, temperature))
    # Exact same sample selection and score convention should reproduce original MSP result.
    if abs(msp['auroc'] - float(old_metrics['auroc'])) > 1e-9 or abs(msp['fpr95'] - float(old_metrics['fpr95'])) > 1e-9:
        raise ValueError('MSP result differs from original benchmark; check data/model/version')
    report = {
        'benchmark': 'synthetic_phase_A_zero',
        'n_id': int(len(indices)), 'n_ood': int(len(indices)),
        'temperature': temperature, 'score_direction': 'higher_is_more_OOD',
        'msp': {'auroc': msp['auroc'], 'fpr95': msp['fpr95']},
        'energy': {'auroc': energy['auroc'], 'fpr95': energy['fpr95']},
        'max_id_logits_disagreement': max_diff,
        'note': 'Fixed frozen model, same 1000 paired samples. Energy is -T*logsumexp(logits/T); higher means OOD. This is synthetic sensor corruption, not unknown-fault evaluation.'
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(f'ID={len(indices)}, OOD={len(indices)}, T={temperature:.4f}')
    print(f'MSP:    AUROC={msp["auroc"]:.4f}, FPR95={msp["fpr95"]:.4f}')
    print(f'Energy: AUROC={energy["auroc"]:.4f}, FPR95={energy["fpr95"]:.4f}')
    print(f'Saved: {args.out}')


if __name__ == '__main__':
    main()
