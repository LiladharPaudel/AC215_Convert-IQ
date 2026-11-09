"""Plot ID validation/test reliability diagrams from original CNN logits.

Requires the output of temperature_scaling_logits.py. The stored validation-fit
T is applied unchanged to both splits. No retraining or refitting occurs.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import softmax


def load_logits(path: Path) -> np.ndarray:
    z = np.load(path, allow_pickle=False)
    if z.ndim != 2 or z.shape[0] == 0 or z.shape[1] != 48 or not np.isfinite(z).all():
        raise ValueError(f'Expected nonempty finite (N,48) logits at {path}')
    return z.astype(np.float64)


def load_labels(path: Path, n: int) -> np.ndarray:
    y = np.load(path, allow_pickle=False)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if y.ndim != 1 or len(y) != n or not np.issubdtype(y.dtype, np.integer) or np.any((y < 0) | (y >= 48)):
        raise ValueError(f'Expected {n} integer labels in [0,47] at {path}')
    return y


def bin_stats(z: np.ndarray, y: np.ndarray, temperature: float, bins: int = 15):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('Temperature must be finite and > 0')
    if bins < 2:
        raise ValueError('At least two bins required')
    p = softmax(z / temperature, axis=1)
    conf = p.max(axis=1)
    correct = (p.argmax(axis=1) == y)
    # Equal-width confidence bins, including confidence=1 in the final bin.
    indices = np.minimum((conf * bins).astype(int), bins - 1)
    rows = []
    for i in range(bins):
        mask = indices == i
        count = int(mask.sum())
        rows.append({
            'bin': i + 1,
            'lower': i / bins,
            'upper': (i + 1) / bins,
            'count': count,
            'avg_confidence': float(conf[mask].mean()) if count else None,
            'accuracy': float(correct[mask].mean()) if count else None,
        })
    ece = sum(row['count'] / len(y) * abs(row['accuracy'] - row['avg_confidence'])
              for row in rows if row['count'])
    return rows, float(ece), float(correct.mean()), float(conf.mean())


def plot_split(name: str, z: np.ndarray, y: np.ndarray, t: float, bins: int, out: Path) -> dict:
    before, ece0, accuracy0, avgconf0 = bin_stats(z, y, 1.0, bins)
    after, ece1, accuracy1, avgconf1 = bin_stats(z, y, t, bins)
    assert np.isclose(accuracy0, accuracy1), 'Temperature scaling unexpectedly changed argmax'

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], '--', color='gray', linewidth=1.5, label='Perfect calibration')
    for rows, label, marker, color in [
        (before, f'Before (ECE={ece0:.3%})', 'o', '#cc6d3d'),
        (after, f'After (ECE={ece1:.3%})', 's', '#246b9c'),
    ]:
        observed = [r for r in rows if r['count']]
        ax.plot([r['avg_confidence'] for r in observed],
                [r['accuracy'] for r in observed], marker=marker, linewidth=2,
                markersize=5, color=color, label=label)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel='Mean predicted confidence',
           ylabel='Observed accuracy', title=f'ConverterIQ — {name} reliability diagram (T={t:.4f})')
    ax.grid(alpha=0.22)
    ax.legend(loc='upper left')
    fig.tight_layout()
    fig.savefig(out / f'{name}_reliability.png', dpi=180)
    plt.close(fig)

    for stage, rows in [('before', before), ('after', after)]:
        with (out / f'{name}_{stage}_bins.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['bin', 'lower', 'upper', 'count', 'avg_confidence', 'accuracy'])
            writer.writeheader()
            writer.writerows(rows)
    return {
        'sample_count': len(y), 'temperature': t,
        'before': {'accuracy': accuracy0, 'ece': ece0, 'mean_confidence': avgconf0},
        'after': {'accuracy': accuracy1, 'ece': ece1, 'mean_confidence': avgconf1},
        'nonempty_bins_before': sum(r['count'] > 0 for r in before),
        'nonempty_bins_after': sum(r['count'] > 0 for r in after),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--val-logits', required=True, type=Path)
    p.add_argument('--val-labels', required=True, type=Path)
    p.add_argument('--test-logits', required=True, type=Path)
    p.add_argument('--test-labels', required=True, type=Path)
    p.add_argument('--temperature-json', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--bins', type=int, default=15)
    args = p.parse_args()

    report = json.loads(args.temperature_json.read_text())
    t = float(report['temperature'])
    if not np.isfinite(t) or t <= 0:
        raise ValueError('Invalid temperature in temperature.json')
    if args.bins < 2:
        raise ValueError('--bins must be >=2')
    args.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for split in ('val', 'test'):
        z = load_logits(getattr(args, f'{split}_logits'))
        y = load_labels(getattr(args, f'{split}_labels'), len(z))
        results[split] = plot_split(split, z, y, t, args.bins, args.out)
    results['note'] = 'Reliability plots use original logits and temperature fit on ID validation only. Empty confidence bins omitted from curves.'
    (args.out / 'reliability_summary.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
