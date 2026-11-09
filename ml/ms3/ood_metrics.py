"""Evaluate OOD scores: OOD is positive, and larger score means more OOD.

Usage:
 python ood_metrics.py --id-probs results/test_calibrated_probs.npy \
   --ood-probs ood_calibrated_probs.npy --out results/ood_msp.json

The OOD probabilities must be calibrated using the *same* validation-fitted T;
never refit T or choose the OOD set after observing test metrics.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score


def report(id_score, ood_score):
    id_score = np.asarray(id_score, dtype=float)
    ood_score = np.asarray(ood_score, dtype=float)
    if not len(id_score) or not len(ood_score) or not np.all(np.isfinite(np.r_[id_score, ood_score])):
        raise ValueError('Both score arrays must be nonempty and finite')
    y = np.r_[np.zeros(len(id_score)), np.ones(len(ood_score))]
    s = np.r_[id_score, ood_score]
    fpr, tpr, _ = roc_curve(y, s)
    # First operating point achieving >=95% OOD recall.
    fpr95 = float(fpr[np.flatnonzero(tpr >= 0.95)[0]])
    return {'id_count': len(id_score), 'ood_count': len(ood_score),
            'auroc': float(roc_auc_score(y, s)),
            'aupr_ood': float(average_precision_score(y, s)),
            'fpr95': fpr95}


def read_probs(path):
    p = np.load(path)
    if p.ndim != 2 or p.shape[1] != 48 or np.any(~np.isfinite(p)) or np.any(p < 0) or not np.allclose(p.sum(1), 1, atol=1e-4):
        raise ValueError(f'Expected normalized (N,48) probabilities: {path}')
    return p


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--id-probs', required=True, type=Path)
    p.add_argument('--ood-probs', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    result = report(1 - read_probs(a.id_probs).max(axis=1),
                    1 - read_probs(a.ood_probs).max(axis=1))
    result['score'] = '1 - max calibrated softmax probability'
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))

if __name__ == '__main__':
    main()
