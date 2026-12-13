"""Evaluate candidate and live validation logits against the pinned MS5 policy."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.metrics import f1_score


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(logit_path, temperature_path, y):
    z = np.asarray(np.load(logit_path, allow_pickle=False), dtype=np.float64)
    t = json.loads(temperature_path.read_text())["temperature"]
    if type(t) not in (int, float) or not np.isfinite(t) or t <= 0:
        raise ValueError("Expected a positive finite numeric serving temperature")
    if z.shape != (len(y), 48) or not np.isfinite(z).all():
        raise ValueError("Expected finite validation logits with shape (N,48)")
    p = softmax(z / t, axis=1)
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite calibrated probability")
    pred = p.argmax(axis=1)
    conf = p.max(axis=1)
    correct = pred == y
    support = np.bincount(y, minlength=48)
    tp = np.bincount(y[correct], minlength=48)
    recall = tp / support
    edges = np.linspace(0, 1, 16)
    bins = np.searchsorted(edges[1:-1], conf, side="right")
    gaps = np.bincount(bins, weights=correct.astype(float) - conf, minlength=15)
    return dict(macro_f1=float(f1_score(y, pred, labels=np.arange(48), average="macro")),
                ece15=float(np.abs(gaps).sum()/len(y)), recall=recall.tolist(),
                support=support.tolist(), true_positives=tp.tolist(), temperature=t,
                logits_sha256=digest(logit_path), temperature_sha256=digest(temperature_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("x-val", "y-val", "candidate-logits", "candidate-temperature",
                 "live-logits", "live-temperature", "report"):
        parser.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    policy = json.loads(Path(__file__).with_name("policy.json").read_text())
    for path, key in ((args.x_val,"X_val.npy"), (args.y_val,"y_val.npy")):
        if digest(path) != policy["split_sha256"][key]:
            raise ValueError(f"Validation hash mismatch: {key}")
    y = np.load(args.y_val, allow_pickle=False)
    if y.shape != (58227,) or not np.issubdtype(y.dtype, np.integer) or not np.array_equal(np.unique(y), np.arange(48)):
        raise ValueError("Expected 58,227 labels and all 48 original class IDs")
    candidate = measure(args.candidate_logits, args.candidate_temperature, y)
    live = measure(args.live_logits, args.live_temperature, y)
    base = policy["baseline"]
    min_f1 = max(base["macro_f1"], live["macro_f1"])
    max_ece = min(base["ece15"], live["ece15"])
    reference = np.maximum(base["recall"], live["recall"])
    floor = np.maximum(reference - policy["max_absolute_recall_drop"],
                       reference * (1 - policy["max_relative_recall_drop"]))
    eps = 1e-6  # metric tolerance: absorbs float32/CPU differences between runs (~1e-9); recall floors keep 1e-12 below
    eps_recall = 1e-12
    violations = []
    if candidate["macro_f1"] + eps < min_f1:
        violations.append("macro_f1")
    if candidate["ece15"] > max_ece + eps:
        violations.append("ece15")
    for i in np.flatnonzero(np.array(candidate["recall"]) + eps_recall < floor):
        violations.append(f"recall[{i}]")
    result = dict(decision="reject" if violations else "pass", violations=violations,
                  thresholds=dict(min_macro_f1=min_f1, max_ece15=max_ece, min_recall=floor.tolist()),
                  candidate=candidate, live=live, policy_sha256=digest(Path(__file__).with_name("policy.json")))
    args.report.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result["decision"], *violations)
    return int(bool(violations))


if __name__ == "__main__":
    raise SystemExit(main())
