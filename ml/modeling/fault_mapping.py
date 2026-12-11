"""ConverterIQ 48-way CNN -> 8 product-category probability aggregation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DEFAULT_MAPPING = Path(__file__).with_name("fault_mapping.json")


def load_mapping(path: str | Path = DEFAULT_MAPPING) -> dict:
    mapping = json.loads(Path(path).read_text())
    groups = mapping["groups"]
    ids = [i for group in groups for i in group["fault_ids"]]
    if len(groups) != 8 or sorted(ids) != list(range(48)):
        raise ValueError("Mapping must cover fault IDs 0..47 exactly once in 8 groups")
    if sorted(g["product_id"] for g in groups) != list(range(8)):
        raise ValueError("Product IDs must cover 0..7 exactly once")
    return mapping


def aggregate_probs(probs: np.ndarray, mapping: dict | None = None) -> np.ndarray:
    """Aggregate calibrated 48-class probabilities into 8 categories.

    Input shape: (48,) or (N,48); output: (8,) or (N,8).
    Use calibrated per-fault probabilities; do NOT re-softmax 8 sums.
    """
    if mapping is None:
        mapping = load_mapping()
    x = np.asarray(probs, dtype=np.float64)
    if x.ndim not in (1, 2) or x.shape[-1] != 48:
        raise ValueError("Expected probabilities with shape (48,) or (N,48)")
    if not np.isfinite(x).all() or np.any(x < -1e-10):
        raise ValueError("Probabilities must be finite and nonnegative")
    if not np.allclose(x.sum(axis=-1), 1.0, rtol=1e-5, atol=1e-5):
        raise ValueError("48-class probability vectors must sum to 1")
    result = np.stack([x[..., g["fault_ids"]].sum(axis=-1) for g in mapping["groups"]], axis=-1)
    return result
