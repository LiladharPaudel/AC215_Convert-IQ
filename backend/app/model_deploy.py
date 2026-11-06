"""Deployment-ready model adapter.

This file intentionally keeps the existing API contract from ``backend/app/model.py``
so the frontend and FastAPI response schema do not change while you move toward a
real CNN deployment in Cloud Run.

- It exposes the same ``classify(cycle) -> Prediction`` contract.
- If a trained model artifact is available, it loads it once and uses it.
- If no model artifact is present, it gracefully falls back to the current
  rule-based logic so the service still works during rollout.

This is a staging file only. Once the CNN is validated in deployment, this file
can replace ``model.py`` and the old file can be removed.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np

from . import features as F
from .schemas import Alternative, Prediction

MODEL_VERSION = os.getenv("MODEL_VERSION", "cnn-deploy-v0")

CLASSES = [
    "Nominal operation",
    "Phase A disconnection",
    "Phase B disconnection",
    "Phase C disconnection",
    "Grid unbalance",
    "Harmonic distortion",
    "DC offset / bus abnormality",
    "Overcurrent / short circuit",
]

NOMINAL_RMS = 1500.0  # A, from the dataset's healthy records

_MODEL = None
_MODEL_PATH = os.getenv("MODEL_DEPLOY_PATH")
_SCALE_PATH = os.getenv("MODEL_SCALE_PATH")


def _rule_classify(cycle: np.ndarray) -> Prediction:
    """Keep the current stand-in logic as the fallback path."""
    r = F.rms(cycle)
    unb = F.unbalance(r)
    thd = F.distortion(cycle)
    dco = F.dc_offset(cycle)
    peak = np.max(np.abs(cycle))

    scores = {c: 0.02 for c in CLASSES}

    dead = r < 0.05 * NOMINAL_RMS
    if dead.sum() == 1:
        scores[f"Phase {'ABC'[int(np.argmax(dead))]} disconnection"] = 0.96
    elif peak > 2.5 * NOMINAL_RMS * np.sqrt(2):
        scores["Overcurrent / short circuit"] = 0.90
    elif dco > 0.25:
        scores["DC offset / bus abnormality"] = 0.85
    elif thd > 0.15:
        scores["Harmonic distortion"] = min(0.98, 0.70 + thd)
    elif unb > 0.12:
        scores["Grid unbalance"] = min(0.95, 0.60 + unb)
    else:
        scores["Nominal operation"] = max(0.55, 0.97 - 2 * unb - 2 * thd)

    total = sum(scores.values())
    probs = {k: v / total for k, v in scores.items()}
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top, p = ranked[0]
    return Prediction(
        label=top,
        healthy=(top == "Nominal operation"),
        confidence=round(float(p), 4),
        alternatives=[Alternative(label=k, probability=round(float(v), 4)) for k, v in ranked[1:3]],
    )


def _load_deploy_model():
    """Lazy-load the real model if configured.

    Expected env vars:
      - MODEL_DEPLOY_PATH: path to .keras/.h5/.onnx model artifact
      - MODEL_SCALE_PATH: path to preprocessing scale file (optional)
    """
    global _MODEL
    if _MODEL is not None:
        return _MODEL

    if not _MODEL_PATH:
        return None

    try:
        from tensorflow import keras  # type: ignore
    except Exception:
        return None

    try:
        _MODEL = keras.models.load_model(_MODEL_PATH, compile=False)
    except Exception:
        return None
    return _MODEL


def _prepare_cycle(cycle: np.ndarray) -> np.ndarray:
    """Normalize a single cycle to the expected model input shape."""
    arr = np.asarray(cycle, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(20, 3)
    if arr.shape[-1] != 3:
        arr = arr.reshape(-1, 3)
    if arr.shape[0] != 20:
        arr = arr[:20, :]
    return arr[np.newaxis, ...]


def _model_predict(cycle: np.ndarray) -> Prediction:
    """CNN-backed prediction adapter.

    This keeps the same result schema even if the underlying model produces a
    different raw output structure. If the model output is not compatible, it
    falls back to rules so the deployment remains stable.
    """
    model = _load_deploy_model()
    if model is None:
        return _rule_classify(cycle)

    try:
        x = _prepare_cycle(cycle)
        if _SCALE_PATH:
            scale = np.load(_SCALE_PATH)
            if isinstance(scale, (int, float)):
                x = x / scale
            else:
                x = x / np.asarray(scale, dtype=np.float32)

        raw = model.predict(x, verbose=0)
        probs = np.asarray(raw).reshape(-1)
        if probs.size != len(CLASSES):
            return _rule_classify(cycle)
        probs = probs.astype(float)
        probs = np.clip(probs, 0, None)
        total = float(probs.sum())
        if total <= 0:
            return _rule_classify(cycle)
        probs = probs / total

        ranked = sorted(zip(CLASSES, probs.tolist()), key=lambda kv: kv[1], reverse=True)
        top_label, top_prob = ranked[0]
        return Prediction(
            label=top_label,
            healthy=(top_label == "Nominal operation"),
            confidence=round(float(top_prob), 4),
            alternatives=[
                Alternative(label=k, probability=round(float(v), 4)) for k, v in ranked[1:3]
            ],
        )
    except Exception:
        return _rule_classify(cycle)


def classify(cycle: np.ndarray) -> Prediction:
    """Public classifier used by the backend contract.

    Keep this signature exactly as the current code expects.
    """
    return _model_predict(cycle)


def in_distribution(episode: np.ndarray) -> bool:
    """Crude OOD screen: kept aligned with the original contract."""
    peak = float(np.max(np.abs(episode)))
    return 0.05 * NOMINAL_RMS <= peak <= 20 * NOMINAL_RMS


__all__ = ["MODEL_VERSION", "CLASSES", "classify", "in_distribution"]
