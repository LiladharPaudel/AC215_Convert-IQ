"""Startup model loader: one serving path, two backends.

    MODEL_BACKEND=rules   rule-based stand-in (app/model.py), unchanged. Default when unset,
                          so local `uvicorn` / `docker compose` behave exactly as before.
    MODEL_BACKEND=cnn     the trained 1-D CNN with Wenwen's calibrated inference:
                          asinh scaling -> original logits -> temperature -> 48 fault probabilities
                          -> 8 product categories (ml/modeling/inference.py + fault_mapping.py).

Everything is loaded once, at import of app.main. If the CNN cannot be loaded (TensorFlow missing,
artifact missing, wrong shapes) the service falls back to rules and says so: a WARNING `model_load`
event in Cloud Logging, `model_backend="rules"` and `model_version="rules-v0"` in every response.

Artifact locations (set in mlops/Dockerfile.cloudrun; the defaults point into the repo for local runs):
    MODEL_PATH        ml/data/processed/final_cnn_k5_alpha040.keras   (DVC)
    SCALE_PATH        ml/data/processed/channel_scale.npy             (DVC)
    TEMPERATURE_PATH  ml/results/ms3/calibration_logits/temperature.json
    MAPPING_PATH      ml/modeling/fault_mapping.json
    OOD_THRESHOLD_PATH  ood_threshold.json next to MODEL_PATH (optional; made by ml/ms4/fit_ood_threshold.py)

OOD check (CNN only): an energy score per cycle is compared with the threshold. The threshold is
used only when its model_md5 matches the loaded model file; otherwise the check is off (`ood` is
None in responses) and a WARNING `ood_load` event says why. Predictions are never affected.
Wenwen's modules are imported from PYTHONPATH (/srv/ml_modeling in the image) or, locally,
from ml/modeling in the repo. They are used as they are; nothing here re-implements them.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import model as rules
from .observability import log_event
from .schemas import Alternative, OodInfo, Prediction

REPO_ROOT = Path(__file__).resolve().parents[2]
ML_MODELING_DIR = REPO_ROOT / "ml" / "modeling"

RULES_HEALTHY_LABEL = "Nominal operation"
RULES_TAXONOMY = "rules-v0"


class RulesBackend:
    name = "rules"
    kind = "rule-based stand-in"
    taxonomy = RULES_TAXONOMY
    healthy_label = RULES_HEALTHY_LABEL
    classes = rules.CLASSES
    note = ("Threshold rules on RMS, unbalance, distortion and DC offset. "
            "Fallback for the calibrated 1-D CNN (MODEL_BACKEND=cnn).")

    def __init__(self, version: str | None = None):
        self.version = version or rules.MODEL_VERSION

    def predict_episode(self, episode: np.ndarray) -> list[tuple[Prediction, int | None]]:
        return [(rules.classify(cyc), None) for cyc in episode]

    def predict_with_ood(self, episode: np.ndarray):
        """Rules have no logits, so there is no energy score: ood is None."""
        return self.predict_episode(episode), None


def _import_wenwen():
    """Import ml/modeling/inference.py and fault_mapping.py without copying them."""
    try:
        import fault_mapping  # noqa: F401
        import inference  # noqa: F401
    except ImportError:
        if ML_MODELING_DIR.is_dir() and str(ML_MODELING_DIR) not in sys.path:
            sys.path.insert(0, str(ML_MODELING_DIR))
        import fault_mapping  # noqa: F401
        import inference  # noqa: F401
    return inference, fault_mapping


def episode_to_cycles(episode: np.ndarray) -> np.ndarray:
    """(n, 60) phase-major [A0..A19, B0..B19, C0..C19] -> (n, 20, 3), as in ml/src/preprocess.py
    and Wenwen's normalize_waveform (mea_value.reshape(3, 20).T)."""
    ep = np.asarray(episode, dtype=np.float32)
    if ep.ndim != 2 or ep.shape[1] != 60:
        raise ValueError(f"Expected episode shape (n, 60), got {ep.shape}")
    return ep.reshape(-1, 3, 20).transpose(0, 2, 1)


class CnnBackend:
    name = "cnn"
    kind = "1-D CNN, temperature-calibrated, 48 faults -> 8 product categories"

    def __init__(self, logits_model, channel_scale, temperature: float, mapping: dict,
                 version: str | None = None, ood_threshold: dict | None = None):
        self._inf, self._fm = _import_wenwen()
        self.logits_model = logits_model
        self.channel_scale = np.asarray(channel_scale, dtype=np.float64)
        self.temperature = float(temperature)
        self.mapping = mapping
        self.groups = sorted(mapping["groups"], key=lambda g: g["product_id"])
        self.taxonomy = mapping["taxonomy"]
        self.classes = [g["label"] for g in self.groups]
        healthy = [g for g in self.groups if g["key"] == "healthy"]
        if len(healthy) != 1:
            raise ValueError("fault_mapping.json must have exactly one group with key 'healthy'")
        self.healthy_label = healthy[0]["label"]
        self.version = version or f"cnn-k5-a040-T{self.temperature:.4f}"
        self.ood_threshold = ood_threshold  # dict from ood_threshold.json, or None (check off)
        self.note = (f"Calibrated with temperature T={self.temperature:.4f} (fit on validation). Category "
                     "probabilities are sums of calibrated 48-way probabilities; the 8-way calibration "
                     "itself has not been evaluated separately.")

    @classmethod
    def from_env(cls) -> "CnnBackend":
        inf, fm = _import_wenwen()
        model_path = os.getenv("MODEL_PATH", str(REPO_ROOT / "ml/data/processed/final_cnn_k5_alpha040.keras"))
        scale_path = os.getenv("SCALE_PATH", str(REPO_ROOT / "ml/data/processed/channel_scale.npy"))
        temp_path = os.getenv("TEMPERATURE_PATH",
                              str(REPO_ROOT / "ml/results/ms3/calibration_logits/temperature.json"))
        map_path = os.getenv("MAPPING_PATH", str(ML_MODELING_DIR / "fault_mapping.json"))
        ood_path = os.getenv("OOD_THRESHOLD_PATH", str(Path(model_path).with_name("ood_threshold.json")))
        for p in (model_path, scale_path, temp_path, map_path):
            if not Path(p).is_file():
                raise FileNotFoundError(p)
        from tensorflow import keras

        model = keras.models.load_model(model_path, compile=False)
        version = os.getenv("MODEL_VERSION")
        if not version or version.startswith("rules"):
            version = None
        temperature = inf.load_temperature(temp_path)
        backend = cls(
            logits_model=inf.get_logits_model(model),
            channel_scale=np.load(scale_path),
            temperature=temperature,
            mapping=fm.load_mapping(map_path),
            version=version,
            ood_threshold=load_ood_threshold(ood_path, model_path, temperature),
        )
        backend.predict_episode(np.zeros((1, 60), dtype=np.float32) + 1.0)  # warm up the graph once
        return backend

    def predict_episode(self, episode: np.ndarray) -> list[tuple[Prediction, int | None]]:
        """All cycles in one forward pass; per cycle exactly Wenwen's predict_context math."""
        return self._predictions(self._logits(episode))

    def predict_with_ood(self, episode: np.ndarray) -> tuple[list[tuple[Prediction, int | None]], OodInfo | None]:
        """Same single forward pass, plus the energy-score OOD check on the same logits."""
        logits = self._logits(episode)
        return self._predictions(logits), self._ood(logits)

    def _logits(self, episode: np.ndarray) -> np.ndarray:
        x = self._inf.asinh_scale(episode_to_cycles(episode), self.channel_scale)
        logits = np.asarray(self.logits_model.predict(x, verbose=0, batch_size=1024), dtype=np.float64)
        if logits.shape != (len(x), 48):
            raise ValueError(f"Expected logits shape ({len(x)}, 48), got {logits.shape}")
        return logits

    def _ood(self, logits: np.ndarray) -> OodInfo | None:
        if self.ood_threshold is None:
            return None
        threshold = float(self.ood_threshold["threshold"])
        min_fraction = float(self.ood_threshold["episode_min_fraction"])
        energy = self._inf.energy_score(logits, self.temperature)
        fraction = float(np.mean(energy > threshold))
        return OodInfo(threshold=threshold, flagged_fraction=round(fraction, 4),
                       flagged=fraction > min_fraction, episode_min_fraction=min_fraction)

    def _predictions(self, logits: np.ndarray) -> list[tuple[Prediction, int | None]]:
        out = []
        for z in logits:
            prob = self._inf.calibrated_softmax(z, self.temperature)
            grouped = self._fm.aggregate_probs(prob, mapping=self.mapping)
            order = np.argsort(-grouped, kind="stable")
            top = self.groups[int(order[0])]
            out.append((
                Prediction(
                    label=top["label"],
                    healthy=(top["key"] == "healthy"),
                    confidence=round(float(grouped[order[0]]), 4),
                    alternatives=[Alternative(label=self.groups[int(g)]["label"],
                                              probability=round(float(grouped[g]), 4))
                                  for g in order[1:3]],
                ),
                int(np.argmax(prob)),
            ))
        return out


def _md5(path: str | Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_ood_threshold(path: str | Path, model_path: str | Path, temperature: float) -> dict | None:
    """Read ood_threshold.json; None (check off) if missing, invalid or made for another model."""
    if not Path(path).is_file():
        log_event("ood_load", level=logging.WARNING, enabled=False, reason=f"no threshold file: {path}")
        return None
    try:
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        threshold = float(cfg["threshold"])
        min_fraction = float(cfg["episode_min_fraction"])
        if not np.isfinite(threshold) or not 0 <= min_fraction < 1:
            raise ValueError("threshold must be finite and episode_min_fraction in [0, 1)")
        if cfg.get("method") != "energy":
            raise ValueError(f"unknown method {cfg.get('method')!r}")
        fitted_temperature = cfg.get("temperature")
        if type(fitted_temperature) not in (int, float) or fitted_temperature != temperature:
            raise ValueError("threshold temperature does not match the serving temperature")
        if cfg.get("model_md5") != _md5(model_path):
            raise ValueError("model_md5 does not match the loaded model file")
    except Exception as e:  # never stop the API over the OOD check
        log_event("ood_load", level=logging.WARNING, enabled=False, reason=f"{type(e).__name__}: {e}")
        return None
    log_event("ood_load", enabled=True, threshold=threshold, episode_min_fraction=min_fraction,
              percentile=cfg.get("percentile"), temperature=temperature)
    return cfg


def load_backend():
    """Pick the backend once at startup. Never raises: the API always comes up."""
    requested = os.getenv("MODEL_BACKEND", "rules").strip().lower() or "rules"
    t0 = time.perf_counter()
    if requested not in ("cnn", "rules"):
        log_event("model_load", level=logging.WARNING, requested=requested, backend="rules",
                  fallback=True, error="MODEL_BACKEND must be 'cnn' or 'rules'")
        return RulesBackend(version="rules-v0")
    if requested == "rules":
        backend = RulesBackend()
        log_event("model_load", requested="rules", backend="rules", fallback=False,
                  model_version=backend.version)
        return backend
    try:
        backend = CnnBackend.from_env()
    except Exception as e:  # TF missing, artifact missing, shape mismatch ...
        log_event("model_load", level=logging.WARNING, requested="cnn", backend="rules", fallback=True,
                  error=f"{type(e).__name__}: {e}", load_ms=round((time.perf_counter() - t0) * 1000, 1))
        return RulesBackend(version="rules-v0")
    log_event("model_load", requested="cnn", backend="cnn", fallback=False, model_version=backend.version,
              temperature=backend.temperature, taxonomy=backend.taxonomy,
              load_ms=round((time.perf_counter() - t0) * 1000, 1))
    return backend
