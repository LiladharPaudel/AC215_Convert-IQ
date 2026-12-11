"""Tests that inference.py and fault_mapping.py reject bad input with a clear error.

Each case feeds one kind of wrong input and checks the ValueError message, so a
broken upload, model file or mapping file fails loudly instead of giving a wrong answer.
"""
import json

import numpy as np
import pytest

from fault_mapping import aggregate_probs, load_mapping
from inference import (
    asinh_scale,
    calibrated_softmax,
    normalize_waveform,
    predict_context,
)

SCALE = np.ones(3)
GOOD_WAVEFORM = np.ones((20, 3))


class FakeLogitsModel:
    """Returns fixed logits instead of running the CNN."""

    def __init__(self, logits):
        self.logits = np.asarray(logits, dtype=np.float64)

    def predict(self, x, verbose=0):
        return self.logits


@pytest.mark.parametrize("x, message", [
    (np.ones((1, 10, 3)), "Expected batch shape"),
    (np.full((1, 20, 3), np.nan), "NaN/Inf"),
])
def test_asinh_scale_rejects_bad_batches(x, message):
    with pytest.raises(ValueError, match=message):
        asinh_scale(x, SCALE)


@pytest.mark.parametrize("payload, message", [
    ({"waveform": np.ones((10, 3)).tolist()}, "'waveform' must have shape"),
    ({"mea_value": [1.0] * 59}, "'mea_value' must contain 60 values"),
    ({"values": [1.0] * 60}, "must contain 'waveform' or 'mea_value'"),
])
def test_normalize_waveform_rejects_bad_payloads(payload, message):
    with pytest.raises(ValueError, match=message):
        normalize_waveform(payload)


@pytest.mark.parametrize("logits, temperature, message", [
    (np.zeros(47), 1.0, r"shape \(48,\)"),
    (np.zeros(48), 0.0, "Temperature must be positive"),
    (np.zeros(48), float("inf"), "Temperature must be positive"),
])
def test_calibrated_softmax_rejects_bad_logits_or_temperature(logits, temperature, message):
    with pytest.raises(ValueError, match=message):
        calibrated_softmax(logits, temperature)


def test_predict_context_uses_the_default_mapping():
    model = FakeLogitsModel(np.zeros((1, 48)))
    result = predict_context(None, SCALE, GOOD_WAVEFORM, logits_model=model)
    assert len(result["product_output"]["product_predictions"]) == 8


def test_predict_context_rejects_a_wrong_waveform_shape():
    model = FakeLogitsModel(np.zeros((1, 48)))
    with pytest.raises(ValueError, match="Expected waveform shape"):
        predict_context(None, SCALE, np.ones((19, 3)), logits_model=model)


def test_predict_context_rejects_a_wrong_model_output():
    model = FakeLogitsModel(np.zeros((1, 47)))
    with pytest.raises(ValueError, match="Expected logits model output shape"):
        predict_context(None, SCALE, GOOD_WAVEFORM, logits_model=model)


def _write_mapping(tmp_path, change):
    mapping = load_mapping()
    change(mapping)
    path = tmp_path / "mapping.json"
    path.write_text(json.dumps(mapping))
    return path


def test_load_mapping_rejects_a_missing_fault_id(tmp_path):
    path = _write_mapping(tmp_path, lambda m: m["groups"][0]["fault_ids"].pop())
    with pytest.raises(ValueError, match="cover fault IDs 0..47"):
        load_mapping(path)


def test_load_mapping_rejects_duplicate_product_ids(tmp_path):
    path = _write_mapping(tmp_path, lambda m: m["groups"][1].update(product_id=0))
    with pytest.raises(ValueError, match="Product IDs must cover 0..7"):
        load_mapping(path)


@pytest.mark.parametrize("probs, message", [
    (np.full(47, 1 / 47), r"shape \(48,\) or \(N,48\)"),
    (np.r_[-0.5, np.full(47, 1.5 / 47)], "finite and nonnegative"),
    (np.full(48, 0.5), "must sum to 1"),
])
def test_aggregate_probs_rejects_bad_probabilities(probs, message):
    with pytest.raises(ValueError, match=message):
        aggregate_probs(probs)
