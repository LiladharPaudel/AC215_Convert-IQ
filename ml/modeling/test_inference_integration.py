"""Run from ml/modeling: python -m pytest test_fault_mapping.py test_inference_integration.py -q"""
import json

import numpy as np
import pytest

from fault_mapping import aggregate_probs, load_mapping
from inference import (
    asinh_scale,
    calibrated_softmax,
    load_temperature,
    normalize_waveform,
    predict_context,
)


class FakeLogitsModel:
    def __init__(self, z):
        self.z = np.asarray(z, dtype=np.float64)
    def predict(self, x, verbose=0):
        assert x.shape == (1, 20, 3)
        return self.z[None, :]


def test_probability_aggregation_and_confidence():
    z = np.full(48, -4.0)
    z[1] = 2.0
    z[2] = 1.5
    x = np.ones((20, 3), dtype=np.float32)
    mapping = load_mapping()
    out = predict_context(None, np.array([4., 5., 6.]), x,
                          temperature=1.1395, mapping=mapping, logits_model=FakeLogitsModel(z))
    p = calibrated_softmax(z, 1.1395)
    groups = aggregate_probs(p, mapping)
    assert out["model_output"]["top_predictions"][0]["fault_id"] == 1
    assert out["model_output"]["top1_confidence"] == pytest.approx(p[1])
    assert out["product_output"]["top_product"]["product_id"] == 1
    assert out["product_output"]["top_product"]["probability"] == pytest.approx(groups[1])
    assert sum(g["probability"] for g in out["product_output"]["product_predictions"]) == pytest.approx(1.)
    assert out["model_output"]["temperature"] == pytest.approx(1.1395)
    assert out["uncertainty"]["thresholds_validated_after_calibration"] is False


def test_temperature_changes_confidence_not_class():
    z = np.linspace(-3, 3, 48)
    before, after = calibrated_softmax(z, 1), calibrated_softmax(z, 1.1395)
    assert before.argmax() == after.argmax()
    assert after.max() < before.max()


def test_input_formats_and_scale():
    a = np.arange(60, dtype=np.float32)
    x = normalize_waveform({"mea_value": a.tolist()})
    assert x.shape == (20, 3)
    np.testing.assert_allclose(x[:, 0], a[:20])
    np.testing.assert_allclose(x[:, 1], a[20:40])
    np.testing.assert_allclose(x[:, 2], a[40:])
    assert asinh_scale(x[None], np.ones(3)).shape == (1, 20, 3)
    with pytest.raises(ValueError):
        normalize_waveform({"waveform": [[float('nan')]*3]*20})
    with pytest.raises(ValueError):
        asinh_scale(x[None], np.array([1, 0, 1]))


def test_temperature_file_validation(tmp_path):
    p = tmp_path / "temperature.json"
    p.write_text(json.dumps({"temperature": 1.1395}))
    assert load_temperature(p) == pytest.approx(1.1395)
    p.write_text(json.dumps({"temperature": -1}))
    with pytest.raises(ValueError):
        load_temperature(p)


def test_one_hot_48_to_8():
    mapping = load_mapping()
    for k in range(48):
        p = np.eye(48)[k]
        grouped = aggregate_probs(p, mapping)
        assert grouped.sum() == pytest.approx(1.0)
        assert np.count_nonzero(grouped) == 1
