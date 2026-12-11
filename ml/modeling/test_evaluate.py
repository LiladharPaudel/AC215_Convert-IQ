"""Tests for the metric helpers in evaluate.py (pure numpy and scikit-learn).

main() needs TensorFlow and the trained model, so it is not run here.
"""
import numpy as np
import pytest

from evaluate import asinh_scale, ece, metrics, softmax


def test_asinh_scale_divides_each_channel_by_its_scale():
    x = np.ones((2, 20, 3)) * np.array([1.0, 2.0, 4.0])
    scale = np.array([1.0, 2.0, 4.0])
    out = asinh_scale(x, scale)
    assert out.shape == (2, 20, 3)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, np.arcsinh(1.0), rtol=1e-6)


def test_softmax_rows_sum_to_one_and_survive_large_values():
    z = np.array([[1.0, 2.0, 3.0], [1000.0, 1000.0, 1000.0]])
    p = softmax(z)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    np.testing.assert_allclose(p[1], 1 / 3)
    np.testing.assert_allclose(softmax(z + 50), p)  # shifting all logits changes nothing


def test_ece_is_zero_when_confident_and_correct():
    prob = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert ece(prob, np.array([0, 1])) == pytest.approx(0.0)


def test_ece_measures_overconfidence():
    prob = np.array([[0.9, 0.1]] * 4)  # 90% sure of class 0 ...
    y = np.array([1, 1, 1, 1])  # ... and always wrong
    assert ece(prob, y) == pytest.approx(0.9)


def test_metrics_for_perfect_predictions():
    y = np.array([0, 1, 2, 1])
    prob = np.eye(3)[y]
    result = metrics(prob, y)
    assert set(result) == {"accuracy", "balanced_accuracy", "macro_f1",
                           "weighted_f1", "nll", "ece_15"}
    assert result["accuracy"] == result["balanced_accuracy"] == result["macro_f1"] == 1.0
    assert result["nll"] == pytest.approx(0.0, abs=1e-9)
    assert result["ece_15"] == pytest.approx(0.0)


def test_metrics_for_half_wrong_predictions():
    y = np.array([0, 0, 1, 1])
    prob = np.array([[0.8, 0.2], [0.8, 0.2], [0.8, 0.2], [0.2, 0.8]])
    result = metrics(prob, y)
    assert result["accuracy"] == pytest.approx(0.75)
    assert result["nll"] == pytest.approx(-(3 * np.log(0.8) + np.log(0.2)) / 4)
