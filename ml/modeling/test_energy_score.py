"""Tests for the OOD energy score in inference.py (no TensorFlow needed)."""
import numpy as np
import pytest

from inference import energy_score


def test_matches_direct_formula_for_one_cycle():
    z = np.linspace(-3.0, 4.0, 48)
    t = 1.25
    expected = -t * np.log(np.sum(np.exp(z / t)))
    assert energy_score(z, t) == pytest.approx(expected)


def test_batch_gives_one_score_per_cycle():
    z = np.vstack([np.zeros(48), np.full(48, 2.0)])
    out = energy_score(z, 1.0)
    assert out.shape == (2,)
    assert out[0] == pytest.approx(-np.log(48))
    assert out[1] == pytest.approx(-(2.0 + np.log(48)))


def test_confident_logits_score_lower_than_flat_logits():
    flat = np.zeros(48)
    confident = np.zeros(48)
    confident[7] = 15.0
    assert energy_score(confident, 1.0) < energy_score(flat, 1.0)


def test_large_logits_do_not_overflow():
    z = np.full(48, 1000.0)
    assert np.isfinite(energy_score(z, 1.0))


@pytest.mark.parametrize("bad", [np.zeros(47), np.zeros((2, 47)), np.zeros((1, 1, 48)),
                                 np.r_[np.zeros(47), np.nan]])
def test_rejects_bad_logits(bad):
    with pytest.raises(ValueError, match="logits"):
        energy_score(bad, 1.0)


@pytest.mark.parametrize("t", [0.0, -1.0, np.inf])
def test_rejects_bad_temperature(t):
    with pytest.raises(ValueError, match="Temperature"):
        energy_score(np.zeros(48), t)
