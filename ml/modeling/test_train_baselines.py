"""Tests for train_baselines: metrics for one model and the whole script on tiny data.

Uses a few random records instead of the real data set, so it runs in about a second.
"""
import json
import sys

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier

import train_baselines


class FakeRun:
    """Stands in for a W&B run and records what is logged."""

    def __init__(self):
        self.logged, self.summary_data, self.finished = [], {}, False
        self.summary = self

    def log(self, data):
        self.logged.append(data)

    def update(self, data):
        self.summary_data.update(data)

    def finish(self):
        self.finished = True


def write_tiny_dataset(folder, n_train=60, n_test=20, n_classes=3):
    """Random (records, 20 cycles, 3 channels) arrays with labels, like the real files."""
    rng = np.random.default_rng(0)
    for split, n in (("train", n_train), ("test", n_test)):
        np.save(folder / f"X_{split}.npy", rng.normal(size=(n, 20, 3)).astype(np.float32))
        np.save(folder / f"y_{split}.npy", np.arange(n) % n_classes)


def test_evaluate_model_metrics_for_constant_predictions():
    x = np.zeros((4, 60))
    y = np.array([0, 1, 0, 1])
    model = DummyClassifier(strategy="constant", constant=0).fit(x, y)
    result = train_baselines.evaluate_model("always_zero", model, x, y)
    assert result["model"] == "always_zero"
    assert result["accuracy"] == pytest.approx(0.5)
    assert result["balanced_accuracy"] == pytest.approx(0.5)
    assert 0 <= result["macro_f1"] < 0.5
    assert set(result) == {"model", "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"}


@pytest.mark.parametrize("with_wandb", [False, True])
def test_main_trains_both_baselines_and_writes_results(tmp_path, monkeypatch, with_wandb):
    write_tiny_dataset(tmp_path)
    output = tmp_path / "results" / "baseline_results.json"
    monkeypatch.setattr(sys, "argv", ["train_baselines.py", "--data-dir", str(tmp_path),
                                      "--output", str(output)])
    run = FakeRun() if with_wandb else None
    monkeypatch.setattr(train_baselines, "start_run", lambda **kwargs: run)

    train_baselines.main()

    results = json.loads(output.read_text())
    assert set(results) == {"decision_tree", "random_forest"}
    for name, metrics in results.items():
        assert metrics["model"] == name
        assert 0 <= metrics["accuracy"] <= 1
    if with_wandb:
        assert run.finished
        assert len(run.logged) == 2
        assert "random_forest/macro_f1" in run.summary_data
        assert "random_forest/model" not in run.summary_data  # only numbers are logged
