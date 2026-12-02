"""Tests for the helpers in train_final_cnn: input scaling, class weights, model layout, best-epoch callback.

train_final_cnn imports TensorFlow, which the ML CI job does not install. A small fake
`tensorflow` module stands in for it, so these tests check our own code, not Keras.
main() trains the real CNN and is not run here.
"""
import importlib
import sys
import types

import numpy as np
import pytest


class FakeCallback:
    """Stands in for keras.callbacks.Callback: the trainer sets .model."""

    def __init__(self):
        self.model = None


def _layer(kind):
    return lambda *args, **kwargs: (kind, args, kwargs)


@pytest.fixture
def tfc(monkeypatch):
    """Import train_final_cnn with a fake tensorflow in place of the real one."""
    layers = types.SimpleNamespace(**{k: _layer(k) for k in ("Input", "Conv1D", "Flatten", "Dense", "Dropout")})
    keras = types.ModuleType("tensorflow.keras")
    keras.layers = layers
    keras.callbacks = types.SimpleNamespace(Callback=FakeCallback)
    keras.Sequential = lambda layer_list: layer_list
    tf = types.ModuleType("tensorflow")
    tf.keras = keras
    monkeypatch.setitem(sys.modules, "tensorflow", tf)
    monkeypatch.setitem(sys.modules, "tensorflow.keras", keras)
    monkeypatch.delitem(sys.modules, "train_final_cnn", raising=False)
    module = importlib.import_module("train_final_cnn")
    yield module
    sys.modules.pop("train_final_cnn", None)


def test_asinh_scale_divides_each_channel_by_its_scale(tfc):
    x = np.array([[[2.0, 4.0, 8.0]]])
    out = tfc.asinh_scale(x, np.array([2.0, 4.0, 8.0]))
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, np.arcsinh(np.ones((1, 1, 3))), rtol=1e-6)


def test_class_weights_are_all_one_for_balanced_classes(tfc):
    y = np.repeat(np.arange(tfc.NUM_CLASSES), 3)
    weights = tfc.make_class_weight(y)
    assert sorted(weights) == list(range(tfc.NUM_CLASSES))
    assert all(w == pytest.approx(1.0) for w in weights.values())


def test_rare_classes_get_larger_weights_and_mean_sample_weight_is_one(tfc):
    y = np.concatenate([np.zeros(100, dtype=int), np.arange(1, tfc.NUM_CLASSES)])
    weights = tfc.make_class_weight(y, alpha=0.40)
    assert weights[1] > weights[0]
    per_sample = np.array([weights[c] for c in y])
    assert per_sample.mean() == pytest.approx(1.0)


def test_alpha_zero_means_no_reweighting(tfc):
    y = np.concatenate([np.zeros(100, dtype=int), np.arange(1, tfc.NUM_CLASSES)])
    assert all(w == pytest.approx(1.0) for w in tfc.make_class_weight(y, alpha=0.0).values())


def test_larger_alpha_reweights_more_strongly(tfc):
    y = np.concatenate([np.zeros(100, dtype=int), np.arange(1, tfc.NUM_CLASSES)])
    ratio = [tfc.make_class_weight(y, alpha=a)[1] / tfc.make_class_weight(y, alpha=a)[0] for a in (0.4, 1.0)]
    assert ratio[1] > ratio[0] > 1


def test_final_cnn_layout(tfc):
    model = tfc.build_final_cnn()
    kinds = [kind for kind, _, _ in model]
    assert kinds == ["Input", "Conv1D", "Conv1D", "Conv1D", "Flatten", "Dense", "Dropout", "Dense"]
    assert model[0][2]["shape"] == (20, 3)
    assert [k["filters"] for kind, _, k in model if kind == "Conv1D"] == [32, 64, 128]
    assert all(k["kernel_size"] == 5 for kind, _, k in model if kind == "Conv1D")
    assert model[-1][1] == (tfc.NUM_CLASSES,) and model[-1][2]["activation"] == "softmax"



class FakeModel:
    """Returns fixed probabilities and keeps the weights it was given."""

    def __init__(self, prob):
        self.prob, self.weights = prob, "initial"

    def predict(self, x, batch_size, verbose):
        return self.prob

    def get_weights(self):
        return self.weights

    def set_weights(self, weights):
        self.weights = weights


class FakeRun:
    """Stands in for a W&B run and records what is logged."""

    def __init__(self):
        self.logged = []

    def log(self, data):
        self.logged.append(data)


def test_callback_keeps_the_best_epoch_and_logs_to_wandb(tfc):
    y_val = np.array([0, 1, 1, 0])
    good = np.eye(2)[y_val]           # every prediction right: macro-F1 1.0
    bad = np.eye(2)[1 - y_val]        # every prediction wrong: macro-F1 0.0
    run = FakeRun()
    cb = tfc.ValMacroF1Callback(np.zeros((4, 20, 3)), y_val, wandb_run=run)

    cb.model = FakeModel(good)
    cb.model.weights = "epoch-1 weights"
    logs = {"loss": 0.5, "val_loss": 0.6}
    cb.on_epoch_end(0, logs)
    cb.model.prob, cb.model.weights = bad, "epoch-2 weights"
    cb.on_epoch_end(1, {"loss": 0.4})

    assert logs["val_macro_f1"] == pytest.approx(1.0)
    assert (cb.best_epoch, cb.best_f1) == (1, pytest.approx(1.0))
    assert run.logged[0] == {"epoch": 1, "val_macro_f1": 1.0, "loss": 0.5, "val_loss": 0.6}
    assert run.logged[1]["epoch"] == 2 and run.logged[1]["val_macro_f1"] == 0.0

    cb.on_train_end()
    assert cb.model.weights == "epoch-1 weights"


def test_callback_works_without_wandb_or_logs(tfc):
    y_val = np.array([0, 1])
    cb = tfc.ValMacroF1Callback(np.zeros((2, 20, 3)), y_val)
    cb.model = FakeModel(np.eye(2)[y_val])
    cb.on_epoch_end(0)
    assert cb.best_epoch == 1


def test_train_end_without_any_epoch_keeps_weights(tfc):
    cb = tfc.ValMacroF1Callback(np.zeros((1, 20, 3)), np.array([0]))
    cb.model = FakeModel(None)
    cb.on_train_end()
    assert cb.model.weights == "initial"
