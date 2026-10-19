"""Stage 2: train and evaluate the fault classifier.

Reads the tensors produced by src.preprocess, trains the classical baselines and the
final 1D CNN selected in the notebook (kernel_size=5, class-weight exponent alpha=0.40),
evaluates on the held-out test set, and writes one experiment folder:

    experiments/<run_name>/
        train.log           full log of the run
        config.json         every hyperparameter used
        history.csv         per-epoch loss / accuracy / val_macro_f1
        metrics.json        val + test metrics for every model trained
        test_report.csv     per-class precision / recall / F1 on test
        model.keras         final CNN with best validation macro-F1 weights

Macro-F1 on the validation set is the selection metric (healthy class is ~71% of rows).

    python -m src.train                                  # full run (CPU: ~1h for 70 epochs)
    python -m src.train --epochs 3 --limit 20000 --skip-rf   # smoke test, a few minutes
    python -m src.train --kernel-size 7 --alpha 0.45 --run-name k7_a045
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_class_weight

from .common import EXPERIMENTS_DIR, NUM_CLASSES, PROCESSED_DIR, RANDOM_STATE, get_logger


# ----------------------------------------------------------------------------- data
def load_split(name, limit=0):
    X = np.load(PROCESSED_DIR / f"X_{name}.npy")
    y = np.load(PROCESSED_DIR / f"y_{name}.npy")
    if limit:
        X, y = X[:limit], y[:limit]
    return X, y


def asinh_scale(X, scale):
    return np.arcsinh(X / scale.reshape(1, 1, 3)).astype(np.float32)


def metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "healthy_recall": float(np.mean(y_pred[y_true == 0] == 0)) if (y_true == 0).any() else None,
    }


# ----------------------------------------------------------------------------- model
def make_class_weight(y_train, alpha):
    """Tempered balanced weights: w_c = balanced_c ** alpha, renormalised to mean 1."""
    classes = np.arange(NUM_CLASSES)
    counts = np.bincount(y_train, minlength=NUM_CLASSES)
    present = classes[counts > 0]
    w = np.ones(NUM_CLASSES)
    w[present] = compute_class_weight("balanced", classes=present, y=y_train) ** alpha
    w = w / ((counts * w).sum() / counts.sum())
    return {int(c): float(v) for c, v in zip(classes, w)}


def build_cnn(kernel_size, dropout=0.3, dense_units=64):
    from tensorflow import keras
    from tensorflow.keras import layers

    return keras.Sequential([
        layers.Input(shape=(20, 3)),
        layers.Conv1D(32, kernel_size, padding="same", activation="relu"),
        layers.Conv1D(64, kernel_size, padding="same", activation="relu"),
        layers.Conv1D(128, kernel_size, padding="same", activation="relu"),
        layers.Flatten(),
        layers.Dense(dense_units, activation="relu"),
        layers.Dropout(dropout),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ])


class ValMacroF1(object):
    """Keras callback: compute macro-F1 on the full validation set each epoch, keep best weights."""

    def __new__(cls, X_val, y_val, batch_size, log):
        from tensorflow import keras

        class _CB(keras.callbacks.Callback):
            def __init__(self):
                super().__init__()
                self.best_f1, self.best_epoch, self.best_weights, self.history = -np.inf, None, None, []

            def on_epoch_end(self, epoch, logs=None):
                pred = np.argmax(self.model.predict(X_val, batch_size=batch_size, verbose=0), axis=1)
                f1 = f1_score(y_val, pred, average="macro", zero_division=0)
                self.history.append(f1)
                if logs is not None:
                    logs["val_macro_f1"] = f1
                log.info("epoch %3d  loss=%.4f  val_loss=%.4f  val_macro_f1=%.4f",
                         epoch + 1, logs.get("loss", float("nan")), logs.get("val_loss", float("nan")), f1)
                if f1 > self.best_f1:
                    self.best_f1, self.best_epoch, self.best_weights = f1, epoch + 1, self.model.get_weights()

            def on_train_end(self, logs=None):
                if self.best_weights is not None:
                    self.model.set_weights(self.best_weights)
                log.info("restored best weights: epoch %s, val_macro_f1=%.4f", self.best_epoch, self.best_f1)

        return _CB()


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--kernel-size", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.40, help="class-weight tempering exponent")
    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="use only the first N rows of each split (smoke test)")
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--skip-rf", action="store_true", help="skip the (slow) random forest baseline")
    a = ap.parse_args()

    run_name = a.run_name or f"cnn_k{a.kernel_size}_a{a.alpha:.2f}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = EXPERIMENTS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log = get_logger("train", run_dir)
    log.info("run=%s config=%s", run_name, vars(a))
    (run_dir / "config.json").write_text(json.dumps({**vars(a), "run_name": run_name, "random_state": RANDOM_STATE}, indent=2))

    X_train, y_train = load_split("train", a.limit)
    X_val, y_val = load_split("val", a.limit)
    X_test, y_test = load_split("test", a.limit)
    scale = np.load(PROCESSED_DIR / "channel_scale.npy")
    log.info("train=%s val=%s test=%s  channel_scale=%s", X_train.shape, X_val.shape, X_test.shape, np.round(scale, 1).tolist())

    results = {}

    # ---- classical baselines on the flattened 60-feature vector
    if not a.skip_baselines:
        flat = lambda X: X.reshape(len(X), -1)
        models = [("dummy_most_frequent", DummyClassifier(strategy="most_frequent")),
                  ("decision_tree", DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight="balanced"))]
        if not a.skip_rf:
            models.append(("random_forest", RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                                                    random_state=RANDOM_STATE, n_jobs=-1)))
        for name, m in models:
            t0 = time.time()
            m.fit(flat(X_train), y_train)
            results[name] = {"val": metrics(y_val, m.predict(flat(X_val))),
                             "test": metrics(y_test, m.predict(flat(X_test))), "fit_seconds": round(time.time() - t0, 1)}
            log.info("%-20s val macro_f1=%.4f  test macro_f1=%.4f  (%.0fs)", name,
                     results[name]["val"]["macro_f1"], results[name]["test"]["macro_f1"], results[name]["fit_seconds"])

    # ---- final 1D CNN
    import tensorflow as tf
    from tensorflow import keras

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    log.info("tensorflow %s, devices=%s", tf.__version__, [d.device_type for d in tf.config.list_physical_devices()])

    Xtr, Xva, Xte = (asinh_scale(X, scale) for X in (X_train, X_val, X_test))
    model = build_cnn(a.kernel_size)
    model.compile(optimizer=keras.optimizers.Adam(a.lr), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    log.info("cnn params=%d kernel_size=%d alpha=%.2f", model.count_params(), a.kernel_size, a.alpha)

    f1_cb = ValMacroF1(Xva, y_val, 512, log)
    callbacks = [f1_cb,
                 keras.callbacks.EarlyStopping(monitor="val_macro_f1", mode="max", patience=a.patience, restore_best_weights=False),
                 keras.callbacks.ReduceLROnPlateau(monitor="val_macro_f1", mode="max", factor=0.5, patience=3, min_lr=1e-6)]
    t0 = time.time()
    hist = model.fit(Xtr, y_train, validation_data=(Xva, y_val), epochs=a.epochs, batch_size=a.batch_size,
                     class_weight=make_class_weight(y_train, a.alpha), callbacks=callbacks, verbose=0)
    train_seconds = round(time.time() - t0, 1)

    hdf = pd.DataFrame(hist.history)
    hdf["val_macro_f1"] = f1_cb.history
    hdf.index.name = "epoch"
    hdf.to_csv(run_dir / "history.csv")

    val_pred = np.argmax(model.predict(Xva, batch_size=512, verbose=0), axis=1)
    test_pred = np.argmax(model.predict(Xte, batch_size=512, verbose=0), axis=1)
    results["cnn"] = {"val": metrics(y_val, val_pred), "test": metrics(y_test, test_pred),
                      "best_epoch": f1_cb.best_epoch, "epochs_run": len(hdf), "params": int(model.count_params()),
                      "train_seconds": train_seconds}
    log.info("cnn  val macro_f1=%.4f  test macro_f1=%.4f  test balanced_acc=%.4f  (%.0fs, %d epochs)",
             results["cnn"]["val"]["macro_f1"], results["cnn"]["test"]["macro_f1"],
             results["cnn"]["test"]["balanced_accuracy"], train_seconds, len(hdf))

    pd.DataFrame(classification_report(y_test, test_pred, output_dict=True, zero_division=0)).T.to_csv(run_dir / "test_report.csv")
    model.save(run_dir / "model.keras")
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2))
    log.info("wrote %s", run_dir)


if __name__ == "__main__":
    main()
