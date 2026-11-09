from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers

# W&B ADDED: Shared optional run initialization (does not change model math).
from wandb_tracking import start_run


RANDOM_STATE = 42
NUM_CLASSES = 48


def asinh_scale(x: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return np.arcsinh(
        x / scale.reshape(1, 1, 3)
    ).astype(np.float32)


def build_final_cnn() -> keras.Model:
    return keras.Sequential(
        [
            layers.Input(shape=(20, 3)),
            layers.Conv1D(
                filters=32,
                kernel_size=5,
                padding="same",
                activation="relu",
            ),
            layers.Conv1D(
                filters=64,
                kernel_size=5,
                padding="same",
                activation="relu",
            ),
            layers.Conv1D(
                filters=128,
                kernel_size=5,
                padding="same",
                activation="relu",
            ),
            layers.Flatten(),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(NUM_CLASSES, activation="softmax"),
        ]
    )


def make_class_weight(y_train: np.ndarray, alpha: float = 0.40) -> dict:
    classes = np.arange(NUM_CLASSES)

    balanced_weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train,
    )

    counts = np.bincount(
        y_train,
        minlength=NUM_CLASSES,
    )

    weights = balanced_weights ** alpha

    sample_weight_mean = (
        counts * weights
    ).sum() / counts.sum()

    weights = weights / sample_weight_mean

    return {
        int(c): float(w)
        for c, w in zip(classes, weights)
    }


class ValMacroF1Callback(keras.callbacks.Callback):
    def __init__(
        self,
        x_val: np.ndarray,
        y_val: np.ndarray,
        batch_size: int = 512,
        # W&B ADDED: Pass the active run to the existing macro-F1 callback.
        wandb_run=None,
    ):
        super().__init__()
        self.x_val = x_val
        self.y_val = y_val
        self.batch_size = batch_size
        # W&B ADDED: Retain the run for epoch-level logging.
        self.wandb_run = wandb_run
        self.best_f1 = -np.inf
        self.best_epoch = None
        self.best_weights = None

    def on_epoch_end(self, epoch, logs=None):
        prob = self.model.predict(
            self.x_val,
            batch_size=self.batch_size,
            verbose=0,
        )
        pred = np.argmax(prob, axis=1)

        macro_f1 = f1_score(
            self.y_val,
            pred,
            average="macro",
            zero_division=0,
        )

        if logs is not None:
            logs["val_macro_f1"] = macro_f1

        # W&B ADDED: Log metrics after val_macro_f1 is calculated; no training changes.
        if self.wandb_run is not None:
            values = {"epoch": epoch + 1, "val_macro_f1": float(macro_f1)}
            if logs is not None:
                for key in ("loss", "val_loss", "accuracy", "val_accuracy"):
                    if key in logs:
                        values[key] = float(logs[key])
            self.wandb_run.log(values)

        print(f" — val_macro_f1: {macro_f1:.4f}")

        if macro_f1 > self.best_f1:
            self.best_f1 = macro_f1
            self.best_epoch = epoch + 1
            self.best_weights = self.model.get_weights()

    def on_train_end(self, logs=None):
        if self.best_weights is not None:
            self.model.set_weights(self.best_weights)

        print(
            f"Restored best weights: epoch={self.best_epoch}, "
            f"val_macro_f1={self.best_f1:.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the frozen final ConverterIQ 1D CNN configuration."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("ml/data/processed"),
    )
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    data_dir = args.data_dir

    x_train = np.load(data_dir / "X_train.npy")
    y_train = np.load(data_dir / "y_train.npy")
    x_val = np.load(data_dir / "X_val.npy")
    y_val = np.load(data_dir / "y_val.npy")

    # Fit preprocessing on training data only.
    channel_scale = np.median(
        np.abs(x_train),
        axis=(0, 1),
    )
    np.save(
        data_dir / "channel_scale.npy",
        channel_scale,
    )

    x_train_scaled = asinh_scale(
        x_train,
        channel_scale,
    )
    x_val_scaled = asinh_scale(
        x_val,
        channel_scale,
    )

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(RANDOM_STATE)

    model = build_final_cnn()
    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=1e-3
        ),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    class_weight = make_class_weight(
        y_train,
        alpha=0.40,
    )

    # W&B ADDED: Initialize one CNN training run and record hyperparameters.
    # Keep tracking independent from the training algorithm and callback ordering.
    # When Vertex provides WANDB_API_KEY, runs are uploaded automatically.
    run = start_run(
        job_type="train-cnn",
        config={
            "architecture": "1d-cnn", "kernel_size": 5, "alpha": 0.40,
            "learning_rate": 1e-3, "batch_size": args.batch_size,
            "epochs": args.epochs, "seed": RANDOM_STATE, "num_classes": NUM_CLASSES,
            "n_train": len(y_train), "n_val": len(y_val),
        },
    )

    macro_f1_cb = ValMacroF1Callback(
        x_val_scaled,
        y_val,
        batch_size=512,
        # W&B ADDED: Existing callback emits metrics to W&B when enabled.
        wandb_run=run,
    )

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_macro_f1",
        mode="max",
        patience=8,
        restore_best_weights=False,
        verbose=1,
    )

    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor="val_macro_f1",
        mode="max",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1,
    )

    # W&B ADDED: try/finally ensures the run is closed even if training fails.
    try:
        model.fit(
            x_train_scaled,
            y_train,
            validation_data=(x_val_scaled, y_val),
            epochs=args.epochs,
            batch_size=args.batch_size,
            class_weight=class_weight,
            callbacks=[macro_f1_cb, early_stop, reduce_lr],
            verbose=1,
        )

        output_path = data_dir / "final_cnn_k5_alpha040.keras"
        model.save(output_path)

        print(f"Saved model: {output_path}")
        print("Best validation epoch:", macro_f1_cb.best_epoch)
        print("Best validation macro-F1:", macro_f1_cb.best_f1)

        # W&B ADDED: Record best validation epoch/F1 and upload trained Keras artifact.
        if run is not None:
            run.summary.update({
                "best_val_macro_f1": float(macro_f1_cb.best_f1),
                "best_epoch": int(macro_f1_cb.best_epoch),
            })
            run.log_artifact(str(output_path), type="model")
            # Test metrics intentionally belong to modeling/evaluate.py's
            # separate held-out evaluation stage, not to this training stage.
    finally:
        # W&B ADDED: Finalize run; safe when tracking is disabled.
        if run is not None:
            run.finish()


if __name__ == "__main__":
    main()
