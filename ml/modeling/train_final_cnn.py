from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers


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
    ):
        super().__init__()
        self.x_val = x_val
        self.y_val = y_val
        self.batch_size = batch_size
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

    macro_f1_cb = ValMacroF1Callback(
        x_val_scaled,
        y_val,
        batch_size=512,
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

    model.fit(
        x_train_scaled,
        y_train,
        validation_data=(
            x_val_scaled,
            y_val,
        ),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weight,
        callbacks=[
            macro_f1_cb,
            early_stop,
            reduce_lr,
        ],
        verbose=1,
    )

    output_path = (
        data_dir /
        "final_cnn_k5_alpha040.keras"
    )
    model.save(output_path)

    print(f"Saved model: {output_path}")
    print(
        "Best validation epoch:",
        macro_f1_cb.best_epoch,
    )
    print(
        "Best validation macro-F1:",
        macro_f1_cb.best_f1,
    )


if __name__ == "__main__":
    main()
