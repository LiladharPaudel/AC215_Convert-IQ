from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from tensorflow import keras


def asinh_scale(x: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Apply the same train-derived preprocessing used by the final CNN."""
    return np.arcsinh(
        x / scale.reshape(1, 1, 3)
    ).astype(np.float32)


def normalize_waveform(payload: dict) -> np.ndarray:
    """
    Return one waveform with shape (20, 3).

    Accepted input formats:
      {"waveform": [[A0,B0,C0], ..., [A19,B19,C19]]}
      {"mea_value": [A0..A19, B0..B19, C0..C19]}
    """
    if "waveform" in payload:
        x = np.asarray(payload["waveform"], dtype=np.float32)
        if x.shape != (20, 3):
            raise ValueError(
                f"'waveform' must have shape (20, 3); got {x.shape}"
            )
        return x

    if "mea_value" in payload:
        values = np.asarray(payload["mea_value"], dtype=np.float32)
        if values.shape != (60,):
            raise ValueError(
                f"'mea_value' must contain 60 values; got {values.shape}"
            )
        return values.reshape(3, 20).T

    raise ValueError("Input JSON must contain 'waveform' or 'mea_value'.")


def extract_signal_features(x: np.ndarray) -> dict:
    """Compute lightweight features used by the LLM interpretation layer."""
    rms = np.sqrt(np.mean(x ** 2, axis=0))
    mean_rms = float(np.mean(rms))

    if mean_rms > 0:
        imbalance = (
            float(np.max(np.abs(rms - mean_rms))) / mean_rms * 100.0
        )
    else:
        imbalance = 0.0

    return {
        "rms": {
            "phase_a": float(rms[0]),
            "phase_b": float(rms[1]),
            "phase_c": float(rms[2]),
        },
        "phase_imbalance_percent": float(imbalance),
        "dominant_harmonics": [],
        "thd_percent": None,
    }


def predict_context(
    model,
    channel_scale: np.ndarray,
    waveform: np.ndarray,
    low_confidence_threshold: float = 0.60,
    close_margin_threshold: float = 0.10,
) -> dict:
    x_batch = waveform[np.newaxis, ...]
    x_scaled = asinh_scale(x_batch, channel_scale)

    prob = model.predict(x_scaled, verbose=0)[0]
    top3 = np.argsort(prob)[::-1][:3]

    top_predictions = [
        {
            "fault_id": int(class_id),
            "probability": float(prob[class_id]),
        }
        for class_id in top3
    ]

    top1_confidence = float(prob[top3[0]])
    top1_top2_margin = float(prob[top3[0]] - prob[top3[1]])

    return {
        "model_output": {
            "top_predictions": top_predictions,
            "top1_confidence": top1_confidence,
            "top1_top2_margin": top1_top2_margin,
        },
        "signal_features": extract_signal_features(waveform),
        "uncertainty": {
            "low_confidence": bool(
                top1_confidence < low_confidence_threshold
            ),
            "close_top_classes": bool(
                top1_top2_margin < close_margin_threshold
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run ConverterIQ CNN inference and emit LLM-ready context."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("ml/data/processed/final_cnn_k5_alpha040.keras"),
    )
    parser.add_argument(
        "--scale",
        type=Path,
        default=Path("ml/data/processed/channel_scale.npy"),
    )
    args = parser.parse_args()

    with args.input.open("r") as f:
        payload = json.load(f)

    waveform = normalize_waveform(payload)
    channel_scale = np.load(args.scale)
    model = keras.models.load_model(args.model, compile=False)

    result = predict_context(
        model=model,
        channel_scale=channel_scale,
        waveform=waveform,
    )

    if "sample_id" in payload:
        result = {"sample_id": payload["sample_id"], **result}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        json.dump(result, f, indent=2)

    print(f"Saved inference context to: {args.output}")


if __name__ == "__main__":
    main()
