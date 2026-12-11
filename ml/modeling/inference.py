"""ConverterIQ frozen CNN inference: calibrated 48-way and 8-way output.

Replace ml/modeling/inference.py with this file; keep fault_mapping.py/json nearby.
CLI example (container WORKDIR /ml):
  python modeling/inference.py --input data/sample.json --output results/prediction.json \\
    --model data/processed/final_cnn_k5_alpha040.keras \\
    --scale data/processed/channel_scale.npy \\
    --temperature-json results/ms3/calibration_logits/temperature.json

No model training occurs. The pretrained Dense(48, softmax) head is converted
into a *linear head with identical weights* to recover original logits.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from fault_mapping import aggregate_probs, load_mapping


def asinh_scale(x: np.ndarray, scale: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    scale = np.asarray(scale, dtype=np.float64)
    if x.ndim != 3 or x.shape[1:] != (20, 3):
        raise ValueError(f"Expected batch shape (N,20,3), got {x.shape}")
    if scale.shape != (3,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("channel_scale must contain 3 positive finite values")
    if not np.isfinite(x).all():
        raise ValueError("Waveform contains NaN/Inf")
    return np.arcsinh(x / scale.reshape(1, 1, 3)).astype(np.float32)


def normalize_waveform(payload: dict) -> np.ndarray:
    """Accept (20,3) waveform or [A0..A19, B0..B19, C0..C19]."""
    if "waveform" in payload:
        x = np.asarray(payload["waveform"], dtype=np.float32)
        if x.shape != (20, 3):
            raise ValueError(f"'waveform' must have shape (20,3); got {x.shape}")
    elif "mea_value" in payload:
        values = np.asarray(payload["mea_value"], dtype=np.float32)
        if values.shape != (60,):
            raise ValueError(f"'mea_value' must contain 60 values; got {values.shape}")
        x = values.reshape(3, 20).T
    else:
        raise ValueError("Input JSON must contain 'waveform' or 'mea_value'")
    if not np.isfinite(x).all():
        raise ValueError("Waveform contains NaN/Inf")
    return x


def extract_signal_features(x: np.ndarray) -> dict:
    x64 = np.asarray(x, dtype=np.float64)
    rms = np.sqrt(np.mean(x64 ** 2, axis=0))
    mean_rms = float(np.mean(rms))
    imbalance = float(np.max(np.abs(rms - mean_rms)) / mean_rms * 100) if mean_rms > 0 else 0.0
    return {
        "rms": {"phase_a": float(rms[0]), "phase_b": float(rms[1]), "phase_c": float(rms[2])},
        "phase_imbalance_percent": imbalance,
        "dominant_harmonics": [],
        "thd_percent": None,
    }


def load_temperature(path: str | Path) -> float:
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    t = obj.get("temperature")
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not np.isfinite(t) or t <= 0:
        raise ValueError("temperature.json must contain finite positive 'temperature'")
    return float(t)


def calibrated_softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    if z.shape != (48,) or not np.isfinite(z).all():
        raise ValueError("Expected finite logits with shape (48,)")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")
    scaled = z / temperature
    scaled -= np.max(scaled)  # stable softmax
    p = np.exp(scaled)
    return p / np.sum(p)


def energy_score(logits: np.ndarray, temperature: float) -> np.ndarray:
    """OOD energy score: -T * logsumexp(logits / T). Larger means more unusual.

    Accepts one cycle (48,) or a batch (N,48); returns a float or an (N,) array.
    Compared with the threshold in models/cnn/ood_threshold.json (fit on validation
    cycles by ml/ms4/fit_ood_threshold.py). A screening hint, not a safety alarm.
    """
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim not in (1, 2) or z.shape[-1] != 48 or not np.isfinite(z).all():
        raise ValueError("Expected finite logits with shape (48,) or (N,48)")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")
    s = z / temperature
    m = np.max(s, axis=-1)
    lse = m + np.log(np.sum(np.exp(s - m[..., None]), axis=-1))
    return -temperature * lse


def get_logits_model(model):
    """Recover original Dense head logits, preserving its trained weights.

    Use once at startup, not on each request. `training=False` disables Dropout.
    """
    from tensorflow import keras

    layer = model.layers[-1]
    if not isinstance(layer, keras.layers.Dense) or layer.units != 48:
        raise ValueError("Expected a final Dense(48, softmax) layer")
    if keras.activations.serialize(layer.activation) != "softmax":
        raise ValueError("Expected softmax activation on final Dense layer")
    weights = layer.get_weights()
    if len(weights) not in (1, 2):
        raise ValueError("Unexpected Dense weight structure")
    penultimate = keras.Model(inputs=model.inputs, outputs=model.layers[-2].output)
    inputs = keras.Input(shape=(20, 3))
    hidden = penultimate(inputs, training=False)
    linear = keras.layers.Dense(48, activation=None, use_bias=(len(weights) == 2))
    outputs = linear(hidden)
    result = keras.Model(inputs, outputs)
    linear.set_weights(weights)
    return result


def predict_context(
    model,
    channel_scale: np.ndarray,
    waveform: np.ndarray,
    low_confidence_threshold: float = 0.60,
    close_margin_threshold: float = 0.10,
    *,
    temperature: float = 1.0,
    mapping: dict | None = None,
    logits_model=None,
) -> dict:
    """Infer once, calibrate original logits, aggregate into eight product groups.

    If logits_model was created at startup, pass it here to avoid reconstruction.
    Legacy model_output / signal_features / uncertainty fields are retained.
    Flags are heuristic only; 0.60/0.10 have not been revalidated after calibration.
    """
    if logits_model is None:
        logits_model = get_logits_model(model)
    if mapping is None:
        mapping = load_mapping()
    x = np.asarray(waveform, dtype=np.float32)
    if x.shape != (20, 3):
        raise ValueError(f"Expected waveform shape (20,3); got {x.shape}")
    x_scaled = asinh_scale(x[None, ...], channel_scale)
    logits = np.asarray(logits_model.predict(x_scaled, verbose=0), dtype=np.float64)
    if logits.shape != (1, 48):
        raise ValueError(f"Expected logits model output shape (1,48), got {logits.shape}")
    prob = calibrated_softmax(logits[0], temperature)
    grouped = aggregate_probs(prob, mapping=mapping)
    top3 = np.argsort(-prob, kind="stable")[:3]
    group_top = np.argsort(-grouped, kind="stable")
    by_id = {g["product_id"]: g for g in mapping["groups"]}
    top_predictions = [
        {"fault_id": int(k), "probability": float(prob[k])}
        for k in top3
    ]
    product_predictions = [
        {
            "product_id": int(g),
            "key": by_id[int(g)]["key"],
            "label": by_id[int(g)]["label"],
            "probability": float(grouped[g]),
        }
        for g in group_top
    ]
    confidence = float(prob[top3[0]])
    margin = float(prob[top3[0]] - prob[top3[1]])
    return {
        "model_output": {
            "top_predictions": top_predictions,
            "top1_confidence": confidence,
            "top1_top2_margin": margin,
            "temperature": float(temperature),
            "calibration_applied": True,
        },
        "product_output": {
            "top_product": product_predictions[0],
            "product_predictions": product_predictions,
            "taxonomy": mapping["taxonomy"],
        },
        "signal_features": extract_signal_features(x),
        "uncertainty": {
            "low_confidence": bool(confidence < low_confidence_threshold),
            "close_top_classes": bool(margin < close_margin_threshold),
            "thresholds_validated_after_calibration": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="ConverterIQ CNN -> calibrated ML/LLM context")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=Path("data/processed/final_cnn_k5_alpha040.keras"))
    parser.add_argument("--scale", type=Path, default=Path("data/processed/channel_scale.npy"))
    parser.add_argument("--temperature-json", required=True, type=Path,
                        help="Use validation-fitted calibration_logits/temperature.json")
    parser.add_argument("--mapping", type=Path, default=Path(__file__).with_name("fault_mapping.json"))
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    waveform = normalize_waveform(payload)
    channel_scale = np.load(args.scale)
    temperature = load_temperature(args.temperature_json)
    mapping = load_mapping(args.mapping)
    from tensorflow import keras
    model = keras.models.load_model(args.model, compile=False)
    logits_model = get_logits_model(model)
    result = predict_context(model, channel_scale, waveform,
                             temperature=temperature, mapping=mapping, logits_model=logits_model)
    if "sample_id" in payload:
        result = {"sample_id": payload["sample_id"], **result}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Saved inference context to: {args.output}")


if __name__ == "__main__":
    main()
