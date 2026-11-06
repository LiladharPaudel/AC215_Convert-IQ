"""Export frozen ConverterIQ CNN's ID validation/test probabilities and logits.

Run from repository root:
  python export_ms3_predictions.py --data-dir ml/data/processed --out-dir ml/results/ms3

Never re-fit scaling or re-split data here. X_*.npy are the *raw* episode-aware
MS2 splits; channel_scale.npy was trained on X_train by train_final_cnn.py.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from tensorflow import keras


def asinh_scale(x: np.ndarray, scale: np.ndarray) -> np.ndarray:
    if x.ndim != 3 or x.shape[1:] != (20, 3):
        raise ValueError(f'Expected raw X with shape (N,20,3), got {x.shape}')
    if scale.shape != (3,) or not np.all(np.isfinite(scale)) or np.any(scale <= 0):
        raise ValueError('channel_scale must contain three finite positive values')
    return np.arcsinh(x / scale.reshape(1, 1, 3)).astype(np.float32)


def get_logits_model(model: keras.Model) -> keras.Model:
    """Reconstruct pre-softmax logits from final Dense(48, softmax)."""
    output_layer = model.layers[-1]
    if not isinstance(output_layer, keras.layers.Dense):
        raise ValueError('Expected Dense softmax output layer')
    if output_layer.units != 48 or keras.activations.serialize(output_layer.activation) != 'softmax':
        raise ValueError('Expected Dense(48, activation="softmax") output layer')
    penultimate = keras.Model(inputs=model.inputs, outputs=model.layers[-2].output)
    w, b = output_layer.get_weights()
    # Construct a linear head with the *same* weights; no model retraining.
    inputs = keras.Input(shape=(20, 3))
    features = penultimate(inputs, training=False)
    logits_layer = keras.layers.Dense(48, activation=None, name='recovered_logits')
    logits = logits_layer(features)
    result = keras.Model(inputs, logits)
    logits_layer.set_weights([w, b])
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', type=Path, default=Path('ml/data/processed'))
    p.add_argument('--model', type=Path, default=None)
    p.add_argument('--out-dir', type=Path, default=Path('ml/results/ms3'))
    p.add_argument('--batch-size', type=int, default=512)
    args = p.parse_args()
    d = args.data_dir
    model_path = args.model or d / 'final_cnn_k5_alpha040.keras'
    scale = np.load(d / 'channel_scale.npy')
    model = keras.models.load_model(model_path, compile=False)
    logits_model = get_logits_model(model)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary = {'model': str(model_path), 'scale': str(d / 'channel_scale.npy'), 'splits': {}}
    for split in ('val', 'test'):
        raw = np.load(d / f'X_{split}.npy', mmap_mode='r')
        labels = np.load(d / f'y_{split}.npy').reshape(-1)
        if len(raw) != len(labels) or not np.all((labels >= 0) & (labels < 48)):
            raise ValueError(f'{split} has mismatched rows or invalid labels')
        x = asinh_scale(raw, scale)
        logits = logits_model.predict(x, batch_size=args.batch_size, verbose=0)
        probabilities = model.predict(x, batch_size=args.batch_size, verbose=0)
        stable = keras.ops.convert_to_numpy(keras.ops.softmax(logits, axis=-1))
        max_diff = float(np.max(np.abs(stable - probabilities)))
        if max_diff > 2e-5:
            raise AssertionError(f'Logits mismatch model output ({split}): {max_diff}')
        np.save(args.out_dir / f'{split}_logits.npy', logits)
        np.save(args.out_dir / f'{split}_probs.npy', probabilities)
        np.save(args.out_dir / f'y_{split}.npy', labels)
        summary['splits'][split] = {'n': len(labels), 'shape': list(probabilities.shape), 'max_prob_disagreement': max_diff}
        print(split, summary['splits'][split])
    (args.out_dir / 'export_manifest.json').write_text(json.dumps(summary, indent=2))

if __name__ == '__main__':
    main()
