"""Export pre-softmax logits for a CNN bundle on the pinned validation and test splits.

The quality gate (ml/ms5/model_quality_gate) compares a candidate with the live model on the
same rows in the same order. This script is the single code path for both, so the only
difference between the two exports is the model files:

    python ml/ms5/export_logits.py --model models/cnn/final_cnn_k5_alpha040.keras \
        --scale models/cnn/channel_scale.npy --data-dir ml/data/processed --out work/live/logits

Writes <out>/val_logits.npy and <out>/test_logits.npy, shape (N, 48), float32, original row order,
plus <out>/export.json with input digests so the gate report can be traced back to its inputs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "ml" / "modeling"))
from inference import asinh_scale, get_logits_model  # noqa: E402  (same helpers the API uses)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--scale", type=Path, required=True, help="channel_scale.npy that belongs to this model")
    ap.add_argument("--data-dir", type=Path, required=True, help="folder with X_val.npy and X_test.npy")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=1024)
    a = ap.parse_args()

    from tensorflow import keras  # noqa: E402

    model = keras.models.load_model(a.model, compile=False)
    logits_model = get_logits_model(model)
    scale = np.load(a.scale)
    a.out.mkdir(parents=True, exist_ok=True)

    record = {"model": str(a.model), "model_sha256": sha256(a.model), "scale_sha256": sha256(a.scale),
              "exported_at": datetime.now().isoformat(timespec="seconds"), "splits": {}}
    for split in ("val", "test"):
        x_path = a.data_dir / f"X_{split}.npy"
        x = np.load(x_path, allow_pickle=False)
        z = logits_model.predict(asinh_scale(x, scale), batch_size=a.batch_size, verbose=0).astype(np.float32)
        if z.ndim != 2 or z.shape[0] != len(x) or z.shape[1] != 48 or not np.isfinite(z).all():
            raise SystemExit(f"{split}: unexpected logits shape {z.shape} or non-finite values")
        out = a.out / f"{split}_logits.npy"
        np.save(out, z)
        record["splits"][split] = {"rows": int(len(x)), "input_sha256": sha256(x_path), "logits_sha256": sha256(out)}
        print(f"{split}: {z.shape} -> {out}")
    (a.out / "export.json").write_text(json.dumps(record, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
