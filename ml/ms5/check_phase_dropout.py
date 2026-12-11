"""Evaluate cycle-level Energy and MSP under synthetic waveform shifts for the frozen PR #33 CNN."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax
from tensorflow import keras

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml/ms4"))
from fit_ood_threshold import load_cycles, md5  # noqa: E402

from inference import asinh_scale, energy_score, get_logits_model, load_temperature  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--stress-report", type=Path, help="run the full synthetic suite and save per-case results")
    args = parser.parse_args()
    bundle = ROOT / "models/cnn"
    model = bundle / "final_cnn_k5_alpha040.keras"
    scale_file = bundle / "channel_scale.npy"
    temperature = load_temperature(bundle / "temperature.json")
    if (md5(model) != "40ba3cb5896549a5a9bb00688cb55be9"
            or md5(scale_file) != "37d72b55f1a87d684be259b2df8486de"
            or temperature != 1.0121313057324515):
        raise ValueError("This comparison requires the original PR #33 inference bundle")
    scale = np.load(scale_file)
    classifier = get_logits_model(keras.models.load_model(model, compile=False))

    def scores(cycles):
        logits = classifier.predict(asinh_scale(cycles, scale), batch_size=1024, verbose=0)
        logits = np.asarray(logits, dtype=np.float64)
        return energy_score(logits, temperature), 1 - softmax(logits / temperature, axis=1).max(axis=1)

    validation = load_cycles(args.data_dir / "X_val.npy")
    test = load_cycles(args.data_dir / "X_test.npy")
    energy_limit, msp_limit = np.percentile(scores(validation), 95, axis=1)
    print(f"Validation cutoffs: Energy={energy_limit:.9f}, MSP={msp_limit:.9f}")
    if args.stress_report:
        from waveform_shifts import stress_cases

        with args.stress_report.open("w", newline="") as output:
            writer = csv.writer(output, lineterminator="\n")
            writer.writerow(["case", "cycles", "changed_cycles", "energy_flags", "msp_flags",
                             "energy_pct", "msp_pct", "energy_new_flags", "energy_lost_flags"])
            for name, cycles in stress_cases(test, scale):
                energy, msp = scores(cycles)
                flags = energy > energy_limit
                if name == "original":
                    original = flags.copy()
                changed = np.any(cycles != test, axis=(1, 2))
                msp_flags = msp > msp_limit
                writer.writerow([name, len(test), changed.sum(), flags.sum(), msp_flags.sum(),
                                 round(100 * flags.mean(), 4), round(100 * msp_flags.mean(), 4),
                                 (flags & ~original).sum(), (~flags & original).sum()])
        return
    print("scenario,cycles,energy_flags,msp_flags")
    for channel, label in enumerate(("A", "B", "C", "original")):
        cycles = test.copy()
        if label != "original":
            cycles[:, :, channel] = 0
        energy, msp = scores(cycles)
        print(f"{label},{len(cycles)},{(energy > energy_limit).sum()},{(msp > msp_limit).sum()}")


if __name__ == "__main__":
    main()
