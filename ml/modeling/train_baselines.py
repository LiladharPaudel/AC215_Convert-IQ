from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


def evaluate_model(name: str, model, x_test: np.ndarray, y_test: np.ndarray) -> dict:
    pred = model.predict(x_test)

    return {
        "model": name,
        "accuracy": float(accuracy_score(y_test, pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_test, pred)
        ),
        "macro_f1": float(
            f1_score(
                y_test,
                pred,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_test,
                pred,
                average="weighted",
                zero_division=0,
            )
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train classical ConverterIQ baselines."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("ml/data/processed"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "ml/modeling/baseline_results.json"
        ),
    )
    args = parser.parse_args()

    data_dir = args.data_dir

    x_train = np.load(data_dir / "X_train.npy")
    y_train = np.load(data_dir / "y_train.npy")
    x_test = np.load(data_dir / "X_test.npy")
    y_test = np.load(data_dir / "y_test.npy")

    # Classical baselines receive one flattened 60-value vector per record.
    x_train_flat = x_train.reshape(len(x_train), -1)
    x_test_flat = x_test.reshape(len(x_test), -1)


    models = {
    "decision_tree": DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced",
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    ),
    }
    results = {}

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(x_train_flat, y_train)
        results[name] = evaluate_model(
            name,
            model,
            x_test_flat,
            y_test,
        )
        print(results[name])

    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.output.open("w") as f:
        json.dump(results, f, indent=2)

    print(f"Saved baseline results to: {args.output}")


if __name__ == "__main__":
    main()
