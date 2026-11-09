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

# W&B ADDED: Optional tracking shared with CNN/evaluate stages.
from wandb_tracking import start_run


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
    # W&B ADDED: Create a baseline run with its training configuration.
    run = start_run(
        job_type="train-baselines",
        config={
            "models": list(models), "random_state": 42,
            "rf_n_estimators": 200, "n_train": len(y_train),
            "n_test": len(y_test), "input_features": x_train_flat.shape[1],
        },
    )
    # W&B ADDED: Close the tracking run even when fitting raises an error.
    try:
        results = {}
        for name, model in models.items():
            print(f"Training {name}...")
            model.fit(x_train_flat, y_train)
            results[name] = evaluate_model(name, model, x_test_flat, y_test)
            print(results[name])
            # W&B ADDED: Log per-model sklearn test metrics (no epochs).
            if run is not None:
                # sklearn baselines have no epochs; each is logged once.
                run.log({f"{name}/{k}": v for k, v in results[name].items()
                         if isinstance(v, (int, float))})
                run.summary.update({f"{name}/{k}": v for k, v in results[name].items()
                                    if isinstance(v, (int, float))})

        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved baseline results to: {args.output}")
    finally:
        # W&B ADDED: Finalize the baseline run.
        if run is not None:
            run.finish()


if __name__ == "__main__":
    main()
