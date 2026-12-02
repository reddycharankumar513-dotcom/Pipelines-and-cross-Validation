"""CLI entrypoint to train, cross-validate, evaluate, and export the churn pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from src.pipeline import (
    DEFAULT_DATA_PATH,
    DEFAULT_METRICS_PATH,
    DEFAULT_MODEL_PATH,
    train_and_evaluate,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the leak-free customer churn pipeline."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help="Path to the input CSV dataset.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Output path for the serialized joblib pipeline.",
    )
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=DEFAULT_METRICS_PATH,
        help="Output path for the evaluation metrics JSON.",
    )
    return parser.parse_args()


def save_training_outputs(
    data_path: Path = DEFAULT_DATA_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
) -> dict:
    """Run training/evaluation and persist the fitted pipeline and metrics."""
    result = train_and_evaluate(csv_path=data_path)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(result.pipeline, model_path)
    metrics_path.write_text(json.dumps(result.metrics, indent=2), encoding="utf-8")

    print(f"Dataset rows: {result.metrics['dataset_rows']} "
          f"(train={result.metrics['train_rows']}, test={result.metrics['test_rows']})")
    print("5-Fold Stratified CV:")
    for fold in result.metrics["cv_folds"]:
        print(f"  Fold {fold['fold']}: accuracy={fold['accuracy']:.4f}, roc_auc={fold['roc_auc']:.4f}")
    print(f"Mean CV accuracy: {result.metrics['cv_mean_accuracy']:.4f}")
    print(f"Mean CV ROC-AUC:  {result.metrics['cv_mean_roc_auc']:.4f}")
    print(f"Final held-out test accuracy: {result.metrics['test_accuracy']:.4f}")
    print(f"Final held-out test ROC-AUC:  {result.metrics['test_roc_auc']:.4f}")
    print("\nClassification report:")
    print(result.classification_report_text)
    print(f"Saved model to: {model_path}")
    print(f"Saved metrics to: {metrics_path}")

    return result.metrics


def main() -> None:
    args = parse_args()
    save_training_outputs(
        data_path=args.data_path,
        model_path=args.model_path,
        metrics_path=args.metrics_path,
    )


if __name__ == "__main__":
    main()
