"""Leak-free preprocessing and classification pipeline for customer churn."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_SPLITS = 5

TARGET_COLUMN = "churn"
NUMERIC_FEATURES: tuple[str, ...] = (
    "age",
    "income",
    "tenure_years",
    "monthly_spend",
    "support_calls",
)
CATEGORICAL_FEATURES: tuple[str, ...] = (
    "gender",
    "plan",
    "contract",
)
FEATURE_COLUMNS: tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "customer_churn.csv"
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEFAULT_MODEL_PATH = DEFAULT_ARTIFACTS_DIR / "churn_pipeline.joblib"
DEFAULT_METRICS_PATH = DEFAULT_ARTIFACTS_DIR / "metrics.json"


@dataclass(frozen=True)
class TrainingResult:
    """Container for the fitted pipeline and evaluation metrics."""

    pipeline: Pipeline
    metrics: dict[str, Any]
    classification_report_text: str


def load_dataset(csv_path: Path | str = DEFAULT_DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    """Load the customer churn CSV and return feature matrix X and target y."""
    df = pd.read_csv(csv_path)
    missing = set(FEATURE_COLUMNS + (TARGET_COLUMN,)) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    X = df[list(FEATURE_COLUMNS)]
    y = df[TARGET_COLUMN]
    return X, y


def build_pipeline(random_state: int = RANDOM_STATE) -> Pipeline:
    """Build the leak-free preprocessing + LogisticRegression scikit-learn Pipeline."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, list(NUMERIC_FEATURES)),
            ("categorical", categorical_pipeline, list(CATEGORICAL_FEATURES)),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessing", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]
    )


def train_and_evaluate(
    csv_path: Path | str = DEFAULT_DATA_PATH,
    random_state: int = RANDOM_STATE,
    test_size: float = TEST_SIZE,
    n_splits: int = CV_SPLITS,
) -> TrainingResult:
    """Split data, run stratified CV on train only, fit on train, and evaluate on test."""
    X, y = load_dataset(csv_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    pipeline = build_pipeline(random_state=random_state)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={"accuracy": "accuracy", "roc_auc": "roc_auc"},
        return_train_score=False,
    )

    fold_metrics = [
        {
            "fold": int(i + 1),
            "accuracy": float(acc),
            "roc_auc": float(auc),
        }
        for i, (acc, auc) in enumerate(
            zip(cv_results["test_accuracy"], cv_results["test_roc_auc"])
        )
    ]

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    report_dict = classification_report(y_test, y_pred, output_dict=True)
    report_text = classification_report(y_test, y_pred)

    metrics: dict[str, Any] = {
        "random_state": random_state,
        "dataset_rows": int(len(X)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "cv_folds": fold_metrics,
        "cv_mean_accuracy": float(np.mean(cv_results["test_accuracy"])),
        "cv_mean_roc_auc": float(np.mean(cv_results["test_roc_auc"])),
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "test_roc_auc": float(roc_auc_score(y_test, y_proba)),
        "classification_report": report_dict,
    }

    return TrainingResult(
        pipeline=pipeline,
        metrics=metrics,
        classification_report_text=report_text,
    )
