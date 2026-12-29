"""Train classifiers with MLflow tracking and save the best pipeline."""

from __future__ import annotations

import inspect
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.base import clone
from sklearn.metrics import (
    RocCurveDisplay,
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.data_processing import build_clean_dataset, train_test_split_data
from src.features import logistic_regression_pipeline, random_forest_pipeline

MLFLOW_EXPERIMENT = "heart-disease-classification"
MODEL_FILENAME = "heart_pipeline.joblib"


def default_tracking_uri(root: Path) -> str:
    """
    Default: local ./mlruns (works without SQLAlchemy; MLflow 3+ needs opt-in).
    For SQLite instead: export MLFLOW_TRACKING_URI=sqlite:///$(pwd)/mlflow.db
    and pip install 'sqlalchemy>=2.0.36' compatible with your mlflow version.
    """
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    return str((root / "mlruns").resolve())


def _cv_folds() -> int:
    if os.environ.get("CI") == "true":
        return 3
    return 5


def _evaluate_model(
    name: str,
    pipeline: Any,
    x_train: Any,
    y_train: np.ndarray,
) -> dict[str, float]:
    cv = StratifiedKFold(n_splits=_cv_folds(), shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "roc_auc": "roc_auc",
    }
    scores = cross_validate(
        pipeline,
        x_train,
        y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
    )
    metrics = {}
    for metric in scoring:
        test_key = f"test_{metric}"
        mean = float(np.mean(scores[test_key]))
        std = float(np.std(scores[test_key]))
        metrics[f"cv_{metric}_mean"] = mean
        metrics[f"cv_{metric}_std"] = std
    return metrics


def _log_roc_plot(pipeline: Any, x_test: Any, y_test: np.ndarray, name: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_estimator(pipeline, x_test, y_test, ax=ax, name=name)
    ax.set_title("ROC Curve (hold-out)")
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        path = tmp.name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    mlflow.log_artifact(path, artifact_path="plots")
    Path(path).unlink(missing_ok=True)


def _log_sklearn_model(model: Any) -> None:
    """MLflow 2.x vs 3.x: artifact_path/name and pickle vs skops serialization."""
    sig = inspect.signature(mlflow.sklearn.log_model)
    params = sig.parameters
    kwargs: dict[str, Any] = {}
    if "name" in params:
        kwargs["name"] = "model"
    else:
        kwargs["artifact_path"] = "model"
    if "serialization_format" in params:
        kwargs["serialization_format"] = "pickle"
    elif "skops_trusted_types" in params:
        kwargs["skops_trusted_types"] = ["numpy.dtype"]
    mlflow.sklearn.log_model(model, **kwargs)


def _holdout_metrics(
    pipeline: Any,
    x_train: Any,
    y_train: np.ndarray,
    x_test: Any,
    y_test: np.ndarray,
) -> dict[str, float]:
    pipeline.fit(x_train, y_train)
    proba = pipeline.predict_proba(x_test)[:, 1]
    preds = (proba >= 0.5).astype(int)
    return {
        "holdout_accuracy": float(accuracy_score(y_test, preds)),
        "holdout_precision": float(precision_score(y_test, preds, zero_division=0)),
        "holdout_recall": float(recall_score(y_test, preds, zero_division=0)),
        "holdout_roc_auc": float(roc_auc_score(y_test, proba)),
    }


def train_and_select(root: Path | None = None) -> Path:
    root = root or Path(__file__).resolve().parent.parent
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI") or default_tracking_uri(root)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)

    df = build_clean_dataset(root=root, download=True)
    x_train, x_test, y_train, y_test = train_test_split_data(df)

    candidates = [
        ("logistic_regression", logistic_regression_pipeline()),
        ("random_forest", random_forest_pipeline()),
    ]

    best_name = ""
    best_auc = -1.0
    best_pipeline: Any = None
    summary: list[dict[str, Any]] = []

    for model_name, pipeline in candidates:
        with mlflow.start_run(run_name=model_name):
            mlflow.set_tag("model_type", model_name)
            mlflow.log_param("cv_folds", _cv_folds())
            mlflow.log_param("random_state", 42)

            cv_metrics = _evaluate_model(model_name, pipeline, x_train, y_train)
            for key, value in cv_metrics.items():
                mlflow.log_metric(key, value)

            fitted = clone(pipeline)
            holdout = _holdout_metrics(fitted, x_train, y_train, x_test, y_test)
            for key, value in holdout.items():
                mlflow.log_metric(key, value)

            _log_roc_plot(fitted, x_test, y_test, model_name)
            _log_sklearn_model(fitted)

            auc = cv_metrics["cv_roc_auc_mean"]
            summary.append({"model": model_name, "cv_roc_auc_mean": auc})
            if auc > best_auc:
                best_auc = auc
                best_name = model_name
                best_pipeline = fitted

    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    out_path = models_dir / MODEL_FILENAME
    joblib.dump(best_pipeline, out_path)

    meta = {
        "selected_model": best_name,
        "cv_roc_auc_mean": best_auc,
        "candidates": summary,
    }
    (models_dir / "model_metadata.json").write_text(
        json.dumps(meta, indent=2),
        encoding="utf-8",
    )
    print(f"Selected model: {best_name} (CV ROC-AUC={best_auc:.4f})")
    print(f"Saved pipeline to {out_path}")
    return out_path


def main() -> None:
    train_and_select()


if __name__ == "__main__":
    main()
