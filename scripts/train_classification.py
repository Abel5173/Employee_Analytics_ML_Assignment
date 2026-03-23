"""
Training and evaluation helpers for employee attrition (classification).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"


def make_logistic_regression_pipeline(
    preprocessor,
    *,
    max_iter: int = 2000,
    class_weight: Optional[str] = "balanced",
    random_state: int = 42,
    **logreg_kwargs: Any,
) -> Pipeline:
    """Logistic regression on preprocessed features (preprocessor must be fitted separately or inside a meta-pipeline)."""
    clf = LogisticRegression(
        max_iter=max_iter,
        class_weight=class_weight,
        random_state=random_state,
        **logreg_kwargs,
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", clf)])


def make_random_forest_classifier_pipeline(
    preprocessor,
    *,
    n_estimators: int = 200,
    max_depth: Optional[int] = None,
    class_weight: Optional[str] = "balanced",
    random_state: int = 42,
    n_jobs: int = -1,
    **rf_kwargs: Any,
) -> Pipeline:
    """Random forest classifier with preprocessing in one pipeline."""
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        class_weight=class_weight,
        random_state=random_state,
        n_jobs=n_jobs,
        **rf_kwargs,
    )
    return Pipeline([("preprocessor", preprocessor), ("classifier", clf)])


def evaluate_classification(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Return accuracy, precision, recall, and F1 (binary positive class = 1)."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def train_and_evaluate_pipeline(
    pipeline: Pipeline,
    X_train,
    y_train,
    X_val,
    y_val,
) -> Dict[str, float]:
    """Fit on training data and return metrics on the validation set."""
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_val)
    return evaluate_classification(np.asarray(y_val), y_pred)


def save_classification_model(pipeline: Pipeline, path: Path) -> None:
    """Persist a fitted sklearn Pipeline with joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)


def load_classification_model(path: Path) -> Pipeline:
    """Load a saved classification pipeline."""
    return joblib.load(path)


def random_forest_feature_importances(
    fitted_pipeline: Pipeline,
    top_n: int = 20,
) -> Tuple[List[str], np.ndarray]:
    """
    Feature importances from the forest, aligned with preprocessor output names.
    Returns (feature_names, importances) sorted descending by importance.
    """
    pre = fitted_pipeline.named_steps["preprocessor"]
    clf = fitted_pipeline.named_steps["classifier"]
    names = list(pre.get_feature_names_out())
    imps = np.asarray(clf.feature_importances_)
    order = np.argsort(imps)[::-1][:top_n]
    return [names[i] for i in order], imps[order]
