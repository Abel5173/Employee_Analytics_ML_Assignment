"""
Training and evaluation helpers for MonthlyIncome prediction (regression).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"


def make_linear_regression_pipeline(preprocessor) -> Pipeline:
    """Ordinary least squares on preprocessed features."""
    return Pipeline([("preprocessor", preprocessor), ("regressor", LinearRegression())])


def make_random_forest_regressor_pipeline(
    preprocessor,
    *,
    n_estimators: int = 200,
    max_depth: Optional[int] = None,
    random_state: int = 42,
    n_jobs: int = -1,
    **rf_kwargs: Any,
) -> Pipeline:
    """Random forest regressor with preprocessing."""
    reg = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=n_jobs,
        **rf_kwargs,
    )
    return Pipeline([("preprocessor", preprocessor), ("regressor", reg)])


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """MSE, RMSE, and R²."""
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {"mse": mse, "rmse": rmse, "r2": r2}


def train_and_evaluate_regression_pipeline(
    pipeline: Pipeline,
    X_train,
    y_train,
    X_val,
    y_val,
) -> Dict[str, float]:
    """Fit on training data and return metrics on the validation set."""
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_val)
    return evaluate_regression(np.asarray(y_val), y_pred)


def save_regression_model(pipeline: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)


def load_regression_model(path: Path) -> Pipeline:
    return joblib.load(path)


def random_forest_regression_feature_importances(
    fitted_pipeline: Pipeline,
    top_n: int = 20,
) -> Tuple[List[str], np.ndarray]:
    """Top-N feature importances for the fitted forest regressor."""
    pre = fitted_pipeline.named_steps["preprocessor"]
    reg = fitted_pipeline.named_steps["regressor"]
    names = list(pre.get_feature_names_out())
    imps = np.asarray(reg.feature_importances_)
    order = np.argsort(imps)[::-1][:top_n]
    return [names[i] for i in order], imps[order]
