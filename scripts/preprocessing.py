"""
Preprocessing utilities for the IBM HR Analytics Employee Attrition dataset.

Provides loading, cleaning, column typing, train/validation/test splitting,
and sklearn ColumnTransformer construction for encoding and scaling.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Default path relative to project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_CSV = PROJECT_ROOT / "data" / "raw" / "employee_data.csv"

# Columns commonly constant or identifiers in the Kaggle IBM HR dataset
DEFAULT_DROP_COLUMNS = ("EmployeeNumber",)


def load_raw_data(csv_path: Optional[Union[Path, str]] = None) -> pd.DataFrame:
    """Load the employee CSV from disk."""
    path = Path(csv_path) if csv_path is not None else DEFAULT_RAW_CSV
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Place the Kaggle CSV as data/raw/employee_data.csv."
        )
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame, drop_columns: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """
    Remove duplicates, drop identifier/low-variance columns when present,
    and coerce obvious types.
    """
    out = df.copy()
    out = out.drop_duplicates().reset_index(drop=True)

    to_drop = list(drop_columns) if drop_columns is not None else list(DEFAULT_DROP_COLUMNS)
    for col in to_drop:
        if col in out.columns:
            out = out.drop(columns=[col])

    # Drop columns that are single-valued (no information for modeling)
    constant_cols = [c for c in out.columns if out[c].nunique(dropna=False) <= 1]
    if constant_cols:
        out = out.drop(columns=constant_cols)

    return out


def infer_feature_columns(df: pd.DataFrame, target_col: str) -> Tuple[list, list]:
    """Return (numeric_feature_names, categorical_feature_names) excluding target."""
    feature_cols = [c for c in df.columns if c != target_col]
    numeric = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
    categorical = [c for c in feature_cols if c not in numeric]
    return numeric, categorical


def infer_feature_columns_from_X(X: pd.DataFrame) -> Tuple[list, list]:
    """Split feature columns into numeric vs categorical for a features-only DataFrame."""
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    return numeric, categorical


def build_preprocessor(
    numeric_features: list,
    categorical_features: list,
) -> ColumnTransformer:
    """
    Build a ColumnTransformer: median imputation + scaling for numerics;
    impute missing categoricals with 'missing' + one-hot encoding.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    transformers: list[tuple[str, Any, list]] = []
    if numeric_features:
        transformers.append(("num", numeric_pipeline, numeric_features))
    if categorical_features:
        transformers.append(("cat", categorical_pipeline, categorical_features))
    if not transformers:
        raise ValueError("No features provided for preprocessing.")
    return ColumnTransformer(transformers=transformers)


def train_val_test_split_xy(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    train_size: float = 0.80,
    val_size: float = 0.00,
    test_size: float = 0.20,
    random_state: int = 42,
    stratify: Optional[pd.Series] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Any, Any, Any]:
    """
    Split into train / validation / test with the requested proportions.
    """
    if not np.isclose(train_size + val_size + test_size, 1.0):
        raise ValueError("train_size + val_size + test_size must sum to 1.0")

    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    if np.isclose(val_size, 0.0):
        # Support train/test-only workflows while preserving return signature.
        X_val = X_temp.iloc[0:0].copy()
        y_val = y_temp.iloc[0:0].copy()
        X_train = X_temp.reset_index(drop=True)
        y_train = y_temp.reset_index(drop=True)
        return X_train, X_val, X_test.reset_index(drop=True), y_train, y_val, y_test.reset_index(
            drop=True
        )

    val_fraction = val_size / (train_size + val_size)
    stratify_temp = y_temp if stratify is not None else None

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=val_fraction,
        random_state=random_state,
        stratify=stratify_temp,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def prepare_classification_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Target: Attrition encoded as 0/1 (1 = positive / attrition)."""
    data = clean_data(df)
    if "Attrition" not in data.columns:
        raise KeyError("Expected column 'Attrition' in dataset.")

    attr = data["Attrition"].astype(str).str.strip().str.lower()
    if attr.isin(["yes", "no"]).all():
        y = attr.map({"yes": 1, "no": 0})
    else:
        uniques = sorted(attr.unique())
        if len(uniques) != 2:
            raise ValueError(f"Attrition must be binary; got values: {uniques}")
        # Map alphabetically first label to 0, second to 1
        y = attr.map({uniques[0]: 0, uniques[1]: 1})
    X = data.drop(columns=["Attrition"])
    return X, y.astype(int)


def prepare_regression_xy(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Target: MonthlyIncome; features exclude target."""
    data = clean_data(df)
    if "MonthlyIncome" not in data.columns:
        raise KeyError("Expected column 'MonthlyIncome' in dataset.")
    y = pd.to_numeric(data["MonthlyIncome"], errors="coerce")
    X = data.drop(columns=["MonthlyIncome"])
    # Rows with invalid target
    valid = y.notna()
    X = X.loc[valid].reset_index(drop=True)
    y = y.loc[valid].reset_index(drop=True)
    return X, y


def fit_transform_preprocessor(
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit on train only; transform val and test."""
    X_tr = preprocessor.fit_transform(X_train)
    X_va = preprocessor.transform(X_val)
    X_te = preprocessor.transform(X_test)
    return X_tr, X_va, X_te
