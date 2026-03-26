from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, cast

import joblib
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "model"

ATTRITION_TRAIN_CSV = PROCESSED_DIR / "attrition_train.csv"
INCOME_TRAIN_CSV = PROCESSED_DIR / "income_train.csv"

ATTRITION_PREPROCESSOR = MODEL_DIR / "attrition_preprocessor.joblib"
INCOME_PREPROCESSOR = MODEL_DIR / "income_preprocessor.joblib"


def _existing_best_income_models() -> dict[str, Path]:
    """
    Surface any tuned best models created by the regression notebook, if present.
    """
    out: dict[str, Path] = {}
    if MODEL_DIR.is_dir():
        for p in sorted(MODEL_DIR.glob("monthly_income_best_*.joblib")):
            out[p.stem.replace("monthly_income_best_", "").replace("_", " ").title()] = p
    return out


# Model artifacts for each task type (current notebooks save under ./model as .joblib).
CLASSIFICATION_CHOICES: dict[str, Path] = {
    "Logistic Regression (baseline)": MODEL_DIR / "logistic_regression_baseline.joblib",
}

REGRESSION_CHOICES: dict[str, Path] = {
    "Ridge (baseline)": MODEL_DIR / "ridge_monthly_income_baseline.joblib",
    **_existing_best_income_models(),
}


@st.cache_resource
def load_model(task: str, model_choice: str):
    if task == "classification":
        model_path = CLASSIFICATION_CHOICES.get(model_choice)
    elif task == "regression":
        model_path = REGRESSION_CHOICES.get(model_choice)
    else:
        raise ValueError(f"Unknown task: {task}")

    if model_path is None:
        raise ValueError(f"Unknown model choice: {model_choice} for task={task}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found at: {model_path}")
    return joblib.load(model_path)


def _schema_from_processed_csv(
    csv_path: Path,
    *,
    drop_cols: list[str],
) -> tuple[list[str], list[str], dict[str, float], dict[str, list[str]], dict[str, str]]:
    """
    Build a simple schema from a processed training CSV.

    Processed splits produced by notebooks are already numeric (one-hot + scaling),
    so Streamlit can render a numeric-only form immediately.
    """
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Processed dataset not found at: {csv_path}. "
            "Run `notebooks/01_EDA.ipynb` to generate processed splits."
        )
    df = pd.read_csv(csv_path)
    for c in drop_cols:
        if c not in df.columns:
            raise KeyError(f"Expected column `{c}` in {csv_path.name}")

    X = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()
    non_numeric = X.select_dtypes(exclude=["number"]).columns.tolist()
    if non_numeric:
        raise TypeError(
            f"Processed features should be numeric only, but found non-numeric columns: {non_numeric[:10]}"
        )

    numeric_cols = list(X.columns)
    numeric_defaults = {c: float(pd.to_numeric(X[c], errors="coerce").mean()) for c in numeric_cols}
    categorical_cols: list[str] = []
    categorical_options: dict[str, list[str]] = {}
    categorical_defaults: dict[str, str] = {}
    return numeric_cols, categorical_cols, numeric_defaults, categorical_options, categorical_defaults


@st.cache_resource
def load_preprocessor_artifact(task: Literal["classification", "regression"]) -> dict[str, Any]:
    """
    Loads preprocessing metadata so the UI can be raw/human-friendly while
    still producing the processed feature vector expected by the saved model.
    """
    if task == "regression":
        p = INCOME_PREPROCESSOR
        hint = (
            "Re-run the 'Monthly Income: processed train/test' section in `notebooks/01_EDA.ipynb` "
            "to generate it."
        )
    elif task == "classification":
        p = ATTRITION_PREPROCESSOR
        hint = (
            "Re-run the attrition split/export section in `notebooks/01_EDA.ipynb` "
            "to generate it."
        )
    else:
        raise ValueError(f"Unsupported task for preprocessor artifact: {task}")

    if not p.is_file():
        raise FileNotFoundError(f"Missing preprocessor artifact at: {p}. {hint}")

    art = cast(dict[str, Any], joblib.load(p))
    return art


def add_income_safe_features(df_in: pd.DataFrame) -> pd.DataFrame:
    """
    Must match the feature engineering used in `01_EDA.ipynb` income pipeline.
    """
    df = df_in.copy()

    if "Company Tenure (In Months)" in df.columns:
        df["Company Tenure (In Years)"] = pd.to_numeric(
            df["Company Tenure (In Months)"], errors="coerce"
        ) / 12.0

    if {"Number of Promotions", "Years at Company"}.issubset(df.columns):
        years = pd.to_numeric(df["Years at Company"], errors="coerce").replace(0, 1)
        promos = pd.to_numeric(df["Number of Promotions"], errors="coerce")
        df["Promotion Rate"] = promos / years

    if {"Distance from Home", "Overtime"}.issubset(df.columns):
        overtime_flag = df["Overtime"].map({"Yes": 1, "No": 0}).fillna(0)
        dist = pd.to_numeric(df["Distance from Home"], errors="coerce")
        df["Distance_x_Overtime"] = dist * overtime_flag

    if {"Years at Company", "Company Tenure (In Years)"}.issubset(df.columns):
        y_company = pd.to_numeric(df["Years at Company"], errors="coerce")
        y_tenure = pd.to_numeric(df["Company Tenure (In Years)"], errors="coerce")
        df["Years_vs_Tenure_Gap"] = y_company - y_tenure

    return df


def add_attrition_features(df_in: pd.DataFrame) -> pd.DataFrame:
    """
    Must match the attrition feature engineering used in `01_EDA.ipynb`.
    """
    df = df_in.copy()

    # Tenure in years
    if "Company Tenure (In Months)" in df.columns:
        df["Company Tenure (In Years)"] = pd.to_numeric(
            df["Company Tenure (In Months)"], errors="coerce"
        ) / 12.0

    # Promotion intensity
    if {"Number of Promotions", "Years at Company"}.issubset(df.columns):
        years = pd.to_numeric(df["Years at Company"], errors="coerce").replace(0, 1)
        promos = pd.to_numeric(df["Number of Promotions"], errors="coerce")
        df["Promotion Rate"] = promos / years

    # Income per dependent (allowed: uses Monthly Income as a feature for attrition)
    if {"Monthly Income", "Number of Dependents"}.issubset(df.columns):
        deps = pd.to_numeric(df["Number of Dependents"], errors="coerce")
        income = pd.to_numeric(df["Monthly Income"], errors="coerce")
        df["Income Per Dependent"] = income / (deps + 1)

    # Commute stress proxy
    if {"Distance from Home", "Overtime"}.issubset(df.columns):
        overtime_flag = df["Overtime"].map({"Yes": 1, "No": 0}).fillna(0)
        dist = pd.to_numeric(df["Distance from Home"], errors="coerce")
        df["Distance_x_Overtime"] = dist * overtime_flag

    # Seniority gap
    if {"Years at Company", "Company Tenure (In Years)"}.issubset(df.columns):
        y_company = pd.to_numeric(df["Years at Company"], errors="coerce")
        y_tenure = pd.to_numeric(df["Company Tenure (In Years)"], errors="coerce")
        df["Years_vs_Tenure_Gap"] = y_company - y_tenure

    return df


def preprocess_income_row(raw_row: dict[str, Any], art: dict[str, Any]) -> pd.DataFrame:
    """
    Convert a single raw input row (human-friendly) into the processed feature
    DataFrame expected by the income model.
    """
    raw_num_cols = list(art["raw_num_cols"])
    raw_cat_cols = list(art["raw_cat_cols"])
    processed_feature_cols = list(art["processed_feature_cols"])
    ohe = art["ohe"]
    scaler = art["scaler"]

    # 1-row dataframe from raw inputs
    base_cols = raw_num_cols + raw_cat_cols
    df = pd.DataFrame([{c: raw_row.get(c) for c in base_cols}])

    # Feature engineering
    df = add_income_safe_features(df)

    # Ensure required columns exist (FE may add columns that are in raw_num_cols already)
    for c in raw_num_cols:
        if c not in df.columns:
            df[c] = np.nan
    for c in raw_cat_cols:
        if c not in df.columns:
            df[c] = ""

    # Numeric
    X_num = df[raw_num_cols].copy()
    for c in raw_num_cols:
        X_num[c] = pd.to_numeric(X_num[c], errors="coerce")

    if len(raw_num_cols) > 0:
        X_num_arr = scaler.transform(X_num)
        X_num_df = pd.DataFrame(X_num_arr, columns=raw_num_cols)
    else:
        X_num_df = pd.DataFrame(index=df.index)

    # Categorical
    if len(raw_cat_cols) > 0:
        X_cat_arr = ohe.transform(df[raw_cat_cols])
        X_cat_cols = ohe.get_feature_names_out(raw_cat_cols)
        X_cat_df = pd.DataFrame(X_cat_arr, columns=X_cat_cols)
    else:
        X_cat_df = pd.DataFrame(index=df.index)

    X_proc = pd.concat([X_num_df, X_cat_df], axis=1)

    # Align to expected processed feature columns
    X_proc = X_proc.reindex(columns=processed_feature_cols, fill_value=0.0)
    return X_proc


def preprocess_attrition_row(raw_row: dict[str, Any], art: dict[str, Any]) -> pd.DataFrame:
    """
    Convert a single raw input row (human-friendly) into the processed feature
    DataFrame expected by the attrition model.
    """
    raw_num_cols = list(art["raw_num_cols"])
    raw_cat_cols = list(art["raw_cat_cols"])
    processed_feature_cols = list(art["processed_feature_cols"])
    ohe = art["ohe"]
    scaler = art["scaler"]

    base_cols = raw_num_cols + raw_cat_cols
    df = pd.DataFrame([{c: raw_row.get(c) for c in base_cols}])

    df = add_attrition_features(df)

    for c in raw_num_cols:
        if c not in df.columns:
            df[c] = np.nan
    for c in raw_cat_cols:
        if c not in df.columns:
            df[c] = ""

    X_num = df[raw_num_cols].copy()
    for c in raw_num_cols:
        X_num[c] = pd.to_numeric(X_num[c], errors="coerce")

    if len(raw_num_cols) > 0:
        X_num_arr = scaler.transform(X_num)
        X_num_df = pd.DataFrame(X_num_arr, columns=raw_num_cols)
    else:
        X_num_df = pd.DataFrame(index=df.index)

    if len(raw_cat_cols) > 0:
        X_cat_arr = ohe.transform(df[raw_cat_cols])
        X_cat_cols = ohe.get_feature_names_out(raw_cat_cols)
        X_cat_df = pd.DataFrame(X_cat_arr, columns=X_cat_cols)
    else:
        X_cat_df = pd.DataFrame(index=df.index)

    X_proc = pd.concat([X_num_df, X_cat_df], axis=1)
    X_proc = X_proc.reindex(columns=processed_feature_cols, fill_value=0.0)
    return X_proc


def extract_form_schema(_model) -> tuple[list[str], list[str], dict[str, float], dict[str, list[str]], dict[str, str]]:
    """
    Prefer schema from the fitted preprocessing pipeline (if present).
    Fallback to processed CSV schema for the simplified `.joblib` artifacts.
    """
    if hasattr(_model, "named_steps") and "preprocessor" in getattr(_model, "named_steps", {}):
        pre = _model.named_steps["preprocessor"]
        transformers = {name: (pipe, cols) for name, pipe, cols in pre.transformers_}

        if "num" not in transformers or "cat" not in transformers:
            raise ValueError("Expected both 'num' and 'cat' transformers in pipeline preprocessor.")

        num_pipe, numeric_cols = transformers["num"]
        cat_pipe, categorical_cols = transformers["cat"]

        num_imputer = num_pipe.named_steps["imputer"]
        cat_imputer = cat_pipe.named_steps["imputer"]
        cat_encoder = cat_pipe.named_steps["encoder"]

        numeric_defaults = {
            col: float(val if np.isfinite(val) else 0.0)
            for col, val in zip(numeric_cols, num_imputer.statistics_)
        }
        categorical_defaults = {
            col: str(val)
            for col, val in zip(categorical_cols, cat_imputer.statistics_)
        }
        categorical_options = {
            col: sorted(str(v) for v in cats.tolist())
            for col, cats in zip(categorical_cols, cat_encoder.categories_)
        }

        return (
            list(numeric_cols),
            list(categorical_cols),
            numeric_defaults,
            categorical_options,
            categorical_defaults,
        )

    raise KeyError("preprocessor_not_found")


@st.cache_data
def get_processed_schema(task: Literal["classification", "regression"]):
    if task == "classification":
        # Features = all columns except id + target.
        return _schema_from_processed_csv(
            ATTRITION_TRAIN_CSV, drop_cols=["Employee ID", "Attrition_Binary"]
        )
    if task == "regression":
        # Features = all columns except id + target.
        return _schema_from_processed_csv(INCOME_TRAIN_CSV, drop_cols=["Employee ID", "Monthly Income"])
    raise ValueError(f"Unknown task: {task}")


def main() -> None:
    st.set_page_config(page_title="Employee Analytics Predictor", page_icon="📊", layout="wide")
    st.title("Employee Attrition Predictor")

    classification_tab, regression_tab = st.tabs(
        ["Attrition (Classification)", "Monthly Income (Regression)"]
    )

    with classification_tab:
        model_choice = st.selectbox(
            "Model",
            options=list(CLASSIFICATION_CHOICES.keys()),
            index=0,  # Logistic Regression default (better minority recall)
        )
        st.caption(f"Selected model file: `{CLASSIFICATION_CHOICES[model_choice]}`")

        try:
            model = load_model("classification", model_choice)
            # Prefer human-friendly UI via saved preprocessor artifact.
            try:
                art = load_preprocessor_artifact("classification")
                numeric_cols = list(art["raw_num_cols"])
                categorical_cols = list(art["raw_cat_cols"])
                numeric_defaults = {c: float(art.get("numeric_defaults", {}).get(c, 0.0)) for c in numeric_cols}

                ohe = art["ohe"]
                categorical_options = {
                    col: sorted(str(v) for v in cats.tolist())
                    for col, cats in zip(categorical_cols, ohe.categories_)
                }
                categorical_defaults = {
                    c: str(art.get("categorical_defaults", {}).get(c, (categorical_options[c][0] if categorical_options.get(c) else "")))
                    for c in categorical_cols
                }
                use_artifact_ui = True
            except Exception:
                numeric_cols, categorical_cols, numeric_defaults, categorical_options, categorical_defaults = (
                    get_processed_schema("classification")
                )
                art = None
                use_artifact_ui = False
        except Exception as exc:
            st.error(f"Failed to initialize classification app: {exc}")
            return

        feature_order = numeric_cols + categorical_cols

        st.subheader("Employee Inputs")
        st.write("Provide employee profile details, then click **Predict Attrition Risk**.")

        # Build two balanced columns for a cleaner long form.
        c1, c2 = st.columns(2)
        input_data: dict[str, object] = {}

        for i, col in enumerate(numeric_cols):
            target_col = c1 if i % 2 == 0 else c2
            default_val = numeric_defaults[col]
            with target_col:
                input_data[col] = st.number_input(
                    label=col,
                    value=default_val,
                    step=1.0,
                    format="%.2f",
                    key=f"cls_num_{col}",
                )

        for i, col in enumerate(categorical_cols):
            target_col = c1 if i % 2 == 0 else c2
            options = categorical_options[col]
            default_val = categorical_defaults[col]
            default_idx = options.index(default_val) if default_val in options else 0
            with target_col:
                input_data[col] = st.selectbox(
                    col,
                    options=options,
                    index=default_idx,
                    key=f"cls_cat_{col}",
                )

        # Decision threshold fixed at 0.50 (no UI control).
        threshold = 0.5

        if st.button("Predict Attrition Risk", type="primary"):
            if use_artifact_ui and art is not None:
                row_df = preprocess_attrition_row(input_data, art)
            else:
                row_df = pd.DataFrame([input_data], columns=feature_order)

            pred = int(model.predict(row_df)[0])
            if hasattr(model, "predict_proba"):
                prob = float(model.predict_proba(row_df)[0, 1])
            else:
                prob = float("nan")

            label = "Yes" if (np.isfinite(prob) and prob >= threshold) else ("Yes" if pred == 1 else "No")

            st.subheader("Prediction")
            st.write(f"**Predicted Attrition:** {label}")
            if np.isfinite(prob):
                st.write(f"**Probability (Yes):** {prob:.2%}")
            else:
                st.caption("Probability not available for this model (no `predict_proba`).")

            if label == "Yes":
                st.warning("High attrition risk (threshold = 0.50).")
            else:
                st.success("Lower attrition risk (threshold = 0.50).")

    with regression_tab:
        model_choice = st.selectbox(
            "Model",
            options=list(REGRESSION_CHOICES.keys()),
            index=0,  # Linear Regression default
        )
        st.caption(f"Selected model file: `{REGRESSION_CHOICES[model_choice]}`")

        try:
            model = load_model("regression", model_choice)
            # Prefer human-friendly UI via saved preprocessor artifact.
            try:
                art = load_preprocessor_artifact("regression")
                numeric_cols = list(art["raw_num_cols"])
                categorical_cols = list(art["raw_cat_cols"])
                # Defaults and options from training CSV to keep it realistic
                raw_train = pd.read_csv(INCOME_TRAIN_CSV)
                # Build raw-style defaults from the *raw* columns if available in processed csv (not)
                # Fallback: zeros for numeric, first category for categoricals.
                numeric_defaults = {c: 0.0 for c in numeric_cols}
                # Provide options from fitted OneHotEncoder
                ohe = art["ohe"]
                categorical_options = {
                    col: sorted(str(v) for v in cats.tolist())
                    for col, cats in zip(categorical_cols, ohe.categories_)
                }
                categorical_defaults = {c: (categorical_options[c][0] if categorical_options.get(c) else "") for c in categorical_cols}
                use_artifact_ui = True
            except Exception:
                # Fallback: processed numeric-only UI
                numeric_cols, categorical_cols, numeric_defaults, categorical_options, categorical_defaults = (
                    get_processed_schema("regression")
                )
                art = None
                use_artifact_ui = False
        except Exception as exc:
            st.error(f"Failed to initialize regression app: {exc}")
            return

        feature_order = numeric_cols + categorical_cols

        st.subheader("Employee Inputs")
        st.write("Provide employee profile details, then click **Predict Monthly Income**.")

        c1, c2 = st.columns(2)
        input_data: dict[str, object] = {}

        for i, col in enumerate(numeric_cols):
            target_col = c1 if i % 2 == 0 else c2
            default_val = numeric_defaults[col]
            with target_col:
                input_data[col] = st.number_input(
                    label=col,
                    value=default_val,
                    step=1.0,
                    format="%.2f",
                    key=f"reg_num_{col}",
                )

        for i, col in enumerate(categorical_cols):
            target_col = c1 if i % 2 == 0 else c2
            options = categorical_options[col]
            default_val = categorical_defaults[col]
            default_idx = options.index(default_val) if default_val in options else 0
            with target_col:
                input_data[col] = st.selectbox(
                    col,
                    options=options,
                    index=default_idx,
                    key=f"reg_cat_{col}",
                )

        if st.button("Predict Monthly Income", type="primary"):
            if use_artifact_ui and art is not None:
                row_df = preprocess_income_row(input_data, art)
            else:
                # Numeric-only fallback: already in processed space
                row_df = pd.DataFrame([input_data], columns=feature_order)
            income = float(model.predict(row_df)[0])

            st.subheader("Prediction")
            st.write(f"**Predicted Monthly Income:** ${income:,.2f}")


if __name__ == "__main__":
    main()
