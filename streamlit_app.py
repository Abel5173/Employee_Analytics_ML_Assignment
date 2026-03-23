from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent

# Model artifacts for each task type.
CLASSIFICATION_CHOICES = {
    "Logistic Regression": PROJECT_ROOT / "models" / "logistic_regression_attrition.pkl",
    "Random Forest": PROJECT_ROOT / "models" / "random_forest_attrition.pkl",
}

REGRESSION_CHOICES = {
    "Linear Regression": PROJECT_ROOT / "models" / "linear_regression_income.pkl",
    "Random Forest": PROJECT_ROOT / "models" / "random_forest_income.pkl",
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


def extract_form_schema(_model) -> tuple[list[str], list[str], dict[str, float], dict[str, list[str]], dict[str, str]]:
    """
    Build feature schema directly from the fitted preprocessing pipeline.
    This avoids needing raw CSV data at runtime on Streamlit Cloud.
    """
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


def main() -> None:
    st.set_page_config(page_title="Employee Attrition Predictor", page_icon="📊", layout="wide")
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
        st.caption(f"Selected model file: `{CLASSIFICATION_CHOICES[model_choice].name}`")

        try:
            model = load_model("classification", model_choice)
            numeric_cols, categorical_cols, numeric_defaults, categorical_options, categorical_defaults = (
                extract_form_schema(model)
            )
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

        # Convert probability -> Yes/No label.
        # For the RandomForest baseline, a lower threshold (around 0.2) usually improves recall for "Yes".
        default_threshold = 0.5 if model_choice == "Logistic Regression" else 0.20
        threshold = st.slider(
            "Decision threshold for Attrition (Probability >= threshold => Yes)",
            min_value=0.01,
            max_value=0.99,
            value=float(default_threshold),
            step=0.01,
        )

        if st.button("Predict Attrition Risk", type="primary"):
            row_df = pd.DataFrame([input_data], columns=feature_order)
            pred = int(model.predict(row_df)[0])
            prob = float(model.predict_proba(row_df)[0, 1])

            label = "Yes" if prob >= threshold else "No"

            st.subheader("Prediction")
            st.write(f"**Predicted Attrition:** {label}")
            st.write(f"**Probability (Yes):** {prob:.2%}")

            if label == "Yes":
                st.warning(f"High attrition risk according to threshold ({threshold:.2f}).")
            else:
                st.success(f"Lower attrition risk according to threshold ({threshold:.2f}).")

    with regression_tab:
        model_choice = st.selectbox(
            "Model",
            options=list(REGRESSION_CHOICES.keys()),
            index=0,  # Linear Regression default
        )
        st.caption(f"Selected model file: `{REGRESSION_CHOICES[model_choice].name}`")

        try:
            model = load_model("regression", model_choice)
            numeric_cols, categorical_cols, numeric_defaults, categorical_options, categorical_defaults = (
                extract_form_schema(model)
            )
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
            row_df = pd.DataFrame([input_data], columns=feature_order)
            income = float(model.predict(row_df)[0])

            st.subheader("Prediction")
            st.write(f"**Predicted Monthly Income:** ${income:,.2f}")


if __name__ == "__main__":
    main()
