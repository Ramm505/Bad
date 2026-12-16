"""Bad Debt Prediction - Task 4 Customer Lookup App.

Expected project layout:

Task4_App/
├── app.py
├── model_artifacts/
│   ├── task4_bad_debt_model_bundle.joblib
│   └── task4_preprocessing.py
└── customer_data/
    └── task4_customer_feature_store.joblib

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

import importlib.util
import hmac
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ---------------------------------------------------------------------
# Application configuration
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="Bad Debt Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "model_artifacts"
DATA_DIR = APP_DIR / "customer_data"

MODEL_BUNDLE_PATH = MODEL_DIR / "task4_bad_debt_model_bundle.joblib"
PREPROCESSING_PATH = MODEL_DIR / "task4_preprocessing.py"
CUSTOMER_STORE_PATH = DATA_DIR / "task4_customer_feature_store.joblib"
CUSTOMER_ID_COLUMN = "Customer"


# ---------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------

st.markdown(
    """
    <style>
      .main .block-container {padding-top: 2rem; padding-bottom: 2.5rem; max-width: 1100px;}
      .app-subtitle {color: #64748b; font-size: 1rem; margin-top: -0.6rem;}
      .result-card {padding: 1.1rem 1.2rem; border-radius: 12px; margin: 0.5rem 0 1rem 0;}
      .good-card {background: #ecfdf5; border: 1px solid #86efac; color: #166534;}
      .bad-card {background: #fef2f2; border: 1px solid #fca5a5; color: #991b1b;}
      .muted-note {color: #64748b; font-size: 0.85rem;}
      div[data-testid="stMetric"] {background: #f8fafc; padding: 0.8rem; border-radius: 10px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Basic access protection for hosted deployment
# ---------------------------------------------------------------------

def require_app_password() -> None:
    """Require a deployment secret before exposing customer lookups.

    Configure APP_ACCESS_PASSWORD in Railway Variables (or your local
    environment). The password is never stored in the source code.
    """
    expected_password = os.environ.get("APP_ACCESS_PASSWORD", "")

    if not expected_password:
        st.error("Application access is not configured.")
        st.info(
            "Set APP_ACCESS_PASSWORD in the service environment variables "
            "before enabling customer lookups."
        )
        st.stop()

    if st.session_state.get("task4_authenticated", False):
        left, right = st.columns([5, 1])
        with right:
            if st.button("Log out", use_container_width=True):
                st.session_state["task4_authenticated"] = False
                st.rerun()
        return

    st.title("🔐 Bad Debt Prediction – Sign in")
    st.write("This application contains customer-level information. Sign in to continue.")

    with st.form("task4_login_form", clear_on_submit=True):
        entered_password = st.text_input(
            "Application password",
            type="password",
            autocomplete="current-password",
        )
        login_submitted = st.form_submit_button(
            "Sign in",
            type="primary",
            use_container_width=True,
        )

    if login_submitted:
        if hmac.compare_digest(entered_password, expected_password):
            st.session_state["task4_authenticated"] = True
            st.rerun()
        else:
            st.error("Incorrect password. Please try again.")

    st.stop()


# ---------------------------------------------------------------------
# Load model and preprocessing function
# ---------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading prediction model...")
def load_model_assets() -> tuple[dict[str, Any], Any]:
    required_paths = [MODEL_BUNDLE_PATH, PREPROCESSING_PATH]
    missing_paths = [str(path) for path in required_paths if not path.is_file()]
    if missing_paths:
        raise FileNotFoundError(
            "Required model files are missing:\n" + "\n".join(missing_paths)
        )

    bundle = joblib.load(MODEL_BUNDLE_PATH)

    spec = importlib.util.spec_from_file_location(
        "task4_preprocessing",
        PREPROCESSING_PATH,
    )
    if spec is None or spec.loader is None:
        raise ImportError("Could not load task4_preprocessing.py")

    preprocessing_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(preprocessing_module)

    required_bundle_keys = [
        "estimator",
        "model_name",
        "feature_columns",
        "numerical_columns",
        "categorical_columns",
        "encoded_feature_names",
        "threshold",
    ]
    missing_keys = [key for key in required_bundle_keys if key not in bundle]
    if missing_keys:
        raise KeyError(f"Model bundle is missing keys: {missing_keys}")

    if bundle["model_name"] != "XGBoost":
        raise ValueError(
            f"Expected the saved XGBoost model, found {bundle['model_name']!r}."
        )

    if len(bundle["feature_columns"]) != 217:
        raise ValueError(
            "The saved model bundle does not contain the expected 217 features."
        )

    if not np.isclose(float(bundle["threshold"]), 0.50):
        raise ValueError(
            f"Expected classification threshold 0.50; found {bundle['threshold']}."
        )

    if not hasattr(preprocessing_module, "predict_customer_records"):
        raise AttributeError(
            "task4_preprocessing.py does not define predict_customer_records()."
        )

    return bundle, preprocessing_module


@st.cache_data(show_spinner="Loading customer lookup data...")
def load_customer_store() -> pd.DataFrame:
    if not CUSTOMER_STORE_PATH.is_file():
        raise FileNotFoundError(
            f"Customer feature store not found: {CUSTOMER_STORE_PATH}"
        )

    customer_df = joblib.load(CUSTOMER_STORE_PATH)

    if not isinstance(customer_df, pd.DataFrame):
        raise TypeError("The customer feature store must be a pandas DataFrame.")

    if CUSTOMER_ID_COLUMN not in customer_df.columns:
        raise KeyError(
            f"Customer feature store is missing {CUSTOMER_ID_COLUMN!r}."
        )

    if customer_df[CUSTOMER_ID_COLUMN].isna().any():
        raise ValueError("The customer feature store contains missing Customer IDs.")

    if customer_df[CUSTOMER_ID_COLUMN].duplicated().any():
        raise ValueError(
            "The customer feature store contains duplicate Customer IDs. "
            "Resolve duplicates before using the app."
        )

    return customer_df


# ---------------------------------------------------------------------
# Customer ID parsing and prediction
# ---------------------------------------------------------------------

def parse_customer_id(raw_value: str, id_series: pd.Series) -> Any:
    """Parse user-entered ID to the same basic type as the stored ID column."""
    value = raw_value.strip()
    if not value:
        raise ValueError("Enter a Customer ID.")

    if pd.api.types.is_integer_dtype(id_series.dtype):
        # Customer IDs in this project are stored as integers.
        try:
            numeric_value = float(value)
        except ValueError as exc:
            raise ValueError("Enter a numeric Customer ID.") from exc
        if not np.isfinite(numeric_value) or not numeric_value.is_integer():
            raise ValueError("Customer ID must be a whole number.")
        return int(numeric_value)

    if pd.api.types.is_float_dtype(id_series.dtype):
        try:
            numeric_value = float(value)
        except ValueError as exc:
            raise ValueError("Enter a numeric Customer ID.") from exc
        if not np.isfinite(numeric_value):
            raise ValueError("Customer ID must be a valid number.")
        return numeric_value

    return value


def predict_one_customer(
    customer_row: pd.DataFrame,
    model_bundle: dict[str, Any],
    preprocessing_module: Any,
) -> dict[str, Any]:
    prediction_df = preprocessing_module.predict_customer_records(
        customer_row,
        model_bundle,
    )

    if not isinstance(prediction_df, pd.DataFrame) or len(prediction_df) != 1:
        raise RuntimeError("The prediction function did not return exactly one result.")

    result = prediction_df.iloc[0]
    raw_risk = float(result["Raw_Risk_Score"])
    threshold = float(model_bundle["threshold"])

    if not np.isfinite(raw_risk) or not 0.0 <= raw_risk <= 1.0:
        raise ValueError(f"Model returned an invalid risk score: {raw_risk}")

    # Use the saved threshold rule: Bad if raw risk >= threshold.
    classification = "Bad Customer" if raw_risk >= threshold else "Good Customer"

    # Apply the instructor's requested score-to-percentage formulas.
    good_percentage = (1.0 - raw_risk) * 100.0
    bad_percentage = raw_risk * 100.0

    return {
        "customer_id": result.get(CUSTOMER_ID_COLUMN, customer_row.iloc[0][CUSTOMER_ID_COLUMN]),
        "raw_risk": raw_risk,
        "classification": classification,
        "good_percentage": good_percentage,
        "bad_percentage": bad_percentage,
        "threshold": threshold,
    }


# Protect all customer lookup and model operations.
require_app_password()


# ---------------------------------------------------------------------
# Main dashboard
# ---------------------------------------------------------------------

st.title("📊 Bad Debt Prediction System")
st.markdown(
    '<p class="app-subtitle">Customer-level risk screening using the validated Task 3 XGBoost model.</p>',
    unsafe_allow_html=True,
)
st.divider()

try:
    model_bundle, preprocessing_module = load_model_assets()
    customer_store = load_customer_store()
except Exception as exc:  # Display actionable setup errors in the UI.
    st.error("The application could not load its model or customer data.")
    st.code(str(exc))
    st.info(
        "Check the project folder structure and ensure the model bundle, "
        "preprocessing module, and customer feature store are present."
    )
    st.stop()

with st.container():
    st.subheader("Customer lookup")
    st.write(
        "Enter a Customer ID to retrieve the customer's prepared features "
        "and calculate a Good/Bad risk classification."
    )

    with st.form("customer_lookup_form", clear_on_submit=False):
        customer_id_text = st.text_input(
            "Customer ID",
            placeholder="Enter Customer ID",
            help="Enter the Customer ID exactly as supplied in the source dataset.",
        )
        submitted = st.form_submit_button(
            "Check customer risk",
            type="primary",
            use_container_width=True,
        )

if submitted:
    try:
        customer_id = parse_customer_id(
            customer_id_text,
            customer_store[CUSTOMER_ID_COLUMN],
        )

        matched_rows = customer_store.loc[
            customer_store[CUSTOMER_ID_COLUMN] == customer_id
        ]

        if matched_rows.empty:
            st.warning(
                "Customer ID was not found in the available customer dataset. "
                "Check the ID and try again."
            )
        elif len(matched_rows) != 1:
            st.error(
                "More than one record was found for this Customer ID. "
                "The application requires one unique customer record."
            )
        else:
            with st.spinner("Calculating customer risk..."):
                result = predict_one_customer(
                    matched_rows,
                    model_bundle,
                    preprocessing_module,
                )

            st.divider()
            st.subheader("Prediction result")

            if result["classification"] == "Good Customer":
                st.markdown(
                    """
                    <div class="result-card good-card">
                      <h2 style="margin:0;">🟢 Good Customer</h2>
                      <p style="margin:0.35rem 0 0 0;">The raw risk score is below the classification threshold.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                    <div class="result-card bad-card">
                      <h2 style="margin:0;">🔴 Bad Customer</h2>
                      <p style="margin:0.35rem 0 0 0;">The raw risk score meets or exceeds the classification threshold.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.caption(f"Customer ID: {result['customer_id']}")

            metric1, metric2, metric3 = st.columns(3)
            metric1.metric(
                "Raw risk score",
                f"{result['raw_risk']:.4f}",
            )
            metric2.metric(
                "Good profile score",
                f"{result['good_percentage']:.2f}%",
            )
            metric3.metric(
                "Bad profile score",
                f"{result['bad_percentage']:.2f}%",
            )

            st.progress(
                min(max(result["raw_risk"], 0.0), 1.0),
                text=f"Raw risk score: {result['raw_risk']:.2%}",
            )

            st.caption(
                f"Classification threshold: {result['threshold']:.2f} "
                "(Good below threshold; Bad at or above threshold)."
            )

            with st.expander("How are the displayed percentages calculated?"):
                st.write(
                    "Good profile score = (1 − raw risk score) × 100. "
                    "Bad profile score = raw risk score × 100."
                )
                st.caption(
                    "These are score-derived display percentages requested for this project; "
                    "they are not separately calibrated confidence probabilities."
                )

    except ValueError as exc:
        st.warning(str(exc))
    except Exception as exc:
        st.error("Prediction could not be completed.")
        st.code(str(exc))

st.divider()
st.caption(
    "Model: XGBoost | Feature set: All Features (217 encoded inputs) | "
    "Threshold: 0.50"
)
st.markdown(
    '<p class="muted-note">Decision-support demonstration only. A model prediction should not be used as the sole basis for rejecting a customer or making an adverse credit decision.</p>',
    unsafe_allow_html=True,
)
