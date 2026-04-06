from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is on sys.path so `src` is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import io

import pandas as pd
import streamlit as st

from src.config import FEATURE_SCHEMA_PATH, MODEL_PATH
from src.predict import load_feature_schema, load_model, predict_single


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def render_missing_model_message() -> None:
    st.error("Trained model not found.")
    st.info(
        "Place the dataset CSV in `data/raw/` and train the model first:\n\n"
        "```bash\npython -m src.train\n```"
    )


def build_single_prediction_form(schema: dict) -> dict:
    numeric_features = schema["numeric_features"]
    categorical_features = schema["categorical_features"]

    with st.form("loan_application_form"):
        st.subheader("Applicant Details")

        col1, col2 = st.columns(2)
        with col1:
            cibil = st.slider("CIBIL Score", min_value=300, max_value=900, value=700, step=1)
            income = st.number_input("Annual Income (₹)", min_value=0, value=500_000, step=10_000)
            loan_amt = st.number_input("Loan Amount (₹)", min_value=0, value=2_000_000, step=50_000)
            loan_term = st.slider("Loan Term (months)", min_value=1, max_value=360, value=120, step=1)
            education = st.selectbox("Education", categorical_features["education"])
        with col2:
            res_assets = st.number_input("Residential Asset Value (₹)", min_value=0, value=3_000_000, step=100_000)
            com_assets = st.number_input("Commercial Asset Value (₹)", min_value=0, value=0, step=100_000)
            lux_assets = st.number_input("Luxury Asset Value (₹)", min_value=0, value=0, step=100_000)
            bank_assets = st.number_input("Bank Asset Value (₹)", min_value=0, value=500_000, step=50_000)
            self_employed = st.selectbox("Self Employed", categorical_features["self_employed"])

        submitted = st.form_submit_button("Predict", use_container_width=True)

    if not submitted:
        return {}

    return {
        numeric_features[0]: cibil,
        numeric_features[1]: income,
        numeric_features[2]: loan_amt,
        numeric_features[3]: loan_term,
        numeric_features[4]: res_assets,
        numeric_features[5]: com_assets,
        numeric_features[6]: lux_assets,
        numeric_features[7]: bank_assets,
        "education": education,
        "self_employed": self_employed,
    }


def render_single_prediction(model, payload: dict) -> None:
    result = predict_single(model, payload)
    approved = result["prediction"] == 1
    label = "Approved" if approved else "Rejected"
    probabilities = result.get("probabilities", [])
    p_approve = probabilities[1] if len(probabilities) > 1 else None

    if approved:
        st.success(f"Prediction: **{label}**")
    else:
        st.error(f"Prediction: **{label}**")

    if p_approve is not None:
        st.progress(p_approve, text=f"Approval probability: {p_approve:.1%}")

    with st.expander("Input summary"):
        summary = pd.DataFrame([payload]).T.rename(columns={0: "Value"})
        summary["Value"] = summary["Value"].astype(str)
        st.dataframe(summary)


def render_batch_section(model, schema: dict) -> None:
    st.subheader("Batch Prediction (CSV Upload)")
    st.caption(
        "Upload a CSV with the same columns as the training data "
        f"(no `loan_status` column required). "
        f"Expected numeric columns: {', '.join(schema['numeric_features'])}."
    )

    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded is None:
        return

    try:
        batch_df = pd.read_csv(uploaded)
        batch_df.columns = [c.strip() for c in batch_df.columns]
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        return

    # Validate required columns
    required = set(schema["numeric_features"] + list(schema["categorical_features"].keys()))
    missing = required - set(batch_df.columns)
    if missing:
        st.error(f"CSV is missing required columns: {', '.join(sorted(missing))}")
        return

    try:
        feature_df = batch_df[list(required)]
        preds = model.predict(feature_df)
        labels = ["Approved" if p == 1 else "Rejected" for p in preds]
        result_df = batch_df.copy()
        result_df["prediction"] = labels
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(feature_df)[:, 1]
            result_df["approval_probability"] = proba.round(4)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        return

    st.success(f"Processed {len(result_df)} rows.")
    approved_count = (result_df["prediction"] == "Approved").sum()
    st.write(f"Approved: **{approved_count}** / {len(result_df)}  ({approved_count/len(result_df):.1%})")
    st.dataframe(result_df, use_container_width=True)

    csv_bytes = result_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download predictions CSV",
        data=csv_bytes,
        file_name="batch_predictions.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="Loan Approval Predictor",
        page_icon=":bar_chart:",
        layout="centered",
    )
    st.title("Loan Approval Prediction")
    st.caption(
        "A machine learning mini-project — Binary classification using a trained "
        "Random Forest pipeline."
    )

    if not MODEL_PATH.exists() or not FEATURE_SCHEMA_PATH.exists():
        render_missing_model_message()
        return

    schema = load_feature_schema(FEATURE_SCHEMA_PATH)
    model = load_model(MODEL_PATH)

    tab_single, tab_batch, tab_about = st.tabs(["Single Prediction", "Batch CSV", "About"])

    with tab_single:
        payload = build_single_prediction_form(schema)
        if payload:
            render_single_prediction(model, payload)

    with tab_batch:
        render_batch_section(model, schema)

    with tab_about:
        st.markdown(
            """
            ### About this app

            This demo app uses a **Random Forest classifier** trained on the
            Loan Approval Prediction dataset.

            The model predicts whether a loan application will be **Approved** or
            **Rejected** based on the applicant's financial profile.

            **Features used:**
            - CIBIL credit score
            - Annual income
            - Loan amount and term
            - Residential, commercial, luxury, and bank asset values
            - Education level and employment type

            **Pipeline:** All preprocessing (imputation, scaling, encoding) is
            encapsulated in the saved `scikit-learn` pipeline — no manual
            transformation is applied here.

            **Model trained with:** `python -m src.train`

            ---

            **Author:** Abdelhakim LASRI
            """
        )


if __name__ == "__main__":
    main()
