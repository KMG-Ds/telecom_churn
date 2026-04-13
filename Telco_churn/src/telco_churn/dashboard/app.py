"""Production-style Streamlit dashboard for Telco churn predictions via FastAPI."""

from __future__ import annotations

from io import BytesIO

import pandas as pd
import streamlit as st

from telco_churn.dashboard.api_client import ServingApiClient

REQUIRED_FEATURES = [
    "gender",
    "senior_citizen",
    "partner",
    "dependents",
    "tenure_months",
    "phone_service",
    "multiple_lines",
    "internet_service",
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
    "contract",
    "paperless_billing",
    "payment_method",
    "monthly_charges",
    "total_charges",
]

CATEGORICAL_OPTIONS = {
    "gender": ["Female", "Male"],
    "senior_citizen": [0, 1],
    "partner": ["No", "Yes"],
    "dependents": ["No", "Yes"],
    "phone_service": ["No", "Yes"],
    "multiple_lines": ["No", "Yes", "No phone service"],
    "internet_service": ["DSL", "Fiber optic", "No"],
    "online_security": ["No", "Yes", "No internet service"],
    "online_backup": ["No", "Yes", "No internet service"],
    "device_protection": ["No", "Yes", "No internet service"],
    "tech_support": ["No", "Yes", "No internet service"],
    "streaming_tv": ["No", "Yes", "No internet service"],
    "streaming_movies": ["No", "Yes", "No internet service"],
    "contract": ["Month-to-month", "One year", "Two year"],
    "paperless_billing": ["No", "Yes"],
    "payment_method": [
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ],
}


def _risk_segment(prob: float) -> str:
    if prob >= 0.7:
        return "High"
    if prob >= 0.4:
        return "Medium"
    return "Low"


def _render_risk_badge(prob: float) -> None:
    seg = _risk_segment(prob)
    if seg == "High":
        st.error(f"Risk level: {seg}")
    elif seg == "Medium":
        st.warning(f"Risk level: {seg}")
    else:
        st.success(f"Risk level: {seg}")


def _render_header() -> None:
    st.set_page_config(page_title="Telco Churn Dashboard", page_icon="-", layout="wide")
    st.title("Telco Customer Churn Dashboard")
    st.caption("Business-friendly churn scoring via FastAPI (`/predict` and `/predict_batch`).")


def _sidebar_api_settings() -> str:
    st.sidebar.header("API connection")
    api_url = st.sidebar.text_input("FastAPI base URL", value="http://localhost:8000")
    st.sidebar.caption("Endpoints: /health, /ready, /predict, /predict_batch")
    return api_url


def _render_api_status(client: ServingApiClient) -> None:
    st.subheader("Service status")
    status = client.status()
    c1, c2, c3 = st.columns(3)
    c1.metric("Health", "OK" if status.health_ok else "Unavailable")
    c2.metric("Readiness", "Ready" if status.ready_ok else "Not ready")
    c3.metric("Model", (status.ready_payload or {}).get("model_name", "N/A"))

    if status.error:
        st.error(f"API unavailable: {status.error}")
    elif not status.health_ok:
        st.error("Health check failed. Start FastAPI and verify base URL.")
    elif not status.ready_ok:
        st.warning("Model not ready yet.")


def _single_prediction_form(client: ServingApiClient) -> None:
    st.subheader("Single customer prediction")
    st.caption("Enter one customer profile and call the serving API.")

    with st.form("single_predict_form"):
        st.markdown("### Customer profile")
        p1, p2 = st.columns(2)
        gender = p1.selectbox("Gender", CATEGORICAL_OPTIONS["gender"])
        senior_citizen = int(p1.selectbox("Senior citizen", CATEGORICAL_OPTIONS["senior_citizen"]))
        partner = p2.selectbox("Partner", CATEGORICAL_OPTIONS["partner"])
        dependents = p2.selectbox("Dependents", CATEGORICAL_OPTIONS["dependents"])
        tenure_months = int(st.number_input("Tenure (months)", min_value=0, value=12, step=1))

        st.markdown("### Services")
        s1, s2, s3 = st.columns(3)
        phone_service = s1.selectbox("Phone service", CATEGORICAL_OPTIONS["phone_service"])
        multiple_lines = s1.selectbox("Multiple lines", CATEGORICAL_OPTIONS["multiple_lines"])
        internet_service = s2.selectbox("Internet service", CATEGORICAL_OPTIONS["internet_service"])
        online_security = s2.selectbox("Online security", CATEGORICAL_OPTIONS["online_security"])
        online_backup = s2.selectbox("Online backup", CATEGORICAL_OPTIONS["online_backup"])
        device_protection = s3.selectbox("Device protection", CATEGORICAL_OPTIONS["device_protection"])
        tech_support = s3.selectbox("Tech support", CATEGORICAL_OPTIONS["tech_support"])
        streaming_tv = s3.selectbox("Streaming TV", CATEGORICAL_OPTIONS["streaming_tv"])
        streaming_movies = s3.selectbox("Streaming movies", CATEGORICAL_OPTIONS["streaming_movies"])

        st.markdown("### Billing and contract")
        b1, b2 = st.columns(2)
        contract = b1.selectbox("Contract", CATEGORICAL_OPTIONS["contract"])
        paperless_billing = b1.selectbox("Paperless billing", CATEGORICAL_OPTIONS["paperless_billing"])
        payment_method = b2.selectbox("Payment method", CATEGORICAL_OPTIONS["payment_method"])
        monthly_charges = float(b2.number_input("Monthly charges", min_value=0.0, value=70.0, step=0.1))
        total_charges = float(b2.number_input("Total charges", min_value=0.0, value=1200.0, step=0.1))

        submit = st.form_submit_button("Predict churn risk", use_container_width=True)

    if not submit:
        return

    payload = {
        "gender": gender,
        "senior_citizen": senior_citizen,
        "partner": partner,
        "dependents": dependents,
        "tenure_months": tenure_months,
        "phone_service": phone_service,
        "multiple_lines": multiple_lines,
        "internet_service": internet_service,
        "online_security": online_security,
        "online_backup": online_backup,
        "device_protection": device_protection,
        "tech_support": tech_support,
        "streaming_tv": streaming_tv,
        "streaming_movies": streaming_movies,
        "contract": contract,
        "paperless_billing": paperless_billing,
        "payment_method": payment_method,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
    }

    try:
        pred = client.predict_one(payload)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Prediction request failed: {exc}")
        return

    prob = float(pred["churn_probability"])
    label = int(pred["predicted_label"])
    threshold = float(pred["threshold_used"])

    _render_risk_badge(prob)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Churn probability", f"{prob:.3f}")
    c2.metric("Predicted label", "Churn" if label == 1 else "No churn")
    c3.metric("Threshold used", f"{threshold:.2f}")
    c4.metric("Model name", str(pred.get("model_name", "N/A")))

    with st.expander("Raw API response"):
        st.json(pred)


def _load_tabular_file(uploaded_file) -> pd.DataFrame:
    name = (uploaded_file.name or "").lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(uploaded_file)
    raise ValueError("Unsupported file type. Upload CSV or XLSX.")


def _validate_batch_columns(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    st.markdown("### Filters")
    f1, f2, f3 = st.columns(3)

    contracts = sorted(out["contract"].dropna().astype(str).unique().tolist()) if "contract" in out.columns else []
    selected_contracts = f1.multiselect("Contract", contracts, default=contracts)
    if contracts and selected_contracts:
        out = out[out["contract"].astype(str).isin(selected_contracts)]

    methods = sorted(out["payment_method"].dropna().astype(str).unique().tolist()) if "payment_method" in out.columns else []
    selected_methods = f2.multiselect("Payment method", methods, default=methods)
    if methods and selected_methods:
        out = out[out["payment_method"].astype(str).isin(selected_methods)]

    if "tenure_months" in out.columns and len(out) > 0:
        min_t = int(pd.to_numeric(out["tenure_months"], errors="coerce").fillna(0).min())
        max_t = int(pd.to_numeric(out["tenure_months"], errors="coerce").fillna(0).max())
        t_range = f3.slider("Tenure (months)", min_t, max_t, (min_t, max_t))
        out = out[(out["tenure_months"] >= t_range[0]) & (out["tenure_months"] <= t_range[1])]

    return out


def _render_kpis(df: pd.DataFrame) -> None:
    if df.empty:
        st.info("No rows after filtering.")
        return

    avg_prob = float(df["churn_probability"].mean())
    churn_count = int(df["predicted_label"].sum())
    churn_rate = float(churn_count / len(df))
    high_risk_count = int((df["churn_probability"] >= 0.7).sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Average churn probability", f"{avg_prob:.3f}")
    c2.metric("Predicted churn count", str(churn_count))
    c3.metric("Predicted churn rate", f"{churn_rate:.1%}")
    c4.metric("High-risk count", str(high_risk_count))


def _render_batch_visuals(df: pd.DataFrame) -> None:
    if df.empty:
        return

    left, right = st.columns(2)

    with left:
        st.markdown("### Probability distribution")
        bins = pd.cut(df["churn_probability"], bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0], include_lowest=True)
        dist = bins.value_counts().sort_index().rename_axis("band").reset_index(name="count")
        st.bar_chart(dist.set_index("band")["count"])

    with right:
        st.markdown("### Risk segment breakdown")
        seg = df.assign(risk_segment=df["churn_probability"].map(_risk_segment))
        seg_counts = seg["risk_segment"].value_counts().rename_axis("risk_segment").reset_index(name="count")
        st.bar_chart(seg_counts.set_index("risk_segment")["count"])

    seg = df.assign(risk_segment=df["churn_probability"].map(_risk_segment))
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Avg churn probability by contract")
        by_contract = seg.groupby("contract", dropna=False)["churn_probability"].mean().sort_values(ascending=False)
        st.bar_chart(by_contract)
    with c2:
        st.markdown("### Avg churn probability by payment method")
        by_pm = seg.groupby("payment_method", dropna=False)["churn_probability"].mean().sort_values(ascending=False)
        st.bar_chart(by_pm)


def _batch_prediction_section(client: ServingApiClient) -> None:
    st.subheader("Batch prediction")
    st.caption("Upload CSV/XLSX with internal business fields, run prediction, review KPIs/charts, download outputs.")

    uploaded = st.file_uploader("Upload batch file", type=["csv", "xlsx", "xls"])
    if uploaded is None:
        st.info("Upload a CSV/XLSX file to begin.")
        return

    try:
        df = _load_tabular_file(uploaded)
        _validate_batch_columns(df)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Invalid file format or schema: {exc}")
        return

    st.markdown("### Input preview")
    st.dataframe(df.head(20), use_container_width=True)

    if not st.button("Run batch prediction", use_container_width=True):
        return

    try:
        rows = df[REQUIRED_FEATURES].to_dict(orient="records")
        preds = client.predict_batch(rows)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Batch prediction failed: {exc}")
        return

    result_df = pd.concat([df.reset_index(drop=True), pd.DataFrame(preds)], axis=1)
    filtered = _apply_filters(result_df)

    _render_kpis(filtered)
    _render_batch_visuals(filtered)

    st.markdown("### Prediction table")
    st.dataframe(filtered, use_container_width=True)

    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    xlsx_buffer = BytesIO()
    with pd.ExcelWriter(xlsx_buffer, engine="openpyxl") as writer:
        filtered.to_excel(writer, index=False, sheet_name="predictions")

    d1, d2 = st.columns(2)
    d1.download_button(
        "Download CSV",
        data=csv_bytes,
        file_name="churn_predictions.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d2.download_button(
        "Download XLSX",
        data=xlsx_buffer.getvalue(),
        file_name="churn_predictions.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )


def run_dashboard() -> None:
    _render_header()
    api_url = _sidebar_api_settings()
    client = ServingApiClient(api_url)

    _render_api_status(client)
    st.divider()

    tab1, tab2 = st.tabs(["Single prediction", "Batch prediction"])
    with tab1:
        _single_prediction_form(client)
    with tab2:
        _batch_prediction_section(client)


if __name__ == "__main__":
    run_dashboard()
