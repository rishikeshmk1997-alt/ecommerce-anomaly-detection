import streamlit as st
import requests
import pandas as pd
import json

API_BASE_URL = "http://localhost:8000"

st.set_page_config(
    page_title="Anomaly Detection System",
    page_icon="🔍",
    layout="wide",
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .result-fraud {
        background-color: #ffcccc;
        border-left: 5px solid #ff0000;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .result-normal {
        background-color: #ccffcc;
        border-left: 5px solid #00cc00;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


def check_api_health():
    try:
        r = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return r.json()
    except requests.ConnectionError:
        return None


def call_predict(transaction_data: dict, model_type: str = "isolation_forest"):
    try:
        r = requests.post(
            f"{API_BASE_URL}/predict",
            json=transaction_data,
            params={"model_type": model_type},
            timeout=30,
        )
        if r.status_code == 200:
            return r.json(), None
        else:
            return None, r.json().get("detail", "Unknown error")
    except requests.ConnectionError:
        return None, "Cannot connect to API. Is the FastAPI server running?"
    except Exception as e:
        return None, str(e)


def call_train(model_type: str = "isolation_forest"):
    try:
        r = requests.post(
            f"{API_BASE_URL}/train",
            params={"model_type": model_type},
            timeout=300,
        )
        if r.status_code == 200:
            return r.json(), None
        else:
            return None, r.json().get("detail", "Unknown error")
    except requests.ConnectionError:
        return None, "Cannot connect to API. Is the FastAPI server running?"
    except Exception as e:
        return None, str(e)


with st.sidebar:
    st.header("⚙️ Settings")

    model_type = st.selectbox(
        "Select Model",
        ["isolation_forest", "lstm"],
        index=0,
        help="Choose which model to use for prediction",
    )

    st.divider()

    st.subheader("🏥 API Status")
    health = check_api_health()
    if health:
        st.success(f"API is running (v{health.get('api_version', '?')})")
        models = health.get("models_loaded", {})
        for name, status in models.items():
            icon = "✅" if status == "loaded" else "❌"
            st.text(f"  {icon} {name}: {status}")
    else:
        st.error("API is offline. Start the FastAPI server first.")

    st.divider()

    st.subheader("🎓 Train Model")
    if st.button("Train Model", type="primary", use_container_width=True):
        with st.spinner(f"Training {model_type}... This may take a minute."):
            result, error = call_train(model_type)
        if error:
            st.error(f"Training failed: {error}")
        else:
            st.success(f"Training complete!")
            if result.get("metrics"):
                st.json(result["metrics"])


st.markdown('<div class="main-header">🔍 Transaction Anomaly Detection</div>', unsafe_allow_html=True)
st.caption("Enter transaction details below and check if it's potentially fraudulent.")

col_input, col_result = st.columns([1, 1])

with col_input:
    st.subheader("📝 Transaction Input")

    time_val = st.number_input("Time (seconds since first transaction)", value=0.0, step=1.0)
    amount_val = st.number_input("Amount ($)", value=100.0, min_value=0.0, step=0.01)

    with st.expander("🔧 Advanced: PCA Features (V1–V28)", expanded=False):
        st.caption("These are PCA-transformed features. Use 0.0 for quick testing, or paste real values from the dataset.")

        v_features = {}
        v_cols = st.columns(4)
        for i in range(1, 29):
            col_idx = (i - 1) % 4
            with v_cols[col_idx]:
                v_features[f"V{i}"] = st.number_input(
                    f"V{i}", value=0.0, step=0.01, key=f"v{i}",
                    label_visibility="visible",
                )

    st.divider()
    st.caption("💡 Or load a sample from the dataset:")

    sample_type = st.radio(
        "Sample type",
        ["Normal Transaction", "Fraudulent Transaction"],
        horizontal=True,
    )

    if st.button("Load Sample", use_container_width=True):
        try:
            df = pd.read_csv("data/creditcard.csv")
            if sample_type == "Fraudulent Transaction":
                sample = df[df["Class"] == 1].sample(1).iloc[0]
            else:
                sample = df[df["Class"] == 0].sample(1).iloc[0]

            cols = ["Time", "Amount"] + [f"V{i}" for i in range(1, 29)]
            loaded = {c: float(sample[c]) for c in cols}
            st.session_state["loaded_transaction"] = loaded
            st.session_state["loaded_class"] = int(sample["Class"])
            st.rerun()
        except FileNotFoundError:
            st.error("Dataset not found at data/creditcard.csv")

    if "loaded_transaction" in st.session_state:
        transaction = st.session_state["loaded_transaction"]
        label = st.session_state.get("loaded_class", -1)
        label_str = "FRAUD" if label == 1 else "NORMAL"
        st.info(f"📋 Loaded sample — Amount: ${transaction['Amount']:.2f}, Class: {label} ({label_str})")
    else:
        transaction = {"Time": time_val, "Amount": amount_val}
        transaction.update(v_features)

    st.divider()
    predict_clicked = st.button("🔍 Predict Anomaly", type="primary", use_container_width=True)

    if predict_clicked:
        with st.spinner("Analyzing transaction..."):
            result, error = call_predict(transaction, model_type)

        if error:
            st.session_state["prediction_result"] = None
            st.session_state["prediction_error"] = error
        else:
            st.session_state["prediction_result"] = result
            st.session_state["prediction_error"] = None

        if "loaded_transaction" in st.session_state:
            del st.session_state["loaded_transaction"]
        if "loaded_class" in st.session_state:
            del st.session_state["loaded_class"]

with col_result:
    st.subheader("📊 Prediction Result")

    result = st.session_state.get("prediction_result")
    error = st.session_state.get("prediction_error")

    if error:
        st.error(f"❌ Prediction failed: {error}")
    elif result:
        is_fraud = result["is_fraud"]
        score = result["anomaly_score"]
        confidence = result["confidence"]

        if is_fraud:
            st.markdown(
                '<div class="result-fraud">'
                '<h3>🚨 FRAUD DETECTED</h3>'
                '<p>This transaction has been flagged as potentially fraudulent.</p>'
                '</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="result-normal">'
                '<h3>✅ NORMAL TRANSACTION</h3>'
                '<p>This transaction appears to be legitimate.</p>'
                '</div>',
                unsafe_allow_html=True,
            )

        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Anomaly Score", f"{score:.4f}")
        with m2:
            st.metric("Confidence", f"{confidence:.1%}")
        with m3:
            st.metric("Model", result["model_used"])

        st.progress(min(score, 1.0), text=f"Anomaly Score: {score:.4f}")

        with st.expander("📄 Raw API Response"):
            st.json(result)
    else:
        st.info("👈 Enter transaction details and click **Predict Anomaly** to see results.")
