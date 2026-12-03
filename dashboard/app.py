import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.features.feature_engineering import create_features
from src.utils.config import (
    FEATURE_DATA_PATH, REGRESSION_ARTIFACT_DIR, CLASSIFICATION_ARTIFACT_DIR
)

st.set_page_config(page_title="StockSense AI", page_icon="📈", layout="wide")
st.title("📈 StockSense AI")
st.caption("Educational stock-price and direction prediction project — not investment advice.")

regression_path = REGRESSION_ARTIFACT_DIR / "best_regression.joblib"
classification_path = CLASSIFICATION_ARTIFACT_DIR / "best_classification.joblib"
metadata_path = REGRESSION_ARTIFACT_DIR / "metadata.json"

if not all(path.exists() for path in [regression_path, classification_path, metadata_path]):
    st.error("Trained models were not found. Run `python main.py` from the project root first.")
    st.stop()

if not FEATURE_DATA_PATH.exists():
    st.error("Model dataset not found. Run `python main.py` from the project root first.")
    st.stop()

regression_model = joblib.load(regression_path)
classification_model = joblib.load(classification_path)
with open(metadata_path, "r") as file:
    metadata = json.load(file)

df = pd.read_csv(FEATURE_DATA_PATH, parse_dates=["Date"])
features = metadata["feature_columns"]

latest = df.iloc[-1]
X_latest = latest[features].to_frame().T

predicted_close = float(regression_model.predict(X_latest)[0])
up_probability = float(classification_model.predict_proba(X_latest)[0, 1])
direction = "UP" if up_probability >= 0.5 else "DOWN"

col1, col2, col3 = st.columns(3)
col1.metric("Latest available close", f"₹{latest['Close']:,.2f}")
col2.metric("Predicted next-session close", f"₹{predicted_close:,.2f}")
col3.metric("Predicted direction", direction, f"{up_probability:.1%} UP probability")

st.info(
    f"Models: {metadata['regression_model']} (regression), "
    f"{metadata['classification_model']} (classification). "
    "The prediction uses the last row in the historical dataset."
)

st.subheader("Historical closing price")
chart_df = df[["Date", "Close"]].set_index("Date")
st.line_chart(chart_df)

st.subheader("Recent historical data")
st.dataframe(df.tail(20), use_container_width=True)

st.subheader("Held-out test performance")
left, right = st.columns(2)
with left:
    st.markdown("**Regression metrics**")
    st.json(metadata["regression_test_metrics"])
with right:
    st.markdown("**Classification metrics**")
    st.json(metadata["classification_test_metrics"])

st.warning(
    "This is an educational model trained on historical TCS data. "
    "It does not account for all market events, transaction costs, taxes, "
    "slippage or risk. It is not a trading recommendation."
)
