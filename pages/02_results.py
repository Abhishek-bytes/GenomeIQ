"""
pages/02_results.py
Runs inference and shows prediction, probability chart, and recommendations.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.config import INT_TO_SUBCLASS, SUBCLASS_TO_DISORDER
from src.model import load_model, load_scaler, load_columns, predict_single
from src.preprocessing import prepare_single
from src.recommendations import get_recommendation

st.title("📊 Prediction Results")

# ── Guard ──────────────────────────────────────────────────────────────────────
if "patient_input" not in st.session_state:
    st.warning("No patient data found. Please fill in the form on the **Predict** page first.")
    st.stop()

# ── Load model (cached) ────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model …")
def load_artifacts():
    return load_model(), load_scaler(), load_columns()

try:
    model, scaler, train_cols = load_artifacts()
except FileNotFoundError:
    st.error(
        "Model files not found in models/. "
        "Run `python train.py` from the project root, then refresh."
    )
    st.stop()

# ── Inference ──────────────────────────────────────────────────────────────────
X = prepare_single(st.session_state["patient_input"], train_cols)
pred_int, proba = predict_single(model, scaler, X)

subclass = INT_TO_SUBCLASS.get(pred_int, "Unknown")
disorder = SUBCLASS_TO_DISORDER.get(subclass, "Unknown")
conf     = float(proba[pred_int]) * 100

# Persist for explanation page
st.session_state.update({
    "pred_int":        pred_int,
    "pred_proba":      proba,
    "subclass_name":   subclass,
    "disorder_name":   disorder,
    "X_prepared":      X,
    "prediction_ready": True,
})

# ── Metrics ────────────────────────────────────────────────────────────────────
st.divider()
m1, m2, m3 = st.columns(3)
m1.metric("Predicted disorder",  disorder)
m2.metric("Predicted subclass",  subclass)
m3.metric("Model confidence",    f"{conf:.1f}%")
st.divider()

# ── Probability chart ─────────────────────────────────────────────────────────
st.subheader("Probability distribution across all subclasses")
labels = [INT_TO_SUBCLASS[i] for i in range(len(proba))]
colors = ["#1D9E75" if i == pred_int else "#B4B2A9" for i in range(len(proba))]
fig = go.Figure(go.Bar(
    x=proba, y=labels,
    orientation="h",
    marker_color=colors,
    text=[f"{p*100:.1f}%" for p in proba],
    textposition="outside",
))
fig.update_layout(
    xaxis_title="Probability", yaxis_title="",
    height=380,
    margin=dict(l=10, r=70, t=20, b=30),
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    xaxis_range=[0, max(proba) * 1.15],
)
st.plotly_chart(fig, use_container_width=True)

# ── Recommendations ────────────────────────────────────────────────────────────
st.divider()
rec = get_recommendation(subclass)
st.subheader(f"Clinical information — {subclass}")
st.info(rec["description"])

t1, t2, t3, t4 = st.tabs(
    ["Precautions", "Clinical guidelines", "When to seek help", "Genetic note"]
)
with t1:
    for item in rec["precautions"]:    st.markdown(f"- {item}")
with t2:
    for item in rec["guidelines"]:     st.markdown(f"- {item}")
with t3:
    for item in rec["when_to_seek_help"]: st.markdown(f"- {item}")
with t4:
    st.markdown(f"**{rec['genetic_note']}**")

st.divider()
st.caption(
    "⚠️ This tool is for research and educational use only. "
    "All clinical decisions must be made by a qualified healthcare professional."
)
st.info(
    "Navigate to **Explanation** in the sidebar to see which features "
    "drove this prediction (SHAP & LIME)."
)
