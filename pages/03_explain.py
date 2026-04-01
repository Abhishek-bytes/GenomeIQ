"""
pages/03_explain.py
SHAP and LIME explanation page.
"""
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
warnings.filterwarnings("ignore")

import streamlit as st

from src.config import INT_TO_SUBCLASS, TRAIN_CSV
from src.model import load_model, load_scaler, load_columns
from src.xai_model import load_xai_model
from src.preprocessing import prepare_train

st.title("🔍 XAI — Explanation")

# ── Guards ─────────────────────────────────────────────────────────────────────
if not st.session_state.get("prediction_ready"):
    st.warning("Please complete a prediction on the **Results** page first.")
    st.stop()

X        = st.session_state["X_prepared"]
pred_int = st.session_state["pred_int"]
subclass = st.session_state["subclass_name"]

st.markdown(f"Explaining prediction: **{subclass}** for the submitted patient profile.")
st.divider()

# ── Load artifacts ─────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading model …")
def load_artifacts():
    pred_model = load_model()
    try:
        explain_model = load_xai_model()
    except Exception:
        explain_model = pred_model
    return pred_model, explain_model, load_scaler(), load_columns()

@st.cache_data(show_spinner="Loading background data for SHAP …")
def load_background():
    import pandas as pd
    df = pd.read_csv(TRAIN_CSV, low_memory=False)
    X_all, _ = prepare_train(df)
    cols = load_columns()
    for c in cols:
        if c not in X_all.columns:
            X_all[c] = 0.0
    return X_all[cols].sample(min(200, len(X_all)), random_state=42)

model, explain_model, scaler, train_cols = load_artifacts()

# ── Check optional packages ────────────────────────────────────────────────────
def pkg_ok(name):
    try:
        __import__(name); return True
    except ImportError:
        return False

shap_ok = pkg_ok("shap")
lime_ok = pkg_ok("lime")

if not shap_ok and not lime_ok:
    st.error(
        "Neither `shap` nor `lime` is installed. "
        "Run `pip install shap lime` then restart the app."
    )
    st.stop()

tab_shap, tab_lime = st.tabs(["SHAP explanation", "LIME explanation"])

# ══════════════════════════════════════════════════════════════════════════════
# SHAP
# ══════════════════════════════════════════════════════════════════════════════
with tab_shap:
    st.subheader("SHAP — SHapley Additive exPlanations")
    st.markdown(
        """
        SHAP decomposes the model prediction into a sum of per-feature contributions
        grounded in Shapley values from cooperative game theory
        *(Guidotti et al. 2018 § 7; Samek et al. 2017)*.

        - **Red / positive** → pushes the prediction **toward** the predicted class.
        - **Blue / negative** → pushes the prediction **away** from the predicted class.
        - The baseline `E[f(x)]` is the average model output on the background set.
        """
    )

    if not shap_ok:
        st.warning("`shap` is not installed. Run `pip install shap` to enable this tab.")
    else:
        from src.explainer import (
            get_shap_explainer, shap_waterfall_figure,
            shap_bar_figure, get_top_shap_features,
        )

        with st.spinner("Computing SHAP values …"):
            X_bg     = load_background()
            shap_exp = get_shap_explainer(explain_model, X_bg)

            chart = st.radio(
                "Chart style",
                ["Waterfall (single prediction)", "Bar chart"],
                horizontal=True,
            )
            if chart == "Waterfall (single prediction)":
                fig = shap_waterfall_figure(shap_exp, X, pred_int, max_display=15)
            else:
                fig = shap_bar_figure(shap_exp, X, pred_int, max_display=15)
            st.pyplot(fig, use_container_width=True)

        st.markdown("#### Top contributing features")
        top = get_top_shap_features(shap_exp, X, pred_int, top_n=10)
        top["shap_value"] = top["shap_value"].round(4)

        def _color_dir(val):
            return ("color:#d85a30;font-weight:600" if val == "increases risk"
                    else "color:#378add;font-weight:600")

        st.dataframe(
            top.style.applymap(_color_dir, subset=["direction"]),
            use_container_width=True, hide_index=True,
        )
        st.caption(
            "Summing all SHAP values plus the base value reconstructs the model's raw output."
        )

# ══════════════════════════════════════════════════════════════════════════════
# LIME
# ══════════════════════════════════════════════════════════════════════════════
with tab_lime:
    st.subheader("LIME — Local Interpretable Model-agnostic Explanations")
    st.markdown(
        """
        LIME fits a **local linear surrogate** around this patient's input by generating
        weighted neighbourhood samples *(Guidotti et al. 2018 § 7.2; Ribeiro et al. 2016)*.

        - **Positive weight (orange)** → feature condition supports the predicted class.
        - **Negative weight (blue)** → feature condition argues against it.
        """
    )

    if not lime_ok:
        st.warning("`lime` is not installed. Run `pip install lime` to enable this tab.")
    else:
        from src.explainer import (
            get_lime_explainer, lime_figure, get_top_lime_features,
        )

        n_feat = st.slider("Features to display", 5, 20, 12)

        with st.spinner("Computing LIME explanation (~10 s) …"):
            X_bg      = load_background()
            lime_exp  = get_lime_explainer(X_bg)
            fig_lime  = lime_figure(lime_exp, explain_model, X, pred_int, num_features=n_feat)
            st.pyplot(fig_lime, use_container_width=True)

        st.markdown("#### Top LIME feature conditions")
        top_lime = get_top_lime_features(lime_exp, explain_model, X, pred_int, top_n=n_feat)
        top_lime["weight"] = top_lime["weight"].round(4)

        def _color_lime(val):
            return ("color:#d85a30;font-weight:600" if val == "supports prediction"
                    else "color:#378add;font-weight:600")

        st.dataframe(
            top_lime.style.applymap(_color_lime, subset=["direction"]),
            use_container_width=True, hide_index=True,
        )

# ── Comparison expander ────────────────────────────────────────────────────────
st.divider()
with st.expander("SHAP vs LIME — when to use each"):
    st.markdown(
        """
        | Property | SHAP | LIME |
        |---|---|---|
        | Theoretical basis | Shapley values (exact game theory) | Local linear approximation |
        | Consistency | Consistent across runs | Varies with random sampling |
        | Speed | Fast for tree models | ~10 s per prediction |
        | Output unit | Model output contribution | Local linear weight |
        | Best for | Reliable per-feature magnitude | Intuitive if-then rule explanation |
        | Key reference | Samek et al. (2017); Hanassab et al. (2025) | Guidotti et al. (2018) § 7.2 |

        Use **SHAP** when you need stable, comparable feature attributions.  
        Use **LIME** when you want readable condition-based explanations (e.g. *"Blood cell count ≤ 4.8"*).
        """
    )
