"""
explainer.py
SHAP (TreeExplainer) and LIME (LimeTabularExplainer) wrappers.

Theory references:
  • Guidotti et al. (2018) § 7   – black-box outcome explanation
  • Samek et al. (2017)          – decomposition (SHAP) > sensitivity (SA)
  • Hanassab et al. (2025) Fig 3b – SHAP beeswarm for clinical attribution
  • Ribeiro et al. (2016)        – LIME agnostic local explanation
"""
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import INT_TO_SUBCLASS


# ══════════════════════════════════════════════════════════════════════════════
# SHAP
# ══════════════════════════════════════════════════════════════════════════════

def get_shap_explainer(model, X_background: pd.DataFrame):
    import shap
    return shap.TreeExplainer(
        model,
        data=X_background,
        feature_perturbation="interventional",
    )


def shap_waterfall_figure(explainer, X_instance: pd.DataFrame,
                           predicted_class: int, max_display: int = 15) -> plt.Figure:
    import shap
    sv = explainer(X_instance)
    if sv.values.ndim == 3:
        exp = shap.Explanation(
            values      = sv.values[0, :, predicted_class],
            base_values = sv.base_values[0, predicted_class],
            data        = sv.data[0],
            feature_names = X_instance.columns.tolist(),
        )
    else:
        exp = shap.Explanation(
            values      = sv.values[0],
            base_values = sv.base_values[0] if np.ndim(sv.base_values) == 1 else sv.base_values[0, predicted_class],
            data        = sv.data[0],
            feature_names = X_instance.columns.tolist(),
        )
    shap.plots.waterfall(exp, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.suptitle(
        f"SHAP — predicted: {INT_TO_SUBCLASS.get(predicted_class, predicted_class)}",
        fontsize=11, y=1.01,
    )
    plt.tight_layout()
    return fig


def shap_bar_figure(explainer, X_instance: pd.DataFrame,
                    predicted_class: int, max_display: int = 15) -> plt.Figure:
    import shap
    raw = explainer.shap_values(X_instance)
    sv  = raw[predicted_class][0] if isinstance(raw, list) else raw[0]

    feat_names = X_instance.columns.tolist()
    importance = pd.Series(np.abs(sv), index=feat_names).sort_values(ascending=False).head(max_display)
    colors = ["#d85a30" if sv[feat_names.index(f)] > 0 else "#378add" for f in importance.index]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(importance.index[::-1], importance.values[::-1], color=colors[::-1])
    ax.set_xlabel("|SHAP value|")
    ax.set_title(f"Feature contributions — {INT_TO_SUBCLASS.get(predicted_class, predicted_class)}")
    plt.tight_layout()
    return fig


def shap_summary_figure(explainer, X_sample: pd.DataFrame,
                         class_idx: int = 0, max_display: int = 15) -> plt.Figure:
    import shap
    raw = explainer.shap_values(X_sample)
    sv  = raw[class_idx] if isinstance(raw, list) else raw
    shap.summary_plot(sv, X_sample, max_display=max_display, show=False)
    fig = plt.gcf()
    plt.title(f"SHAP summary — {INT_TO_SUBCLASS.get(class_idx, class_idx)}", fontsize=11)
    plt.tight_layout()
    return fig


def get_top_shap_features(explainer, X_instance: pd.DataFrame,
                           predicted_class: int, top_n: int = 10) -> pd.DataFrame:
    import shap
    raw = explainer.shap_values(X_instance)
    sv  = raw[predicted_class][0] if isinstance(raw, list) else raw[0]
    df  = pd.DataFrame({
        "feature":   X_instance.columns.tolist(),
        "shap_value": sv,
        "abs_shap":  np.abs(sv),
    }).sort_values("abs_shap", ascending=False).head(top_n).reset_index(drop=True)
    df["direction"] = df["shap_value"].apply(
        lambda v: "increases risk" if v > 0 else "decreases risk"
    )
    return df[["feature", "shap_value", "direction"]]


# ══════════════════════════════════════════════════════════════════════════════
# LIME
# ══════════════════════════════════════════════════════════════════════════════

def get_lime_explainer(X_train: pd.DataFrame, class_names: list | None = None):
    from lime.lime_tabular import LimeTabularExplainer
    if class_names is None:
        class_names = [INT_TO_SUBCLASS[i] for i in sorted(INT_TO_SUBCLASS)]
    return LimeTabularExplainer(
        training_data         = X_train.values,
        feature_names         = X_train.columns.tolist(),
        class_names           = class_names,
        mode                  = "classification",
        discretize_continuous = True,
        random_state          = 42,
    )


def _lime_exp(lime_explainer, model, X_instance: pd.DataFrame,
              predicted_class: int, num_features: int = 15, num_samples: int = 1000):
    return lime_explainer.explain_instance(
        data_row    = X_instance.values[0],
        predict_fn  = model.predict_proba,
        labels      = (predicted_class,),
        num_features= num_features,
        num_samples = num_samples,
    )


def lime_figure(lime_explainer, model, X_instance: pd.DataFrame,
                predicted_class: int, num_features: int = 15) -> plt.Figure:
    exp = _lime_exp(lime_explainer, model, X_instance, predicted_class, num_features)
    fig = exp.as_pyplot_figure(label=predicted_class)
    fig.suptitle(
        f"LIME — {INT_TO_SUBCLASS.get(predicted_class, predicted_class)}",
        fontsize=11,
    )
    plt.tight_layout()
    return fig


def get_top_lime_features(lime_explainer, model, X_instance: pd.DataFrame,
                           predicted_class: int, top_n: int = 10) -> pd.DataFrame:
    exp   = _lime_exp(lime_explainer, model, X_instance, predicted_class, top_n)
    rows  = exp.as_list(label=predicted_class)
    df    = pd.DataFrame(rows, columns=["feature_condition", "weight"])
    df["direction"]  = df["weight"].apply(
        lambda w: "supports prediction" if w > 0 else "contradicts prediction"
    )
    df["abs_weight"] = df["weight"].abs()
    return df.sort_values("abs_weight", ascending=False).reset_index(drop=True)[
        ["feature_condition", "weight", "direction"]
    ]
