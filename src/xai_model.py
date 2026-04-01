"""
xai_model.py — train/load a SHAP+LIME-friendly explainer model.

The app keeps GradientBoostingClassifier as the production predictor.
This module trains a separate tree model used only for explainability.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from src.config import (
    TRAIN_CSV,
    XAI_MODEL_PATH,
    XAI_MODEL_META_PATH,
)
from src.preprocessing import prepare_train, scale_columns


@dataclass
class XAITrainResult:
    algorithm: str
    val_accuracy: float
    test_accuracy: float


def _build_xgb_classifier():
    from xgboost import XGBClassifier

    return XGBClassifier(
        objective="multi:softprob",
        num_class=9,
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=42,
        eval_metric="mlogloss",
        tree_method="hist",
    )


def _build_rf_classifier():
    return RandomForestClassifier(
        n_estimators=700,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        n_jobs=-1,
        random_state=42,
    )


def train_and_save_xai_model(df_raw: pd.DataFrame) -> XAITrainResult:
    X, y = prepare_train(df_raw)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=1)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.25, random_state=1)
    X_tr, X_va, X_te, _ = scale_columns(X_tr, X_va, X_te)

    # Preferred order: XGBoost → RandomForest fallback.
    algorithm = "xgboost"
    try:
        model = _build_xgb_classifier()
    except Exception:
        model = _build_rf_classifier()
        algorithm = "random_forest"

    model.fit(X_tr, y_tr)

    val_acc = accuracy_score(y_va, model.predict(X_va))
    test_acc = accuracy_score(y_te, model.predict(X_te))

    joblib.dump(model, XAI_MODEL_PATH)
    XAI_MODEL_META_PATH.write_text(
        json.dumps(
            {
                "algorithm": algorithm,
                "val_accuracy": round(val_acc, 4),
                "test_accuracy": round(test_acc, 4),
            },
            indent=2,
        )
    )

    return XAITrainResult(algorithm=algorithm, val_accuracy=val_acc, test_accuracy=test_acc)


def train_and_save_xai_model_from_csv() -> XAITrainResult:
    df = pd.read_csv(TRAIN_CSV, low_memory=False)
    return train_and_save_xai_model(df)


def load_xai_model():
    return joblib.load(XAI_MODEL_PATH)
