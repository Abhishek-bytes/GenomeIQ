"""
model.py  —  train, save, load, and predict with the GBC model.
Best model from notebook (tuned GradientBoostingClassifier, cells 47-51).
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from src.config import (
    GBC_PARAMS, MODEL_PATH, SCALER_PATH, COLUMNS_PATH,
    SCALE_COLS, INT_TO_SUBCLASS, MODELS_DIR,
)
from src.preprocessing import prepare_train, scale_columns


# ── Training ───────────────────────────────────────────────────────────────────
def train_and_save(df_raw: pd.DataFrame) -> dict:
    X, y = prepare_train(df_raw)
    feature_cols = list(X.columns)

    # Split — mirrors notebook cells 67
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=1)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.25, random_state=1)

    # Scale — mirrors cell 69
    X_tr, X_va, X_te, scaler = scale_columns(X_tr, X_va, X_te)

    # Train — mirrors cell 92 (Section 2 uses max_depth=3; cell 51 Section 1 uses 4)
    model = GradientBoostingClassifier(**GBC_PARAMS)
    model.fit(X_tr, y_tr)

    val_acc  = accuracy_score(y_va, model.predict(X_va))
    test_acc = accuracy_score(y_te, model.predict(X_te))
    report   = classification_report(
        y_te, model.predict(X_te),
        target_names=[INT_TO_SUBCLASS[i] for i in sorted(INT_TO_SUBCLASS)],
        output_dict=True,
    )

    # Persist
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model,        MODEL_PATH)
    joblib.dump(scaler,       SCALER_PATH)
    joblib.dump(feature_cols, COLUMNS_PATH)

    import json
    (MODELS_DIR / "metrics.json").write_text(json.dumps({
        "val_accuracy":  round(val_acc, 4),
        "test_accuracy": round(test_acc, 4),
    }, indent=2))

    return {
        "val_accuracy":  val_acc,
        "test_accuracy": test_acc,
        "report":        report,
        "feature_cols":  feature_cols,
    }


# ── Loading ────────────────────────────────────────────────────────────────────
def load_model():
    return joblib.load(MODEL_PATH)

def load_scaler():
    return joblib.load(SCALER_PATH)

def load_columns() -> list:
    return joblib.load(COLUMNS_PATH)


# ── Inference ──────────────────────────────────────────────────────────────────
def predict_single(model, scaler, X: pd.DataFrame) -> tuple[int, np.ndarray]:
    """Scale SCALE_COLS then predict. Returns (class_int, proba_array)."""
    X = X.copy()
    cols = [c for c in SCALE_COLS if c in X.columns]
    if cols:
        X[cols] = scaler.transform(X[cols])
    pred  = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]
    return pred, proba
