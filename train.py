"""
train.py
Run once before launching the app:
    python train.py
Trains the GradientBoostingClassifier and saves all artifacts to models/.
"""
import sys, warnings, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
warnings.filterwarnings("ignore")

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from src.config import (
    TRAIN_CSV, MODEL_PATH, SCALER_PATH, COLUMNS_PATH,
    INT_TO_SUBCLASS, GBC_PARAMS, MODELS_DIR,
)
from src.preprocessing import prepare_train, scale_columns
from src.xai_model import train_and_save_xai_model


def main():
    print("Step 1: Loading training data …")
    df = pd.read_csv(TRAIN_CSV, low_memory=False)
    print(f"  Raw shape: {df.shape}")

    print("Step 2: Preprocessing …")
    X, y = prepare_train(df)
    feature_cols = list(X.columns)
    print(f"  Features: {len(feature_cols)}  Rows: {len(X)}  NaN: {X.isnull().sum().sum()}")

    print("Step 3: Splitting …")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=1)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.25, random_state=1)
    print(f"  Train: {X_tr.shape}  Val: {X_va.shape}  Test: {X_te.shape}")

    print("Step 4: Scaling …")
    X_tr, X_va, X_te, scaler = scale_columns(X_tr, X_va, X_te)

    print("Step 5: Training GradientBoostingClassifier (~2 min) …")
    model = GradientBoostingClassifier(**GBC_PARAMS)
    model.fit(X_tr, y_tr)

    val_acc  = accuracy_score(y_va, model.predict(X_va))
    test_acc = accuracy_score(y_te, model.predict(X_te))
    print(f"\n  Validation accuracy : {val_acc:.4f}")
    print(f"  Test accuracy       : {test_acc:.4f}")
    print(classification_report(
        y_te, model.predict(X_te),
        target_names=[INT_TO_SUBCLASS[i] for i in sorted(INT_TO_SUBCLASS)],
    ))

    print("Step 6: Saving artifacts …")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model,        MODEL_PATH)
    joblib.dump(scaler,       SCALER_PATH)
    joblib.dump(feature_cols, COLUMNS_PATH)
    (MODELS_DIR / "metrics.json").write_text(json.dumps({
        "val_accuracy":  round(val_acc, 4),
        "test_accuracy": round(test_acc, 4),
    }, indent=2))

    for f in sorted(MODELS_DIR.iterdir()):
        print(f"  {f.name:35s}  {f.stat().st_size / 1024:.1f} KB")


    print("Step 7: Training XAI explainer model (XGBoost/RandomForest) …")
    xai_res = train_and_save_xai_model(df)
    print(f"  XAI model algorithm : {xai_res.algorithm}")
    print(f"  XAI validation acc  : {xai_res.val_accuracy:.4f}")
    print(f"  XAI test acc        : {xai_res.test_accuracy:.4f}")

    print("Done!  Run:  streamlit run app.py")


if __name__ == "__main__":
    main()
