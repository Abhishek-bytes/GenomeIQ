"""
preprocessing.py
Exact preprocessing pipeline from the notebook (cells 6, 10, 13, 27, 29/62, 32/65, 34/67, 36/69).
Compatible with pandas >= 2.0 (StringDtype → object cast).
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from src.config import (
    DROP_COLS, CAT_COLS, SCALE_COLS,
    SUBCLASS_TO_INT, SUBCLASS_TO_DISORDER, TEST_FILLNA,
)


# ── helpers ────────────────────────────────────────────────────────────────────

def _fix_string_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """pandas >= 2.0 may return StringDtype columns; cast them to plain object."""
    return df.astype({
        c: "object"
        for c in df.columns
        if str(df[c].dtype).startswith("string")
    })


# ── Step 1  drop irrelevant columns  (cell 6) ──────────────────────────────────
def drop_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[c for c in DROP_COLS if c in df.columns])


# ── Step 2a  fill train NaN  (cell 10) ─────────────────────────────────────────
def fill_train_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    • Keep only rows whose Disorder Subclass is known.
    • Back-fill Genetic Disorder from the subclass → disorder mapping.
    • Fill remaining NaN with per-column mean (numeric) / mode (categorical).
    """
    df = df.copy()

    # Drop rows with unknown subclass target
    df = df[df["Disorder Subclass"].notna()].copy()

    # Fill missing Genetic Disorder from subclass lookup
    df["Genetic Disorder"] = df.apply(
        lambda r: SUBCLASS_TO_DISORDER.get(r["Disorder Subclass"], r["Genetic Disorder"])
        if pd.isna(r["Genetic Disorder"]) else r["Genetic Disorder"],
        axis=1,
    )

    # Global fillna: numeric → mean, categorical → mode
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col] = df[col].fillna(df[col].mean())
    for col in df.select_dtypes(exclude=[np.number]).columns:
        m = df[col].mode()
        df[col] = df[col].fillna(m.iloc[0] if len(m) else "Unknown")

    return df


# ── Step 2b  fill test NaN  (cell 13) ──────────────────────────────────────────
def fill_test_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Mirrors notebook cell 13 — replace ' ' with NaN then fill with testf dict."""
    df = df.copy()
    df = df.replace(" ", None)
    df = df.fillna(value=TEST_FILLNA)
    # Fallback for any column not in TEST_FILLNA
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col] = df[col].fillna(df[col].mean())
    for col in df.select_dtypes(exclude=[np.number]).columns:
        m = df[col].mode()
        df[col] = df[col].fillna(m.iloc[0] if len(m) else "Unknown")
    return df


# ── Step 3  encode target  (cells 27 / 60) ─────────────────────────────────────
def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Disorder Subclass"] = df["Disorder Subclass"].map(SUBCLASS_TO_INT)
    return df


# ── Step 4  one-hot encode  (cells 62 & 63) ────────────────────────────────────
def one_hot_encode(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in CAT_COLS if c in df.columns]
    df = pd.get_dummies(df, columns=cols)
    # cast bool dummies to float  (pd.get_dummies returns bool in pandas 2.x)
    bool_cols = df.select_dtypes(include=["bool"]).columns
    df[bool_cols] = df[bool_cols].astype(float)
    return df


# ── Step 5  aggregate features  (cells 32 / 65 / 102) ─────────────────────────
def add_aggregate_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Mother's age" in df.columns and "Father's age" in df.columns:
        df["sum of Mother's and fathers age avg"] = (
            pd.to_numeric(df["Mother's age"], errors="coerce") +
            pd.to_numeric(df["Father's age"], errors="coerce")
        ) / 2
    syms = [f"Symptom {i}" for i in range(1, 6) if f"Symptom {i}" in df.columns]
    if syms:
        df["total symptom"] = df[syms].apply(pd.to_numeric, errors="coerce").sum(axis=1) / len(syms)
    tests = [f"Test {i}" for i in range(1, 6) if f"Test {i}" in df.columns]
    if tests:
        df["total test"] = df[tests].apply(pd.to_numeric, errors="coerce").sum(axis=1)
    return df


# ── Step 6  cast everything to float64  ───────────────────────────────────────
def to_float(df: pd.DataFrame) -> pd.DataFrame:
    return df.apply(pd.to_numeric, errors="coerce").astype(float)


# ── Step 7  MinMaxScaler  (cells 36 / 69) ──────────────────────────────────────
def scale_columns(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, MinMaxScaler]:
    scaler = MinMaxScaler()
    cols = [c for c in SCALE_COLS if c in X_train.columns]
    X_train, X_val, X_test = X_train.copy(), X_val.copy(), X_test.copy()
    X_train[cols] = scaler.fit_transform(X_train[cols])
    X_val[cols]   = scaler.transform(X_val[cols])
    X_test[cols]  = scaler.transform(X_test[cols])
    return X_train, X_val, X_test, scaler


# ── Full training pipeline ─────────────────────────────────────────────────────
def prepare_train(df_raw: pd.DataFrame):
    df = _fix_string_dtypes(df_raw.copy())
    df = drop_columns(df)
    df = fill_train_missing(df)      # also drops unknown-target rows
    df = encode_target(df)
    df = df.dropna(subset=["Disorder Subclass"])
    df = add_aggregate_features(df)
    df = one_hot_encode(df)
    y  = df["Disorder Subclass"].astype(int)
    X  = to_float(df.drop(columns=["Disorder Subclass"]))
    # Final safety fill — catches any NaN introduced by to_numeric coerce
    X  = X.fillna(X.mean())
    return X, y


# ── Full test pipeline  ────────────────────────────────────────────────────────
def prepare_test(df_raw: pd.DataFrame, train_columns: list) -> pd.DataFrame:
    df = _fix_string_dtypes(df_raw.copy())
    df = drop_columns(df)
    df = fill_test_missing(df)
    df = add_aggregate_features(df)
    df = one_hot_encode(df)
    df = to_float(df)
    # Align to training schema
    for col in train_columns:
        if col not in df.columns:
            df[col] = 0.0
    df = df[train_columns]
    df = df.fillna(df.mean())
    return df


# ── Single-row inference  ──────────────────────────────────────────────────────
def prepare_single(input_dict: dict, train_columns: list) -> pd.DataFrame:
    df = pd.DataFrame([input_dict])
    df = _fix_string_dtypes(df)
    df = drop_columns(df)
    for col in ["Disorder Subclass", "Genetic Disorder"]:
        if col in df.columns:
            df = df.drop(columns=[col])
    df = add_aggregate_features(df)
    df = one_hot_encode(df)
    df = to_float(df)
    for col in train_columns:
        if col not in df.columns:
            df[col] = 0.0
    df = df[train_columns]
    df = df.fillna(0.0)
    return df
