"""
preprocessor.py
───────────────
Stage 3 — Feature Engineering
Stage 4 — Normalization

Responsibilities:
  • Label-encode categorical columns
  • Drop leaky / identifier columns
  • StandardScaler normalization (fit on train only — no leakage)
  • Return feature matrix X, labels y, and feature names
"""

import numpy  as np
import pandas as pd
from sklearn.preprocessing  import StandardScaler, LabelEncoder

from config import CONFIG, COLS_TO_DROP, CATEGORICAL_COLS, banner


# ─────────────────────────────────────────────────────────────────────
# STAGE 3 — FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame):
    """
    Prepares the feature matrix from the cleaned DataFrame:
      1. Label-encodes proto / state / service
      2. Drops leaky and identifier columns
      3. Coerces remaining columns to numeric, fills any stragglers with 0

    Returns:
        X            : np.ndarray  shape [N, F]
        y            : np.ndarray  shape [N]  (int labels 0/1)
        feature_names: list[str]   length F
    """
    banner("STAGE 3 — FEATURE ENGINEERING")
    df = df.copy()

    # Label-encode categoricals
    le = LabelEncoder()
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))
            print(f"  Encoded '{col}' → {df[col].nunique()} unique classes")

    # Separate target
    y = df["label"].values

    # Drop non-feature columns
    drop = [c for c in COLS_TO_DROP if c in df.columns] + ["label"]
    X_df = df.drop(columns=drop, errors="ignore")

    # Ensure fully numeric matrix
    X_df = X_df.apply(pd.to_numeric, errors="coerce").fillna(0)

    print(f"  Feature matrix : {X_df.shape}")
    print(f"  First 10 feats : {list(X_df.columns[:10])}")
    print(f"  Label balance  : Normal={int((y==0).sum()):,}  Attack={int((y==1).sum()):,}")

    return X_df.values, y, list(X_df.columns)


# ─────────────────────────────────────────────────────────────────────
# STAGE 4 — NORMALIZATION
# ─────────────────────────────────────────────────────────────────────

def normalize_features(X_train: np.ndarray, X_test: np.ndarray):
    """
    Fits a StandardScaler on TRAINING data only, then transforms
    both train and test.  This prevents information from the test
    set leaking into the scaling parameters.

    Returns:
        X_train_scaled : np.ndarray
        X_test_scaled  : np.ndarray
        scaler         : fitted StandardScaler (for transforming val / new data)
    """
    banner("STAGE 4 — NORMALIZATION  (StandardScaler, fit on train only)")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)         # ← no fit here

    print(f"  Train  mean≈{X_train_scaled.mean():.4f}  std≈{X_train_scaled.std():.4f}")
    print(f"  Test   mean≈{X_test_scaled.mean():.4f}   std≈{X_test_scaled.std():.4f}")
    print(f"  [OK] Scaler fit on train data only — no leakage")

    return X_train_scaled, X_test_scaled, scaler
