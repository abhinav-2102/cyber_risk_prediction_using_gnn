"""
leak_detector.py
────────────────
Module B — Data Leak Detection

Performs 4 independent leakage checks:
  B1. Feature–Label Pearson correlation  (flag > threshold)
  B2. Train/Test row duplication         (hash-based)
  B3. Scaler fit-on-test verification    (test means should ≠ 0)
  B4. Attack-rate parity across splits   (stratification check)

Returns a JSON-serialisable report dict and saves a correlation bar chart.
"""

import os
import numpy  as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from config import CONFIG, banner


# ─────────────────────────────────────────────────────────────────────
# MODULE B — PUBLIC ENTRY POINT
# ─────────────────────────────────────────────────────────────────────

def check_data_leakage(X_train: np.ndarray, y_train: np.ndarray,
                        X_test:  np.ndarray, y_test:  np.ndarray,
                        feature_names: list) -> dict:
    """
    Runs all four leak checks and returns a summary report.

    Returns:
        report : dict with keys
                   suspicious_features  — list of {feature, correlation}
                   train_test_overlap   — int (duplicate row count)
                   scaler_ok            — bool
                   attack_rate_ok       — bool
    """
    banner("MODULE B — DATA LEAK DETECTION")

    report = {
        "suspicious_features" : [],
        "train_test_overlap"  : 0,
        "scaler_ok"           : True,
        "attack_rate_ok"      : True,
    }

    # Run all checks
    corr = _check_feature_correlation(X_train, y_train, feature_names, report)
    _check_row_duplication(X_train, X_test, report)
    _check_scaler_leakage(X_test, len(feature_names), report)
    _check_attack_rate_parity(y_train, y_test, report)

    # Summary
    _print_summary(report)
    _save_plot(corr)

    return report


# ─────────────────────────────────────────────────────────────────────
# CHECK B1 — Feature–Label Correlation
# ─────────────────────────────────────────────────────────────────────

def _check_feature_correlation(X_train, y_train, feature_names, report):
    print(f"\n  ── B1. Feature–Label Correlation  (threshold={CONFIG['leak_corr_thresh']})")

    df = pd.DataFrame(X_train, columns=feature_names)
    df["__label__"] = y_train
    corr = df.corr()["__label__"].drop("__label__").abs().sort_values(ascending=False)

    flagged = corr[corr > CONFIG["leak_corr_thresh"]]
    if len(flagged):
        for feat, val in flagged.items():
            print(f"     ⚠️  {feat:<30s}  corr={val:.4f}  ← POSSIBLE LEAK")
            report["suspicious_features"].append({"feature": feat, "correlation": float(val)})
    else:
        print(f"     ✅  No feature exceeds threshold — no correlation leak detected")

    print(f"\n     Top-10 feature correlations with label:")
    for feat, val in corr.head(10).items():
        flag = " ⚠️" if val > CONFIG["leak_corr_thresh"] else ""
        print(f"     {feat:<35s}  {val:.4f}{flag}")

    return corr


# ─────────────────────────────────────────────────────────────────────
# CHECK B2 — Train/Test Row Duplication
# ─────────────────────────────────────────────────────────────────────

def _check_row_duplication(X_train, X_test, report):
    print(f"\n  ── B2. Train–Test Row Overlap Check")

    def row_hashes(X):
        return set(
            pd.DataFrame(X).apply(lambda r: hash(tuple(r.round(6))), axis=1)
        )

    train_h = row_hashes(X_train)
    test_h  = row_hashes(X_test)
    overlap = len(train_h & test_h)
    report["train_test_overlap"] = overlap

    if overlap > 0:
        pct = 100 * overlap / max(len(test_h), 1)
        print(f"     ⚠️  {overlap:,} duplicate rows in test split ({pct:.2f}%) — DATA LEAK")
    else:
        print(f"     ✅  No duplicate rows between train and test — clean split")


# ─────────────────────────────────────────────────────────────────────
# CHECK B3 — Scaler Fit-on-Test Verification
# ─────────────────────────────────────────────────────────────────────

def _check_scaler_leakage(X_test, n_features, report):
    print(f"\n  ── B3. Scaler Fit-on-Test Leak Check")

    test_means     = X_test.mean(axis=0)
    off_center     = int(np.sum(np.abs(test_means) > 0.05))
    report["scaler_ok"] = off_center > 0

    if off_center > 0:
        print(f"     ✅  {off_center}/{n_features} test features have mean≠0 "
              f"→ scaler correctly fit on train only")
    else:
        print(f"     ⚠️  All test features have mean≈0 — possible scaler leak "
              f"(scaler may have been re-fit on test data)")


# ─────────────────────────────────────────────────────────────────────
# CHECK B4 — Attack Rate Parity
# ─────────────────────────────────────────────────────────────────────

def _check_attack_rate_parity(y_train, y_test, report):
    print(f"\n  ── B4. Attack-Rate Parity (Temporal / Stratification Check)")

    tr_rate = y_train.mean()
    te_rate = y_test.mean()
    delta   = abs(tr_rate - te_rate)
    report["attack_rate_ok"] = delta < 0.05

    status = "✅" if delta < 0.05 else "⚠️"
    print(f"     {status}  Train attack rate = {tr_rate:.3f}  "
          f"Test attack rate = {te_rate:.3f}  (Δ={delta:.3f})")
    if delta >= 0.05:
        print(f"        Large Δ may indicate temporal ordering bias or non-stratified split")


# ─────────────────────────────────────────────────────────────────────
# SUMMARY & PLOT
# ─────────────────────────────────────────────────────────────────────

def _print_summary(report):
    print(f"\n  ── Leak Check Summary")
    n_sus   = len(report["suspicious_features"])
    overlap = report["train_test_overlap"]

    if n_sus == 0 and overlap == 0:
        print(f"     ✅  No data leakage detected — pipeline is clean")
    else:
        if n_sus:
            print(f"     ⚠️  {n_sus} suspicious feature(s) found — consider dropping them")
        if overlap:
            print(f"     ⚠️  {overlap} duplicate rows in test split — re-examine split logic")


def _save_plot(corr_series: pd.Series):
    top = corr_series.head(20)
    colors = ["#F44336" if v > CONFIG["leak_corr_thresh"] else "#2196F3"
              for v in top.values]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top.index[::-1], top.values[::-1],
            color=colors[::-1], edgecolor="white")
    ax.axvline(CONFIG["leak_corr_thresh"], color="#FF9800",
               linestyle="--", linewidth=2,
               label=f"Leak threshold ({CONFIG['leak_corr_thresh']})")

    legend_elements = [
        Patch(facecolor="#F44336", label="Suspicious (above threshold)"),
        Patch(facecolor="#2196F3", label="Safe"),
    ]
    ax.legend(handles=legend_elements, loc="lower right")
    ax.set_xlabel("Absolute Pearson Correlation with Label")
    ax.set_title("Feature–Label Correlation  (Data Leak Check)", fontweight="bold")

    plt.tight_layout()
    path = os.path.join(CONFIG["output_dir"], "B_data_leak_correlation.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved       : {path}")
