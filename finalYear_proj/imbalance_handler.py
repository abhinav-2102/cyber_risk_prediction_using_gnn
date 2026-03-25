"""
imbalance_handler.py
────────────────────
Module A — Imbalance Detection & Correction

Responsibilities:
  • Compute and report class ratio + severity
  • Apply SMOTE oversampling on training data if ratio exceeds threshold
  • Compute inverse-frequency class weights for the loss function
  • Save class distribution plot

⚠️  SMOTE is applied ONLY on the training split — never on val or test.
"""

import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import CONFIG, banner, try_import


# ─────────────────────────────────────────────────────────────────────
# MODULE A — PUBLIC ENTRY POINT
# ─────────────────────────────────────────────────────────────────────

def check_and_fix_imbalance(X_train: np.ndarray, y_train: np.ndarray,
                             feature_names: list):
    """
    Full imbalance pipeline:
      1. Report class counts and ratio
      2. Classify severity (Low / Medium / High)
      3. Apply SMOTE if severity ≥ threshold
      4. Compute class weights for CrossEntropyLoss
      5. Save distribution plot

    Returns:
        X_out        : np.ndarray  (possibly SMOTE-augmented)
        y_out        : np.ndarray  (possibly SMOTE-augmented)
        class_weights: torch.Tensor  shape [2]
    """
    banner("MODULE A — IMBALANCE DETECTION & CORRECTION")

    counts  = np.bincount(y_train)
    n0, n1  = counts[0], counts[1]
    ratio   = max(n0, n1) / max(min(n0, n1), 1)

    print(f"  Class 0 (Normal) : {n0:,}  ({100*n0/len(y_train):.1f}%)")
    print(f"  Class 1 (Attack) : {n1:,}  ({100*n1/len(y_train):.1f}%)")
    print(f"  Imbalance ratio  : {ratio:.2f}x")

    # ── A1. Severity classification ────────────────────────────────
    severity, recommendation = _severity(ratio)
    print(f"  Severity         : ⚠️  {severity}")
    print(f"  Recommendation   : {recommendation}")

    # ── A2. SMOTE (only if ratio exceeds threshold) ────────────────
    X_out, y_out, smote_applied = _apply_smote(X_train, y_train, ratio, n1)

    # ── A3. Class weights ─────────────────────────────────────────
    final_counts  = np.bincount(y_out)
    raw_weights   = torch.tensor([1.0 / c for c in final_counts], dtype=torch.float)
    class_weights = raw_weights / raw_weights.sum()
    print(f"  Class weights    : {class_weights.numpy().round(4)}")

    # ── A4. Plot ──────────────────────────────────────────────────
    _save_plot(counts, np.bincount(y_out), smote_applied)

    return X_out, y_out, class_weights


# ─────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────

def _severity(ratio: float):
    if ratio < CONFIG["imbalance_ratio_warn"]:
        return "LOW",    "Class-weighted loss sufficient"
    elif ratio < 10:
        return "MEDIUM", "Class-weighted loss + SMOTE recommended"
    else:
        return "HIGH",   "SMOTE + class weights + consider cost-sensitive training"


def _apply_smote(X_train, y_train, ratio, n_minority):
    """Applies SMOTE if enabled and ratio is above threshold."""
    X_out, y_out = X_train.copy(), y_train.copy()
    smote_applied = False

    if not CONFIG["use_smote"]:
        print("  [INFO] SMOTE disabled in config")
        return X_out, y_out, False

    if ratio < CONFIG["imbalance_ratio_warn"]:
        print("  [INFO] SMOTE skipped — ratio below threshold")
        return X_out, y_out, False

    imblearn = try_import("imblearn", "imbalanced-learn")
    if imblearn is None:
        return X_out, y_out, False

    from imblearn.over_sampling import SMOTE
    k = min(5, n_minority - 1)
    if k < 1:
        print("  [WARN] Too few minority samples for SMOTE — skipping")
        return X_out, y_out, False

    try:
        sm = SMOTE(random_state=CONFIG["seed"], k_neighbors=k)
        X_out, y_out = sm.fit_resample(X_train, y_train)
        new_counts = np.bincount(y_out)
        print(f"  SMOTE applied    : {len(y_train):,} → {len(y_out):,} samples")
        print(f"  New class counts : 0={new_counts[0]:,}  1={new_counts[1]:,}")
        smote_applied = True
    except Exception as e:
        print(f"  [WARN] SMOTE failed: {e} — using original data")

    return X_out, y_out, smote_applied


def _save_plot(before_counts, after_counts, smote_applied):
    n_plots = 2 if smote_applied else 1
    fig, axes = plt.subplots(1, n_plots, figsize=(10 if smote_applied else 5, 4))
    if n_plots == 1:
        axes = [axes]

    labels = ["Benign (0)", "Malignant (1)"]
    colors = ["#4CAF50", "#F44336"]

    for ax, counts, title in zip(
        axes,
        [before_counts, after_counts] if smote_applied else [before_counts],
        ["Before" if smote_applied else "Distribution",
         "After SMOTE"] if smote_applied else ["Distribution"]
    ):
        ax.bar(labels, counts, color=colors, edgecolor="white", linewidth=1.5)
        ax.set_title(f"Class Distribution — {title}", fontweight="bold")
        ax.set_ylabel("Count")
        for i, v in enumerate(counts):
            ax.text(i, v + max(counts) * 0.01,
                    f"{v:,}\n({100*v/sum(counts):.1f}%)",
                    ha="center", fontsize=9)

    plt.suptitle("UNSW-NB15 — Class Imbalance Analysis", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(CONFIG["output_dir"], "A_imbalance_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved       : {path}")
