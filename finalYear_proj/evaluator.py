"""
evaluator.py
────────────
Stage 7 — Final Test Evaluation

Responsibilities:
  • Compute ROC-AUC, F1, Average Precision
  • Auto-tune the classification threshold to MINIMISE false positives
    while keeping recall >= MIN_RECALL (default 0.85)
  • Print confusion matrix at both default (0.5) and tuned thresholds
  • Save evaluation plots: confusion matrix, ROC curve, PR curve

Threshold tuning strategy
  The default threshold of 0.5 can produce many false positives (normal
  flows classified as attacks).  We sweep the Precision–Recall curve and
  choose the threshold that maximises precision subject to recall >= MIN_RECALL.
  Higher threshold → model only calls something "attack" when very confident
  → fewer false positives.
"""

import os
import numpy  as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, f1_score, roc_curve,
    precision_recall_curve, average_precision_score,
)

from config  import CONFIG, banner
from trainer import predict          # shared inference helper

# Minimum recall we are willing to accept when tuning for precision
# (raise this if you can tolerate more FPs but fewer FNs)
MIN_RECALL = CONFIG.get("min_recall_threshold", 0.85)


# ─────────────────────────────────────────────────────────────────────
# THRESHOLD TUNER  — minimise FP, keep recall >= MIN_RECALL
# ─────────────────────────────────────────────────────────────────────

def _find_best_threshold(truth: np.ndarray, probs: np.ndarray,
                         min_recall: float = MIN_RECALL) -> float:
    """
    Sweep the PR curve and return the classification threshold that
    maximises precision while keeping recall >= min_recall.

    Falls back to 0.5 if no such threshold exists.
    """
    precision, recall, thresholds = precision_recall_curve(truth, probs)

    # precision / recall arrays have one more element than thresholds
    # (sklearn appends precision=1, recall=0 at the end)
    best_thresh = 0.5
    best_prec   = 0.0

    for prec, rec, thresh in zip(precision[:-1], recall[:-1], thresholds):
        if rec >= min_recall and prec > best_prec:
            best_prec   = prec
            best_thresh = thresh

    return float(best_thresh)


# ─────────────────────────────────────────────────────────────────────
# STAGE 7 — PUBLIC ENTRY POINT
# ─────────────────────────────────────────────────────────────────────

def evaluate(model, data) -> dict:
    """
    Runs final evaluation on the test split.

    Returns:
        metrics : dict with keys auc, f1, ap, cm (list),
                  best_threshold, tuned_f1, tuned_cm
    """
    banner("STAGE 7 -- FINAL TEST EVALUATION")

    _, probs, truth = predict(model, data, data.test_mask)

    # ── Default threshold (0.5) ──────────────────────────────────────
    preds_default = (probs >= 0.5).astype(int)
    cm_default    = confusion_matrix(truth, preds_default)
    f1_default    = f1_score(truth, preds_default, zero_division=0)
    auc           = roc_auc_score(truth, probs)
    ap            = average_precision_score(truth, probs)

    # ── Precision-optimised threshold ────────────────────────────────
    best_thresh   = _find_best_threshold(truth, probs, MIN_RECALL)
    preds_tuned   = (probs >= best_thresh).astype(int)
    cm_tuned      = confusion_matrix(truth, preds_tuned)
    f1_tuned      = f1_score(truth, preds_tuned, zero_division=0)

    fp_default    = cm_default[0, 1]
    fp_tuned      = cm_tuned[0, 1]

    # ── Print summary ────────────────────────────────────────────────
    print(f"\n  ROC-AUC        : {auc:.4f}")
    print(f"  Avg Precision  : {ap:.4f}")

    print(f"\n  --- Default threshold (0.50) ---")
    print(f"  F1 Score       : {f1_default:.4f}")
    print(f"  Confusion Matrix:")
    print(f"                  Pred-Normal  Pred-Attack")
    print(f"  True-Normal   {cm_default[0,0]:12,}  {cm_default[0,1]:11,}  (FP = {fp_default:,})")
    print(f"  True-Attack   {cm_default[1,0]:12,}  {cm_default[1,1]:11,}")
    print(classification_report(
        truth, preds_default,
        target_names=["Benign (0)", "Malignant (1)"],
        zero_division=0
    ))

    print(f"\n  --- Precision-optimised threshold ({best_thresh:.4f}, min_recall={MIN_RECALL}) ---")
    print(f"  F1 Score       : {f1_tuned:.4f}")
    print(f"  Confusion Matrix:")
    print(f"                  Pred-Normal  Pred-Attack")
    print(f"  True-Normal   {cm_tuned[0,0]:12,}  {cm_tuned[0,1]:11,}  (FP = {fp_tuned:,})")
    print(f"  True-Attack   {cm_tuned[1,0]:12,}  {cm_tuned[1,1]:11,}")
    print(classification_report(
        truth, preds_tuned,
        target_names=["Benign (0)", "Malignant (1)"],
        zero_division=0
    ))

    fp_reduction = fp_default - fp_tuned
    pct          = 100.0 * fp_reduction / max(fp_default, 1)
    print(f"\n  [FP Reduction]  {fp_default:,} -> {fp_tuned:,}  "
          f"(saved {fp_reduction:,} FPs = {pct:.1f}% reduction)\n")

    _save_eval_plot(truth, preds_default, preds_tuned, probs,
                    cm_default, cm_tuned, best_thresh)

    return {
        "auc"            : auc,
        "f1"             : f1_default,
        "ap"             : ap,
        "cm"             : cm_default.tolist(),
        "best_threshold" : best_thresh,
        "tuned_f1"       : f1_tuned,
        "tuned_cm"       : cm_tuned.tolist(),
        "fp_default"     : int(fp_default),
        "fp_tuned"       : int(fp_tuned),
    }


# ─────────────────────────────────────────────────────────────────────
# EVALUATION PLOT  (4 panels)
# ─────────────────────────────────────────────────────────────────────

def _save_eval_plot(truth, preds_default, preds_tuned, probs,
                    cm_default, cm_tuned, best_thresh):

    fig, axes = plt.subplots(1, 4, figsize=(22, 5))

    # ── Panel 1: Default confusion matrix ────────────────────────────
    _draw_cm(axes[0], cm_default, "Confusion Matrix (thresh=0.50)")

    # ── Panel 2: Tuned confusion matrix ──────────────────────────────
    _draw_cm(axes[1], cm_tuned,
             f"Confusion Matrix (thresh={best_thresh:.3f})\n[FP-Optimised]",
             highlight_fp=True)

    # ── Panel 3: ROC curve ───────────────────────────────────────────
    fpr, tpr, _ = roc_curve(truth, probs)
    axes[2].plot(fpr, tpr, color="#2196F3", lw=2,
                 label=f"AUC = {roc_auc_score(truth, probs):.4f}")
    axes[2].plot([0, 1], [0, 1], "--", color="gray", linewidth=0.8)
    axes[2].fill_between(fpr, tpr, alpha=0.08, color="#2196F3")
    axes[2].set_title("ROC Curve", fontweight="bold")
    axes[2].set_xlabel("False Positive Rate")
    axes[2].set_ylabel("True Positive Rate")
    axes[2].legend()

    # ── Panel 4: Precision–Recall curve + tuned threshold marker ─────
    prec, rec, threshs = precision_recall_curve(truth, probs)
    axes[3].plot(rec, prec, color="#4CAF50", lw=2,
                 label=f"AP = {average_precision_score(truth, probs):.4f}")
    axes[3].fill_between(rec, prec, alpha=0.08, color="#4CAF50")
    # Mark the chosen threshold on the PR curve
    if len(threshs) > 0:
        idx = np.searchsorted(threshs, best_thresh)
        idx = min(idx, len(rec) - 2)
        axes[3].scatter(rec[idx], prec[idx], color="#F44336", zorder=5, s=80,
                        label=f"Chosen thresh={best_thresh:.3f}")
    axes[3].axhline(0.0, color="gray", linewidth=0.5)
    axes[3].set_title("Precision-Recall Curve", fontweight="bold")
    axes[3].set_xlabel("Recall")
    axes[3].set_ylabel("Precision")
    axes[3].legend(fontsize=8)

    plt.suptitle("Model Evaluation -- Test Set (FP-Optimised)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(CONFIG["output_dir"], "eval_metrics.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved       : {path}")


def _draw_cm(ax, cm, title, highlight_fp=False):
    """Helper to draw a labelled confusion-matrix heatmap."""
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            is_fp  = (i == 0 and j == 1)
            colour = "#D32F2F" if (highlight_fp and is_fp) else (
                     "white" if cm[i, j] > cm.max() / 2 else "black")
            ax.text(j, i, f"{cm[i,j]:,}", ha="center", va="center",
                    fontsize=13, color=colour,
                    fontweight="bold" if (highlight_fp and is_fp) else "normal")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Benign", "Malignant"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Benign", "Malignant"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(title, fontweight="bold", fontsize=9)
