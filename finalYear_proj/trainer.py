"""
trainer.py
──────────
Module C — Training with Overfitting Guard

Responsibilities:
  • Class-weighted CrossEntropyLoss     → handles imbalance
  • Adam + ReduceLROnPlateau            → adaptive learning rate
  • Gradient clipping (max_norm=1.0)   → prevents exploding gradients
  • Early stopping (patience from CONFIG) → stops when val-F1 plateaus
  • Per-epoch train/val F1 + loss tracking
  • Overfitting zone detection (train-val F1 gap > 0.15)
  • Saves training curve plot
"""

import os
import numpy  as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

from config import CONFIG, DEVICE, banner


# ─────────────────────────────────────────────────────────────────────
# EARLY STOPPING
# ─────────────────────────────────────────────────────────────────────

class EarlyStopping:
    """
    Monitors val-F1.  Saves the best model state and triggers a stop
    when no improvement is seen for `patience` consecutive epochs.
    """

    def __init__(self, patience: int, min_delta: float):
        self.patience   = patience
        self.min_delta  = min_delta
        self.best_score = -np.inf
        self.counter    = 0
        self.best_state = None

    def step(self, score: float, model: nn.Module) -> bool:
        """Returns True if training should stop."""
        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.counter    = 0
            self.best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            self.counter += 1

        return self.counter >= self.patience

    def restore_best(self, model: nn.Module):
        """Loads the checkpoint with the best val-F1."""
        if self.best_state is not None:
            model.load_state_dict(self.best_state)


# ─────────────────────────────────────────────────────────────────────
# INFERENCE HELPER  (shared by trainer and evaluator)
# ─────────────────────────────────────────────────────────────────────

@torch.no_grad()
def predict(model: nn.Module, data, mask: torch.Tensor):
    """
    Run inference on nodes selected by `mask`.

    Returns:
        preds : np.ndarray  int class predictions
        probs : np.ndarray  float attack probabilities (class-1)
        truth : np.ndarray  int ground-truth labels
    """
    model.eval()
    out   = model(data.x, data.edge_index)
    preds = out[mask].argmax(dim=1).cpu().numpy()
    probs = F.softmax(out[mask], dim=1)[:, 1].cpu().numpy()
    truth = data.y[mask].cpu().numpy()
    return preds, probs, truth


# ─────────────────────────────────────────────────────────────────────
# FOCAL LOSS
# ─────────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Focal Loss to heavily penalize misclassified examples (FPs and FNs)
    while down-weighting easy, well-classified examples.
    """
    def __init__(self, alpha: torch.Tensor, gamma: float = 2.0, reduction: str = 'mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # standard cross entropy with class weights
        ce_loss = F.cross_entropy(inputs, targets, weight=self.alpha.to(inputs.device), reduction='none')
        # pt is the probability of the target class
        pt = torch.exp(-ce_loss)
        
        # focal loss formulation
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


# ─────────────────────────────────────────────────────────────────────
# MODULE C — PUBLIC ENTRY POINT
# ─────────────────────────────────────────────────────────────────────

def train(model: nn.Module, data, class_weights: torch.Tensor):
    """
    Full training loop with all overfitting guards active.

    Args:
        model         : CyberRiskGAT (already on DEVICE)
        data          : PyG Data object (already on DEVICE)
        class_weights : torch.Tensor [2] from imbalance_handler

    Returns:
        model   : best-checkpoint model
        history : dict of per-epoch metrics
    """
    banner("MODULE C — TRAINING WITH OVERFITTING GUARD")
    print(f"  Patience       : {CONFIG['patience']} epochs")
    print(f"  L2 weight decay: {CONFIG['weight_decay']}")
    print(f"  Dropout        : {CONFIG['dropout']}")
    print(f"  Grad clip      : max_norm=1.0")
    print(f"  Scheduler      : ReduceLROnPlateau (factor=0.5, patience=7)\n")

    criterion = FocalLoss(alpha=class_weights, gamma=2.0)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=CONFIG["lr"],
                                 weight_decay=CONFIG["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=7, factor=0.5)
    stopper   = EarlyStopping(CONFIG["patience"], CONFIG["min_delta"])

    history = {k: [] for k in
               ["epoch", "train_loss", "val_loss", "train_f1", "val_f1", "lr"]}

    for epoch in range(1, CONFIG["epochs"] + 1):

        # ── Train step ───────────────────────────────────────────────
        model.train()
        optimizer.zero_grad()
        out      = model(data.x, data.edge_index)
        tr_loss  = criterion(out[data.train_mask], data.y[data.train_mask])
        tr_loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # gradient clip
        optimizer.step()

        # ── Val step ─────────────────────────────────────────────────
        model.eval()
        with torch.no_grad():
            out_full = model(data.x, data.edge_index)
            val_loss = criterion(out_full[data.val_mask],
                                 data.y[data.val_mask]).item()

        tr_preds, _, tr_truth   = predict(model, data, data.train_mask)
        va_preds, _, va_truth   = predict(model, data, data.val_mask)
        tr_f1 = f1_score(tr_truth, tr_preds, zero_division=0)
        va_f1 = f1_score(va_truth, va_preds, zero_division=0)
        lr    = optimizer.param_groups[0]["lr"]

        scheduler.step(va_f1)

        # Record
        history["epoch"].append(epoch)
        history["train_loss"].append(tr_loss.item())
        history["val_loss"].append(val_loss)
        history["train_f1"].append(tr_f1)
        history["val_f1"].append(va_f1)
        history["lr"].append(lr)

        # Print every 10 epochs
        if epoch % 10 == 0 or epoch == 1:
            gap      = tr_f1 - va_f1
            gap_flag = "  ⚠️  OVERFIT" if gap > 0.15 else ""
            print(f"  Ep {epoch:3d} | "
                  f"TrLoss={tr_loss.item():.4f} ValLoss={val_loss:.4f} | "
                  f"TrF1={tr_f1:.4f} ValF1={va_f1:.4f} | "
                  f"LR={lr:.6f}{gap_flag}")

        # Early stopping check
        if stopper.step(va_f1, model):
            print(f"\n  🛑 Early stopping at epoch {epoch}  "
                  f"(best val-F1 = {stopper.best_score:.4f})")
            break

    stopper.restore_best(model)
    print(f"\n  Best Val F1 : {stopper.best_score:.4f}")

    _save_training_plot(history)
    return model, history


# ─────────────────────────────────────────────────────────────────────
# OVERFITTING CURVE PLOT
# ─────────────────────────────────────────────────────────────────────

def _save_training_plot(history: dict):
    ep  = history["epoch"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # ── Panel 1: Loss curves ────────────────────────────────────────
    axes[0].plot(ep, history["train_loss"], label="Train", color="#2196F3")
    axes[0].plot(ep, history["val_loss"],   label="Val",   color="#F44336")
    axes[0].set_title("Loss Curves",  fontweight="bold")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()

    # ── Panel 2: F1 curves ──────────────────────────────────────────
    axes[1].plot(ep, history["train_f1"], label="Train F1", color="#2196F3")
    axes[1].plot(ep, history["val_f1"],   label="Val F1",   color="#F44336")
    gap = np.array(history["train_f1"]) - np.array(history["val_f1"])
    overfit_eps = [e for e, g in zip(ep, gap) if g > 0.15]
    if overfit_eps:
        axes[1].axvspan(min(overfit_eps), max(overfit_eps),
                        alpha=0.12, color="#FF9800", label="Overfit zone")
    axes[1].set_title("F1 Score Curves", fontweight="bold")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("F1 Score")
    axes[1].legend()

    # ── Panel 3: Train–Val F1 gap ───────────────────────────────────
    axes[2].fill_between(ep, gap, 0,
                          where=(gap  > 0), color="#F44336",
                          alpha=0.4, label="Train > Val (overfit risk)")
    axes[2].fill_between(ep, gap, 0,
                          where=(gap <= 0), color="#4CAF50",
                          alpha=0.4, label="Val ≥ Train (healthy)")
    axes[2].axhline(0.15, color="#FF9800", linestyle="--",
                    label="Overfit threshold (0.15)")
    axes[2].axhline(0,    color="black",   linewidth=0.8)
    axes[2].set_title("Train–Val F1 Gap", fontweight="bold")
    axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Gap")
    axes[2].legend(fontsize=8)

    plt.suptitle("Overfitting Monitor  (Module C)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(CONFIG["output_dir"], "C_overfitting_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved       : {path}")
