"""
explainer.py
────────────
Module D — Explainable AI  (SHAP + LIME)

D1. SHAP KernelExplainer
    • Model-agnostic global feature importance
    • Beeswarm plot (feature value × SHAP impact)

D2. LIME Local Explainer
    • Explains one Attack prediction and one Normal prediction
    • Shows which features drove each individual decision

D3. SHAP vs LIME comparison
    • Side-by-side normalised importance bar chart

The GNNWrapper makes the GNN compatible with both libraries by
treating node-feature perturbation as the explanation mechanism.
"""

import os
import numpy  as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config  import CONFIG, banner, try_import
from trainer import predict


# ─────────────────────────────────────────────────────────────────────
# GNN WRAPPER — sklearn-compatible predict_proba
# ─────────────────────────────────────────────────────────────────────

class GNNWrapper:
    """
    Adapts the GNN for SHAP / LIME by accepting a 2-D numpy array
    and returning class probabilities.

    Each row in X_perturbed is treated as a perturbed feature vector
    applied to the target node(s).  Because GNNs are transductive,
    this is an approximation — the standard approach in GNN-XAI research.
    """

    def __init__(self, model, data, node_indices: np.ndarray):
        self.model        = model
        self.data         = data
        self.node_indices = node_indices
        self.device       = next(model.parameters()).device

    def predict_proba(self, X_perturbed: np.ndarray) -> np.ndarray:
        """X_perturbed: [n_samples, n_features]  →  [n_samples, 2]"""
        self.model.eval()
        results = []
        with torch.no_grad():
            for row in X_perturbed:
                x_copy = self.data.x.clone()
                x_copy[self.node_indices] = torch.tensor(
                    np.tile(row, (len(self.node_indices), 1)),
                    dtype=torch.float,
                ).to(self.device)
                out   = self.model(x_copy, self.data.edge_index)
                probs = F.softmax(out[self.node_indices], dim=1)[:, 1].mean().item()
                results.append([1.0 - probs, probs])
        return np.array(results)


# ─────────────────────────────────────────────────────────────────────
# D1 — SHAP
# ─────────────────────────────────────────────────────────────────────

def run_shap(model, data, X_test_scaled: np.ndarray,
             feature_names: list) -> dict | None:
    banner("MODULE D1 — SHAP  (KernelExplainer)")

    shap = try_import("shap")
    if shap is None:
        print("  [SKIP] Install with: pip install shap")
        return None

    test_idx  = torch.where(data.test_mask)[0].cpu().numpy()
    n_bg      = min(CONFIG["shap_samples"], len(test_idx))
    n_exp     = min(5, len(test_idx))

    rng       = np.random.default_rng(CONFIG["seed"])
    bg_idx    = rng.choice(test_idx, n_bg,  replace=False)
    exp_idx   = rng.choice(test_idx, n_exp, replace=False)

    # We need rows of X_test_scaled that correspond to bg_idx / exp_idx
    # test_idx[k] = global node index; we need the position within test split
    pos_map   = {g: i for i, g in enumerate(test_idx)}
    bg_rows   = np.array([pos_map[i] for i in bg_idx if i in pos_map])
    exp_rows  = np.array([pos_map[i] for i in exp_idx if i in pos_map])

    background = X_test_scaled[bg_rows]
    explain_X  = X_test_scaled[exp_rows]

    wrapper    = GNNWrapper(model, data, exp_idx)

    print(f"  Background samples : {len(background)}")
    print(f"  Explain samples    : {len(explain_X)}")
    print(f"  Running KernelSHAP  (may take 1–2 min)...")

    explainer   = shap.KernelExplainer(wrapper.predict_proba, background)
    shap_values = explainer.shap_values(explain_X, nsamples=10, silent=True)

    # Class-1 (Attack) SHAP values
    sv = shap_values[1] if isinstance(shap_values, list) else shap_values

    mean_abs  = np.abs(sv).mean(axis=0)
    top_idx   = np.argsort(mean_abs)[::-1][:CONFIG["xai_top_k"]]
    top_feats = [feature_names[i] for i in top_idx]
    top_vals  = mean_abs[top_idx]

    print(f"\n  Top-{CONFIG['xai_top_k']} features  (mean |SHAP|, Attack class):")
    for name, val in zip(top_feats, top_vals):
        bar = "█" * int(val / max(top_vals) * 20)
        print(f"    {name:<30s}  {val:.5f}  {bar}")

    _save_shap_plot(sv, explain_X, feature_names, top_idx)

    return {"top_features": top_feats, "mean_abs_shap": top_vals.tolist()}


def _save_shap_plot(sv, X_explain, feature_names, top_idx):
    k      = CONFIG["xai_top_k"]
    fidx   = top_idx[:k]
    fnames = [feature_names[i] for i in fidx]
    vals   = np.abs(sv[:, fidx]).mean(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Bar chart
    axes[0].barh(fnames[::-1], vals[::-1], color="#9C27B0", edgecolor="white")
    axes[0].set_title(f"SHAP — Top {k} Global Feature Importances\n(Attack class)",
                      fontweight="bold")
    axes[0].set_xlabel("Mean |SHAP value|")

    # Beeswarm scatter
    for i, fi in enumerate(fidx):
        feat_vals = X_explain[:, fi]
        shap_v    = sv[:, fi]
        norm      = (feat_vals - feat_vals.min()) / (feat_vals.ptp() + 1e-8)
        scatter   = axes[1].scatter(
            shap_v,
            np.full_like(shap_v, k - 1 - i) + np.random.uniform(-0.3, 0.3, len(shap_v)),
            c=norm, cmap="RdYlBu_r", alpha=0.6, s=15
        )

    axes[1].set_yticks(range(k))
    axes[1].set_yticklabels(fnames[::-1])
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_xlabel("SHAP value  →  impact on Attack prediction")
    axes[1].set_title("SHAP Beeswarm\n(colour: blue=low feature value, red=high)",
                      fontweight="bold")
    plt.colorbar(scatter, ax=axes[1], label="Feature value (normalised)")

    plt.suptitle("SHAP Explainability — GNN Cyber Risk", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(CONFIG["output_dir"], "D1_shap_explanation.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved       : {path}")


# ─────────────────────────────────────────────────────────────────────
# D2 — LIME
# ─────────────────────────────────────────────────────────────────────

def run_lime(model, data, X_test_scaled: np.ndarray,
             y_test: np.ndarray, feature_names: list) -> list | None:
    banner("MODULE D2 — LIME  (Local Interpretable Model-agnostic Explanations)")

    lime_mod = try_import("lime", "lime")
    if lime_mod is None:
        print("  [SKIP] Install with: pip install lime")
        return None

    from lime.lime_tabular import LimeTabularExplainer

    test_idx = torch.where(data.test_mask)[0].cpu().numpy()
    pos_map  = {g: i for i, g in enumerate(test_idx)}

    # Find one attack node and one normal node in the test split
    attack_nodes = test_idx[y_test == 1]
    normal_nodes = test_idx[y_test == 0]
    cases = []
    if len(attack_nodes): cases.append(("Attack Instance", int(attack_nodes[0])))
    if len(normal_nodes): cases.append(("Normal Instance", int(normal_nodes[0])))
    if not cases:
        cases = [("Node 0", int(test_idx[0])), ("Node 1", int(test_idx[1]))]

    explainer = LimeTabularExplainer(
        training_data         = X_test_scaled,
        feature_names         = feature_names,
        class_names           = ["Normal", "Attack"],
        discretize_continuous = True,
        random_state          = CONFIG["seed"],
    )

    fig, axes = plt.subplots(1, len(cases), figsize=(16, 7))
    if len(cases) == 1:
        axes = [axes]

    lime_results = []

    for ax, (label, node_idx) in zip(axes, cases):
        print(f"\n  Explaining [{label}]  (node index={node_idx})")

        row_pos  = pos_map.get(node_idx, 0)
        instance = X_test_scaled[row_pos]

        wrapper = GNNWrapper(model, data, np.array([node_idx]))
        exp     = explainer.explain_instance(
            data_row  = instance,
            predict_fn= wrapper.predict_proba,
            num_features = CONFIG["xai_top_k"],
            num_samples  = CONFIG["lime_samples"],
            labels       = (1,),
        )

        feat_weights = exp.as_list(label=1)
        feats   = [fw[0] for fw in feat_weights]
        weights = [fw[1] for fw in feat_weights]
        colors  = ["#F44336" if w > 0 else "#4CAF50" for w in weights]

        ax.barh(range(len(feats)), weights, color=colors, edgecolor="white")
        ax.set_yticks(range(len(feats)))
        ax.set_yticklabels(feats, fontsize=8)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"LIME — {label}\n(red = pushes Attack | green = pushes Normal)",
                     fontweight="bold")
        ax.set_xlabel("LIME weight")

        lime_results.append({"case": label, "features": feats, "weights": weights})
        print(f"    Top features : {feats[:5]}")

    plt.suptitle("LIME Local Explanations — GNN Cyber Risk", fontsize=13, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(CONFIG["output_dir"], "D2_lime_explanation.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved       : {path}")

    return lime_results


# ─────────────────────────────────────────────────────────────────────
# D3 — SHAP vs LIME COMPARISON
# ─────────────────────────────────────────────────────────────────────

def plot_xai_comparison(shap_result: dict | None, lime_result: list | None):
    if shap_result is None or lime_result is None:
        print("  [SKIP] D3 skipped — SHAP or LIME result missing")
        return

    banner("MODULE D3 — XAI FEATURE IMPORTANCE COMPARISON  (SHAP vs LIME)")

    lime_agg: dict = {}
    for case in lime_result:
        for feat, w in zip(case["features"], case["weights"]):
            key = feat.split(" ")[0]           # LIME bins feature names
            lime_agg[key] = lime_agg.get(key, 0) + abs(w)

    shap_feats = shap_result["top_features"]
    shap_vals  = np.array(shap_result["mean_abs_shap"])

    norm_shap = shap_vals / shap_vals.max()
    lime_vals = np.array([lime_agg.get(f.split(" ")[0], 0) for f in shap_feats])
    norm_lime = lime_vals / lime_vals.max() if lime_vals.max() > 0 else lime_vals

    fig, ax = plt.subplots(figsize=(12, 6))
    x     = np.arange(len(shap_feats))
    width = 0.35

    ax.bar(x - width/2, norm_shap, width, label="SHAP (normalised)", color="#9C27B0")
    ax.bar(x + width/2, norm_lime, width, label="LIME (normalised)", color="#FF9800")
    ax.set_xticks(x)
    ax.set_xticklabels(shap_feats, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Normalised Importance")
    ax.set_title("SHAP vs LIME — Feature Importance Agreement", fontweight="bold")
    ax.legend()

    plt.tight_layout()
    path = os.path.join(CONFIG["output_dir"], "D3_shap_vs_lime.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved       : {path}")
