"""
run_pipeline.py
───────────────
▶  python run_pipeline.py

Single entry-point that orchestrates the complete
UNSW-NB15 GNN Cyber Risk Prediction pipeline.

Execution order:
  Stage 1  data_loader      → load CSV / synthetic data
  Stage 2  data_loader      → clean nulls, fix dtypes
  Stage 3  preprocessor     → feature engineering
  Stage 4  preprocessor     → StandardScaler normalisation
  Module A imbalance_handler→ SMOTE + class weights
  Module B leak_detector    → 4-way leakage checks
  Stage 5  graph_builder    → host-communication graph
  Stage 6  model            → build CyberRiskGAT
  Module C trainer          → train with overfitting guard
  Stage 7  evaluator        → test metrics + plots
  Module D explainer        → SHAP + LIME + comparison
"""

import os, sys, json
import numpy  as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ── Add src/ to path so all modules are importable ───────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from config           import CONFIG, DEVICE, banner
from data_loader      import load_data, clean_data
from preprocessor     import engineer_features, normalize_features
from imbalance_handler import check_and_fix_imbalance
from leak_detector    import check_data_leakage
from graph_builder    import build_graph
from model            import build_model
from trainer          import train, predict
from evaluator        import evaluate
from explainer        import run_shap, run_lime, plot_xai_comparison


# ─────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────

def run_pipeline():
    print("\n" + "█" * 65)
    print("  UNSW-NB15  GNN CYBER RISK PREDICTION PIPELINE  v2.0")
    print("  Modules: Imbalance | Leak Detection | Overfit Guard | XAI")
    print(f"  Device : {DEVICE}")
    print("█" * 65)

    # ── Stage 1 & 2 : Load + Clean ───────────────────────────────────
    df = load_data()
    df, src_ips_full, dst_ips_full = clean_data(df)

    # ── Stage 3 : Feature Engineering ───────────────────────────────
    X, y, feature_names = engineer_features(df)

    # Align IPs with cleaned df index
    src_ips = (src_ips_full.iloc[df.index].reset_index(drop=True)
               if src_ips_full is not None
               else pd.Series(["0.0.0.0"] * len(X)))
    dst_ips = (dst_ips_full.iloc[df.index].reset_index(drop=True)
               if dst_ips_full is not None
               else pd.Series(["0.0.0.0"] * len(X)))

    # ── Train 60% / Val 20% / Test 20%  (stratified) ─────────────────
    banner("SPLIT — Train 60% / Val 20% / Test 20%  (stratified)")
    idx = np.arange(len(X))
    idx_tv,    idx_test  = train_test_split(idx,    test_size=0.20,
                                            stratify=y,       random_state=CONFIG["seed"])
    idx_train, idx_val   = train_test_split(idx_tv, test_size=0.25,
                                            stratify=y[idx_tv], random_state=CONFIG["seed"])
    print(f"  Train  : {len(idx_train):,}  ({100*len(idx_train)/len(X):.0f}%)")
    print(f"  Val    : {len(idx_val):,}    ({100*len(idx_val)/len(X):.0f}%)")
    print(f"  Test   : {len(idx_test):,}   ({100*len(idx_test)/len(X):.0f}%)")

    # ── Stage 4 : Normalise (fit on train only) ───────────────────────
    Xtr_s, Xte_s, scaler = normalize_features(X[idx_train], X[idx_test])
    Xva_s = scaler.transform(X[idx_val])

    # ── Module A : Imbalance ─────────────────────────────────────────
    Xtr_s, y_tr_out, class_weights = check_and_fix_imbalance(
        Xtr_s, y[idx_train], feature_names)

    # ── Module B : Leak Detection ────────────────────────────────────
    leak_report = check_data_leakage(
        Xtr_s, y_tr_out, Xte_s, y[idx_test], feature_names)

    # ── Stage 5 : Build Graph ────────────────────────────────────────
    # Reconstruct full scaled matrix in original-node order
    X_full    = np.zeros((len(X), Xtr_s.shape[1]), dtype=np.float32)
    X_full[idx_train] = Xtr_s[:len(idx_train)]
    X_full[idx_val]   = Xva_s
    X_full[idx_test]  = Xte_s

    tr_mask = np.zeros(len(X), bool);  tr_mask[idx_train] = True
    va_mask = np.zeros(len(X), bool);  va_mask[idx_val]   = True
    te_mask = np.zeros(len(X), bool);  te_mask[idx_test]  = True

    data = build_graph(X_full, y, src_ips, dst_ips, tr_mask, va_mask, te_mask)
    data = data.to(DEVICE)

    # ── Stage 6 : Build Model ────────────────────────────────────────
    model = build_model(in_channels=data.num_node_features).to(DEVICE)

    # ── Module C : Train ─────────────────────────────────────────────
    model, history = train(model, data, class_weights)

    # ── Stage 7 : Evaluate ───────────────────────────────────────────
    metrics = evaluate(model, data)

    # ── Module D : Explainability ────────────────────────────────────
    shap_result = run_shap(model, data, Xte_s, feature_names)

    _, _, y_test_np = predict(model, data, data.test_mask)
    lime_result = run_lime(model, data, Xte_s, y_test_np, feature_names)

    plot_xai_comparison(shap_result, lime_result)

    # ── Save checkpoint + JSON report ────────────────────────────────
    import torch
    ckpt = os.path.join(CONFIG["output_dir"], "cyber_risk_gat_v2.pt")
    torch.save({
        "model_state_dict" : model.state_dict(),
        "config"           : CONFIG,
        "feature_names"    : feature_names,
        "metrics"          : metrics,
        "leak_report"      : leak_report,
    }, ckpt)

    report = {
        "metrics"    : {k: (v if not hasattr(v, "tolist") else v.tolist())
                        for k, v in metrics.items()},
        "leak_report": leak_report,
        "shap_top"   : shap_result["top_features"] if shap_result else [],
    }
    rpt = os.path.join(CONFIG["output_dir"], "pipeline_report.json")
    with open(rpt, "w") as f:
        json.dump(report, f, indent=2)

    # ── Final summary ────────────────────────────────────────────────
    banner("PIPELINE COMPLETE ✅")
    print(f"  ROC-AUC  : {metrics['auc']:.4f}")
    print(f"  F1 Score : {metrics['f1']:.4f}")
    print(f"  Avg Prec : {metrics['ap']:.4f}")
    print(f"\n  Outputs saved to → {CONFIG['output_dir']}/")
    for fname in [
        "A_imbalance_distribution.png",
        "B_data_leak_correlation.png",
        "C_overfitting_curves.png",
        "eval_metrics.png",
        "D1_shap_explanation.png",
        "D2_lime_explanation.png",
        "D3_shap_vs_lime.png",
        "cyber_risk_gat_v2.pt",
        "pipeline_report.json",
    ]:
        print(f"  ├── {fname}")
    print()


# ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_pipeline()
