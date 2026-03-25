"""
config.py
─────────
Single source of truth for all pipeline settings, constants, and seeds.
Edit values here — every other module imports from this file.
"""

import os
import torch
import numpy as np

# ─────────────────────────────────────────────────────────────────────
# PIPELINE CONFIGURATION
# ─────────────────────────────────────────────────────────────────────
CONFIG = {
    # ── Data paths ──────────────────────────────────────────────────
    "train_csv"              : r"C:\Users\ABHINAV SHARMA\Downloads\finalYear_proj-20260313T202832Z-3-001\finalYear_proj\UNSW_NB15_training-set.csv\UNSW_NB15_training-set.csv",
    "test_csv"               : r"C:\Users\ABHINAV SHARMA\Downloads\finalYear_proj-20260313T202832Z-3-001\finalYear_proj\UNSW_NB15_testing-set.csv\UNSW_NB15_testing-set.csv",
    "src_ip_col"             : "srcip",
    "dst_ip_col"             : "dstip",

    # ── Model hyper-parameters ───────────────────────────────────────
    "hidden_dim"             : 128,
    "num_heads"              : 8,
    "dropout"                : 0.3,
    "lr"                     : 1e-3,
    "weight_decay"           : 5e-4,
    "epochs"                 : 20,

    # ── Early stopping ───────────────────────────────────────────────
    "patience"               : 7,
    "min_delta"              : 1e-4,

    # ── Imbalance (Module A) ─────────────────────────────────────────
    "use_smote"              : True,
    "imbalance_ratio_warn"   : 3.0,   # warn + apply SMOTE if ratio > this

    # ── Data leak detection (Module B) ──────────────────────────────
    "leak_corr_thresh"       : 0.95,  # flag features correlated > this with label

    # ── Explainability (Module D) ────────────────────────────────────
    "shap_samples"           : 10,
    "lime_samples"           : 10,
    "xai_top_k"              : 15,

    # ── Misc ─────────────────────────────────────────────────────────
    "seed"                   : 42,
    "output_dir"             : "outputs",

    # ── FP-reduction threshold tuning (Module C evaluator) ───────────
    # The evaluator will choose the decision threshold that maximises
    # precision while keeping recall >= this value.
    # Raise this (e.g. 0.90) to tolerate even fewer FPs at the cost of
    # slightly more FNs. Lower it for fewer FNs.
    "min_recall_threshold"   : 0.85,
}

# ─────────────────────────────────────────────────────────────────────
# DATASET SCHEMA CONSTANTS
# ─────────────────────────────────────────────────────────────────────

# Columns to exclude from the feature matrix
COLS_TO_DROP = [
    "srcip", "dstip",        # identifiers (used only for graph edges)
    "sport", "dsport",       # high-cardinality port strings
    "stime", "ltime",        # raw timestamps → temporal leakage
    "attack_cat",            # multi-class string label (we use binary 'label')
]

# Columns with intentional heavy nulls in UNSW-NB15 → fill with 0
HIGH_NULL_COLS = ["ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd"]

# Categorical columns to label-encode
CATEGORICAL_COLS = ["proto", "state", "service"]

# ─────────────────────────────────────────────────────────────────────
# GLOBAL SETUP  (runs once on import)
# ─────────────────────────────────────────────────────────────────────
os.makedirs(CONFIG["output_dir"], exist_ok=True)
torch.manual_seed(CONFIG["seed"])
np.random.seed(CONFIG["seed"])

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────────────────────────────
# SHARED UTILITY
# ─────────────────────────────────────────────────────────────────────
def banner(title: str):
    """Prints a styled section header."""
    w = 65
    print(f"\n{'═' * w}")
    print(f"  {title}")
    print(f"{'═' * w}")


def try_import(pkg: str, pip_name: str = None):
    """Lazy import with a helpful install message on failure."""
    import importlib
    try:
        return importlib.import_module(pkg)
    except ImportError:
        pip_name = pip_name or pkg
        print(f"  [WARN] '{pkg}' not installed. Run: pip install {pip_name}")
        return None
