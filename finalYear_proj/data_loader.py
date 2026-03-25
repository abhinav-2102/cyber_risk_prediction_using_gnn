"""
data_loader.py
──────────────
Stage 1 — Data Loading
Stage 2 — Data Cleaning

Responsibilities:
  • Load UNSW-NB15 CSV files (or generate synthetic demo data)
  • Drop nulls, fix dtypes, validate labels
  • Return cleaned DataFrame + raw IP series for graph construction
"""

import os
import numpy  as np
import pandas as pd

from config import CONFIG, HIGH_NULL_COLS, banner


# ─────────────────────────────────────────────────────────────────────
# STAGE 1 — LOADING
# ─────────────────────────────────────────────────────────────────────

def load_data() -> pd.DataFrame:
    """
    Loads UNSW_NB15_training-set.csv + UNSW_NB15_testing-set.csv.
    Falls back to synthetic demo data if files are not found.
    """
    banner("STAGE 1 — DATA LOADING")

    train_path = CONFIG["train_csv"]
    test_path  = CONFIG["test_csv"]

    if os.path.exists(train_path) and os.path.exists(test_path):
        train_df = pd.read_csv(train_path, low_memory=False)
        test_df  = pd.read_csv(test_path,  low_memory=False)
        df = pd.concat([train_df, test_df], ignore_index=True)
        print(f"  Loaded real CSVs : {df.shape}")
    else:
        print("  [WARN] CSVs not found — generating synthetic UNSW-NB15 demo data")
        print(f"         Place '{train_path}' and '{test_path}' here to use real data")
        df = _generate_synthetic(n=6000)

    return df


def _generate_synthetic(n: int = 6000) -> pd.DataFrame:
    """
    Generates synthetic data matching the UNSW-NB15 schema.
    Useful for testing the pipeline without the real dataset.
    Attack rate is ~22% to simulate real-world imbalance.
    """
    rng = np.random.default_rng(CONFIG["seed"])

    ip_pool     = [f"192.168.{rng.integers(0,5)}.{rng.integers(1,255)}" for _ in range(30)]
    proto_pool  = ["tcp", "udp", "unas", "ospf", "arp"]
    state_pool  = ["FIN", "INT", "CON", "REQ", "RST", "URN", "PAR", "ECO"]
    svc_pool    = ["-", "http", "ftp", "ssh", "smtp", "pop3", "dns", "ssl"]
    cat_pool    = ["Normal","Fuzzers","Backdoors","DoS","Exploits",
                   "Generic","Reconnaissance","Shellcode","Worms"]

    labels = rng.choice([0, 1], n, p=[0.78, 0.22])

    return pd.DataFrame({
        "srcip"           : rng.choice(ip_pool, n),
        "sport"           : rng.integers(1024, 65535, n).astype(str),
        "dstip"           : rng.choice(ip_pool, n),
        "dsport"          : rng.integers(1, 1024, n).astype(str),
        "proto"           : rng.choice(proto_pool, n),
        "state"           : rng.choice(state_pool, n),
        "dur"             : rng.exponential(1.0, n),
        "sbytes"          : rng.integers(0, 100000, n),
        "dbytes"          : rng.integers(0, 100000, n),
        "sttl"            : rng.integers(0, 255, n),
        "dttl"            : rng.integers(0, 255, n),
        "sloss"           : rng.integers(0, 50, n),
        "dloss"           : rng.integers(0, 50, n),
        "service"         : rng.choice(svc_pool, n),
        "sload"           : rng.exponential(1000, n),
        "dload"           : rng.exponential(1000, n),
        "spkts"           : rng.integers(1, 500, n),
        "dpkts"           : rng.integers(1, 500, n),
        "swin"            : rng.integers(0, 255, n),
        "dwin"            : rng.integers(0, 255, n),
        "stcpb"           : rng.integers(0, int(1e9), n),
        "dtcpb"           : rng.integers(0, int(1e9), n),
        "smeansz"         : rng.integers(0, 1500, n),
        "dmeansz"         : rng.integers(0, 1500, n),
        "trans_depth"     : rng.integers(0, 10, n),
        "res_bdy_len"     : rng.integers(0, 10000, n),
        "sjit"            : rng.exponential(10, n),
        "djit"            : rng.exponential(10, n),
        "stime"           : rng.integers(0, int(1e9), n),
        "ltime"           : rng.integers(0, int(1e9), n),
        "sintpkt"         : rng.exponential(1, n),
        "dintpkt"         : rng.exponential(1, n),
        "tcprtt"          : rng.exponential(0.5, n),
        "synack"          : rng.exponential(0.1, n),
        "ackdat"          : rng.exponential(0.1, n),
        "is_sm_ips_ports" : rng.integers(0, 2, n),
        "ct_state_ttl"    : rng.integers(0, 6, n),
        "ct_flw_http_mthd": np.where(rng.random(n) < 0.3, np.nan, rng.integers(0,5,n)),
        "is_ftp_login"    : np.where(rng.random(n) < 0.4, np.nan, rng.integers(0,2,n)),
        "ct_ftp_cmd"      : np.where(rng.random(n) < 0.4, np.nan, rng.integers(0,5,n)),
        "ct_srv_src"      : rng.integers(1, 50, n),
        "ct_srv_dst"      : rng.integers(1, 50, n),
        "ct_dst_ltm"      : rng.integers(1, 50, n),
        "ct_src_ltm"      : rng.integers(1, 50, n),
        "ct_src_dport_ltm": rng.integers(1, 50, n),
        "ct_dst_sport_ltm": rng.integers(1, 50, n),
        "ct_dst_src_ltm"  : rng.integers(1, 50, n),
        "attack_cat"      : rng.choice(cat_pool, n),
        "label"           : labels,
    })


# ─────────────────────────────────────────────────────────────────────
# STAGE 2 — CLEANING
# ─────────────────────────────────────────────────────────────────────

def clean_data(df: pd.DataFrame):
    """
    Full cleaning pipeline:
      1. Preserve IP columns (needed later for graph edge construction)
      2. Fix ct_ftp_cmd dtype (sometimes stored as mixed string/int)
      3. Fill intentionally-null cols with 0
      4. Drop rows with null labels
      5. Drop remaining null rows
      6. Validate and cast label to int {0, 1}

    Returns:
        df_clean  : cleaned DataFrame
        src_ips   : raw srcip Series (aligned with original index)
        dst_ips   : raw dstip Series (aligned with original index)
    """
    banner("STAGE 2 — DATA CLEANING")
    print(f"  Raw shape : {df.shape}")

    # ── 2a. Preserve IPs before any dropping ─────────────────────────
    src_col = CONFIG["src_ip_col"]
    dst_col = CONFIG["dst_ip_col"]
    src_ips = df[src_col].copy() if src_col in df.columns else None
    dst_ips = df[dst_col].copy() if dst_col in df.columns else None

    # ── 2b. Fix mixed-type column ─────────────────────────────────────
    if "ct_ftp_cmd" in df.columns:
        df["ct_ftp_cmd"] = pd.to_numeric(df["ct_ftp_cmd"], errors="coerce")

    # ── 2c. Fill known intentional nulls ─────────────────────────────
    for col in HIGH_NULL_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # ── 2d. Drop rows missing the target label ────────────────────────
    before = len(df)
    df = df.dropna(subset=["label"])
    print(f"  Dropped {before - len(df):,} rows — null label")

    # ── 2e. Drop remaining null rows ──────────────────────────────────
    before = len(df)
    df = df.dropna()
    print(f"  Dropped {before - len(df):,} rows — other nulls")

    # ── 2f. Cast and validate label ───────────────────────────────────
    df["label"] = df["label"].astype(int)
    assert df["label"].isin([0, 1]).all(), \
        "Labels must be binary {0, 1}. Check your dataset."

    vc = df["label"].value_counts().to_dict()
    print(f"  Clean shape : {df.shape}")
    print(f"  Label counts: Normal(0)={vc.get(0,0):,}  Attack(1)={vc.get(1,0):,}")

    return df, src_ips, dst_ips
