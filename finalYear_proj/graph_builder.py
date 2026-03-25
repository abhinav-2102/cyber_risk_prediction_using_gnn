"""
graph_builder.py
────────────────
Stage 5 — Graph Construction

Builds a host-communication graph from scaled node features:
  • Nodes  = individual network flows (one row in UNSW-NB15)
  • Edges  = flows sharing the same source IP (same-host behaviour)
  • Self-loops added for GNN stability

Returns a PyTorch Geometric Data object with train / val / test masks.
"""

import numpy as np
import pandas as pd
import torch
from torch_geometric.data  import Data
from torch_geometric.utils import add_self_loops

from config import CONFIG, banner


# ─────────────────────────────────────────────────────────────────────
# STAGE 5 — PUBLIC ENTRY POINT
# ─────────────────────────────────────────────────────────────────────

def build_graph(X: np.ndarray, y: np.ndarray,
                src_ips: pd.Series, dst_ips: pd.Series,
                train_mask: np.ndarray,
                val_mask:   np.ndarray,
                test_mask:  np.ndarray) -> Data:
    """
    Constructs the PyG Data object.

    Graph semantics:
      An edge exists between two flows if they share the same source IP.
      This captures host-level behaviour patterns: flows from the same
      machine tend to exhibit correlated risk signatures.

    Args:
        X           : scaled node feature matrix  [N, F]
        y           : integer labels              [N]
        src_ips     : raw source IP strings       [N]
        dst_ips     : raw destination IP strings  [N]
        train_mask  : boolean array               [N]
        val_mask    : boolean array               [N]
        test_mask   : boolean array               [N]

    Returns:
        data : torch_geometric.data.Data
    """
    banner("STAGE 5 — GRAPH CONSTRUCTION")

    n = len(X)
    edge_src, edge_dst = _build_edges(src_ips, dst_ips, n)

    edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
    edge_index, _ = add_self_loops(edge_index, num_nodes=n)

    data = Data(
        x          = torch.tensor(X,          dtype=torch.float),
        edge_index = edge_index,
        y          = torch.tensor(y,          dtype=torch.long),
        train_mask = torch.tensor(train_mask, dtype=torch.bool),
        val_mask   = torch.tensor(val_mask,   dtype=torch.bool),
        test_mask  = torch.tensor(test_mask,  dtype=torch.bool),
    )

    print(f"  Nodes      : {data.num_nodes:,}")
    print(f"  Edges      : {data.num_edges:,}  (incl. self-loops)")
    print(f"  Features   : {data.num_node_features}")
    print(f"  Train / Val / Test : "
          f"{train_mask.sum():,} / {val_mask.sum():,} / {test_mask.sum():,}")

    return data


# ─────────────────────────────────────────────────────────────────────
# EDGE CONSTRUCTION
# ─────────────────────────────────────────────────────────────────────

def _build_edges(src_ips: pd.Series, dst_ips: pd.Series, n: int,
                 max_per_ip: int = 50):
    """
    Connects flows that share the same source IP.

    max_per_ip limits connections per IP to avoid O(n²) blowup
    on high-traffic hosts (capped at 50 flows → max 1225 edges per IP).
    """
    ip_to_nodes: dict = {}
    for i, (s, d) in enumerate(zip(src_ips, dst_ips)):
        ip_to_nodes.setdefault(s, []).append(i)
        ip_to_nodes.setdefault(d, []).append(i)

    edge_src, edge_dst = [], []

    for ip, node_list in ip_to_nodes.items():
        node_list = node_list[:max_per_ip]
        for i in range(len(node_list)):
            for j in range(i + 1, len(node_list)):
                # Undirected: add both directions
                edge_src += [node_list[i], node_list[j]]
                edge_dst += [node_list[j], node_list[i]]

    return edge_src, edge_dst
