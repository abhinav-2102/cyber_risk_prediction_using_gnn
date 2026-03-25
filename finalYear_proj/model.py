"""
model.py
────────
Stage 6 — GNN Model Definition

CyberRiskGAT: 3-layer Graph Attention Network with:
  • BatchNorm after each GAT layer      → stable training
  • Dropout on inputs and hidden states → regularisation
  • Residual (skip) connection          → prevents over-smoothing
  • ELU activations                     → better gradient flow than ReLU
  • Gradient clipping applied externally in trainer.py (max_norm=1.0)

Why GAT over GCN?
  GAT learns per-edge attention weights, so it can focus on the most
  suspicious neighbouring flows and ignore noise.  In a cyber-risk
  graph, this is critical: a legitimate host may occasionally talk to
  a malicious one, but that single edge should not dominate.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class CyberRiskGAT(nn.Module):
    """
    3-layer Graph Attention Network for node-level binary classification.

    Architecture:
        Input [N, F]
          └─ Linear projection (for residual path)
          └─ GAT Layer 1 → BN → ELU    output: [N, hidden*heads]
               + residual
          └─ GAT Layer 2 → BN → ELU    output: [N, hidden*heads]
          └─ GAT Layer 3 (output)       output: [N, 2]   (logits)

    Args:
        in_ch   : number of input features  (= F)
        hidden  : hidden dimension per head
        heads   : number of attention heads
        dropout : dropout probability
    """

    def __init__(self, in_ch: int, hidden: int, heads: int, dropout: float):
        super().__init__()

        self.dropout = dropout

        # Residual projection: map input to hidden*heads space
        self.proj = nn.Linear(in_ch, hidden * heads, bias=False)

        # GAT layers
        self.conv1 = GATConv(in_ch,        hidden, heads=heads,
                             dropout=dropout, concat=True)
        self.conv2 = GATConv(hidden*heads, hidden, heads=heads,
                             dropout=dropout, concat=True)
        self.conv3 = GATConv(hidden*heads, 2,      heads=1,
                             dropout=dropout, concat=False)

        # Batch normalisation (applied after conv, before activation)
        self.bn1 = nn.BatchNorm1d(hidden * heads)
        self.bn2 = nn.BatchNorm1d(hidden * heads)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x          : node feature matrix  [N, F]
            edge_index : graph connectivity   [2, E]

        Returns:
            logits     : raw class scores     [N, 2]
        """
        # Compute residual from original input
        residual = self.proj(x)                                  # [N, hidden*heads]

        # Layer 1
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv1(x, edge_index)                            # [N, hidden*heads]
        x = F.elu(self.bn1(x))

        # Residual merge (helps gradient flow in deep GNNs)
        x = x + residual

        # Layer 2
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)                            # [N, hidden*heads]
        x = F.elu(self.bn2(x))

        # Output layer (no activation — raw logits for CrossEntropyLoss)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv3(x, edge_index)                            # [N, 2]

        return x


def build_model(in_channels: int) -> CyberRiskGAT:
    """
    Convenience factory that reads hyper-params from CONFIG.

    Args:
        in_channels : number of node features

    Returns:
        Initialised CyberRiskGAT (not yet moved to DEVICE)
    """
    from config import CONFIG, banner

    banner("STAGE 6 — MODEL INITIALISATION")

    model = CyberRiskGAT(
        in_ch   = in_channels,
        hidden  = CONFIG["hidden_dim"],
        heads   = CONFIG["num_heads"],
        dropout = CONFIG["dropout"],
    )

    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Architecture : CyberRiskGAT  (3-layer GAT + BN + Residual)")
    print(f"  Parameters   : {total:,}")
    print(f"  Input dim    : {in_channels}")
    print(f"  Hidden dim   : {CONFIG['hidden_dim']} × {CONFIG['num_heads']} heads")
    print(f"  Output dim   : 2  (Benign / Malignant)")
    print(f"  Overfitting guards:")
    print(f"    • Dropout({CONFIG['dropout']})")
    print(f"    • L2 weight_decay({CONFIG['weight_decay']})")
    print(f"    • Gradient clipping (max_norm=1.0) — applied in trainer")
    print(f"    • BatchNorm on hidden layers")
    print(f"    • Residual connections")
    print(f"    • Early stopping (patience={CONFIG['patience']})")

    return model
