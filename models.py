"""Architecture definitions for spreadsheet structure understanding.

All models share :class:`BaseSpreadsheetModel` which exposes a uniform
interface for multi-task learning:

1. ``forward(x, edge_index, edge_attr)`` -> node embeddings *h*
2. ``classify_nodes(h)`` -> (N, num_classes) logits
3. ``predict_edges(h, pairs)`` -> (E,) hierarchical edge logits
4. ``predict_table_edges(h, pairs)`` -> (E,) table-boundary logits

Graph-structure-learning models additionally expose:

5. ``predict_adjacency(h, ...)`` -> dict of adjacency logit matrices

Baseline Architectures (graph refinement)
------------------------------------------
* **GATModel** — 3-layer GATConv with residual + LayerNorm (primary model)
* **GCNModel** — same topology, GCNConv instead of GATConv
* **GraphTransformerModel** — local GAT + global MultiheadAttention per layer
* **MLPModel** — no message passing; proves graph structure matters
* **SequenceTransformerModel** — row-major sequence with 2-D pos encoding

Graph Structure Learning Architectures
---------------------------------------
* **AdjTransformerModel** — Transformer + σ(QK^T) adjacency heads (ClusterTabNet-style)
* **SpatialEdgeTransformerModel** — spatial-biased Transformer + pairwise edge scorer
* **DualModalityGNNModel** — dual encoder + learned k-NN graph + graph reasoning

Published Baseline Comparisons
-------------------------------
* **LayoutLMClassifier** — LayoutLMv3 backbone + classification head (frozen or fine-tuned)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv

from label_utils import (
    NUM_CLASSES, NUM_COARSE_CLASSES, MAX_HEADER_LEVEL,
    fine_to_coarse_idx, COARSE_LABEL2IDX,
)

EDGE_TYPE_DIM = 23  # default: 5 edge types (one-hot) + 16 relative PE + 2 distance features


# ═══════════════════════════════════════════════════════════════════════════
# Base class
# ═══════════════════════════════════════════════════════════════════════════

class BaseSpreadsheetModel(nn.Module):
    """Common interface shared by every architecture variant."""

    _use_two_stage: bool = False

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor,
                edge_attr: torch.Tensor | None = None) -> torch.Tensor:
        raise NotImplementedError

    def classify_nodes(self, h: torch.Tensor) -> torch.Tensor:
        return self.node_head(h)

    def classify_nodes_coarse(self, h: torch.Tensor) -> torch.Tensor:
        """Coarse 9-class logits (value, attribute, col_header, row_header, ...)."""
        if not hasattr(self, "coarse_head"):
            raise AttributeError("Model does not have a coarse_head. "
                                 "Call enable_two_stage_head() first.")
        return self.coarse_head(h)

    def classify_header_level(self, h: torch.Tensor) -> torch.Tensor:
        """Predict header level (1/2/3) for cells already identified as headers."""
        if not hasattr(self, "level_head"):
            raise AttributeError("Model does not have a level_head. "
                                 "Call enable_two_stage_head() first.")
        return self.level_head(h)

    def enable_two_stage_head(self, hidden_dim: int) -> None:
        """Add coarse (9-class) + level (3-class) prediction heads."""
        self.coarse_head = _make_node_head(hidden_dim, NUM_COARSE_CLASSES)
        self.level_head = _make_node_head(hidden_dim, MAX_HEADER_LEVEL)
        self._use_two_stage = True

    def predict_edges(self, h: torch.Tensor, edge_pairs: torch.Tensor) -> torch.Tensor:
        if edge_pairs.size(1) == 0:
            return torch.zeros(0, device=h.device)
        src_emb = h[edge_pairs[0]]
        dst_emb = h[edge_pairs[1]]
        pair_feat = torch.cat([src_emb, dst_emb], dim=-1)
        return self.edge_head(pair_feat).squeeze(-1)

    def predict_table_edges(self, h: torch.Tensor, edge_pairs: torch.Tensor) -> torch.Tensor:
        if edge_pairs.size(1) == 0:
            return torch.zeros(0, device=h.device)
        src_emb = h[edge_pairs[0]]
        dst_emb = h[edge_pairs[1]]
        pair_feat = torch.cat([src_emb, dst_emb], dim=-1)
        return self.table_edge_head(pair_feat).squeeze(-1)

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def _make_edge_heads(hidden_dim: int) -> tuple[nn.Module, nn.Module]:
    """Create the hierarchical and table edge prediction heads."""
    edge_head = nn.Sequential(
        nn.Linear(hidden_dim * 2, hidden_dim),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(hidden_dim, 1),
    )
    table_edge_head = nn.Sequential(
        nn.Linear(hidden_dim * 2, hidden_dim),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(hidden_dim, 1),
    )
    return edge_head, table_edge_head


def _make_node_head(hidden_dim: int, num_classes: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(hidden_dim, hidden_dim // 2),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(hidden_dim // 2, num_classes),
    )


class StructureRefinementGNN(nn.Module):
    """Two-layer GATConv that refines embeddings using predicted adjacency.

    Sits between the backbone (Transformer) and classification head in
    graph-learner models. Uses only *predicted* edges -- never ground-truth --
    so it's safe at inference time.

    During early training the predicted adjacency is noisy, so the module
    should be frozen (or its output gated) until the adjacency heads stabilize.
    """

    def __init__(self, hidden_dim: int, heads: int = 4):
        super().__init__()
        self.conv1 = GATConv(hidden_dim, hidden_dim, heads=heads,
                             concat=False, dropout=0.1)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = GATConv(hidden_dim, hidden_dim, heads=heads,
                             concat=False, dropout=0.1)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, h: torch.Tensor,
                predicted_edge_index: torch.Tensor) -> torch.Tensor:
        if predicted_edge_index.size(1) == 0:
            return h
        h = h + self.norm1(F.relu(self.conv1(h, predicted_edge_index)))
        h = h + self.norm2(F.relu(self.conv2(h, predicted_edge_index)))
        return h

    @staticmethod
    def adj_logits_to_edge_index(
        adj_logits: dict[str, torch.Tensor],
        threshold: float = 0.5,
        adj_types: tuple[str, ...] = ("table", "row", "col"),
    ) -> torch.Tensor:
        """Convert adjacency logit matrices to a combined edge_index.

        Symmetrises each matrix (except hierarchy), thresholds, and merges.
        """
        all_src, all_dst = [], []
        for atype in adj_types:
            if atype not in adj_logits:
                continue
            logits = adj_logits[atype]
            probs = torch.sigmoid(logits)
            if atype != "hier":
                probs = (probs + probs.T) / 2
            mask = probs > threshold
            pairs = mask.nonzero(as_tuple=False)
            if pairs.numel() > 0:
                all_src.append(pairs[:, 0])
                all_dst.append(pairs[:, 1])
        if all_src:
            return torch.stack([torch.cat(all_src), torch.cat(all_dst)])
        return torch.zeros(2, 0, dtype=torch.long, device=logits.device)


def _make_encoder(in_dim: int, hidden_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.ReLU(),
        nn.Dropout(0.1),
    )


# ═══════════════════════════════════════════════════════════════════════════
# CNN Grid Encoder (TableSense-inspired)
# ═══════════════════════════════════════════════════════════════════════════

class CNNGridEncoder(nn.Module):
    """2D CNN that extracts per-cell features from a dense cell grid.

    Inspired by TableSense (Dong et al., AAAI 2019), which treats
    spreadsheets as 2D cell grids analogous to images. The CNN captures
    local spatial patterns (border rectangles, format consistency regions,
    empty-row separators) that a GNN needs multiple hops to see.

    Input: (1, in_channels, H, W) dense grid of cell features
    Output: (N, out_dim) features indexed at each cell's (row, col)
    """

    def __init__(self, in_channels: int = 10, out_dim: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 24, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(24)
        self.conv3 = nn.Conv2d(24, out_dim, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(out_dim)
        self.out_dim = out_dim

    def forward(self, grid: torch.Tensor, row_col: torch.Tensor,
                valid_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            grid: (1, C, H, W) dense feature grid
            row_col: (N, 2) row/col coordinates for each node
            valid_mask: (N,) bool mask — True if node is within grid bounds
        Returns:
            (N, out_dim) per-node CNN features (zeros for invalid nodes)
        """
        feat_map = F.relu(self.bn1(self.conv1(grid)))
        feat_map = F.relu(self.bn2(self.conv2(feat_map)))
        feat_map = F.relu(self.bn3(self.conv3(feat_map)))

        N = row_col.size(0)
        out = torch.zeros(N, self.out_dim, device=grid.device)
        if valid_mask.any():
            valid_rc = row_col[valid_mask]
            out[valid_mask] = feat_map[0, :, valid_rc[:, 0], valid_rc[:, 1]].T
        return out


# ═══════════════════════════════════════════════════════════════════════════
# GAT (primary — same as the original SpreadsheetGNN)
# ═══════════════════════════════════════════════════════════════════════════

class GATModel(BaseSpreadsheetModel):
    """3-layer GATConv with residuals, LayerNorm, and edge-type encoding."""

    def __init__(self, in_dim: int, hidden_dim: int = 128,
                 num_classes: int = NUM_CLASSES, heads: int = 4,
                 edge_dim: int = EDGE_TYPE_DIM,
                 use_cnn_grid: bool = False, cnn_grid_channels: int = 10,
                 cnn_grid_out_dim: int = 32):
        super().__init__()
        effective_in = in_dim + (cnn_grid_out_dim if use_cnn_grid else 0)
        self.encoder = _make_encoder(effective_in, hidden_dim)
        self.edge_encoder = nn.Linear(edge_dim, hidden_dim)

        self.use_cnn_grid = use_cnn_grid
        if use_cnn_grid:
            self.cnn_grid = CNNGridEncoder(cnn_grid_channels, cnn_grid_out_dim)

        self.conv1 = GATConv(hidden_dim, hidden_dim, heads=heads,
                             concat=False, dropout=0.1, edge_dim=hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = GATConv(hidden_dim, hidden_dim, heads=heads,
                             concat=False, dropout=0.1, edge_dim=hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.conv3 = GATConv(hidden_dim, hidden_dim, heads=heads,
                             concat=False, dropout=0.1, edge_dim=hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)

        self.node_head = _make_node_head(hidden_dim, num_classes)
        self.edge_head, self.table_edge_head = _make_edge_heads(hidden_dim)

    def forward(self, x, edge_index, edge_attr=None,
                grid_features=None, grid_row_col=None, grid_valid=None):
        if self.use_cnn_grid and grid_features is not None:
            cnn_feats = self.cnn_grid(grid_features, grid_row_col, grid_valid)
            x = torch.cat([x, cnn_feats], dim=-1)
        h = self.encoder(x)
        edge_feat = self.edge_encoder(edge_attr) if edge_attr is not None else None
        h = h + self.norm1(F.relu(self.conv1(h, edge_index, edge_attr=edge_feat)))
        h = h + self.norm2(F.relu(self.conv2(h, edge_index, edge_attr=edge_feat)))
        h = h + self.norm3(F.relu(self.conv3(h, edge_index, edge_attr=edge_feat)))
        return h


# ═══════════════════════════════════════════════════════════════════════════
# GCN — same depth/width, no attention
# ═══════════════════════════════════════════════════════════════════════════

class GCNModel(BaseSpreadsheetModel):
    """3-layer GCNConv with residuals and LayerNorm — no attention."""

    def __init__(self, in_dim: int, hidden_dim: int = 128,
                 num_classes: int = NUM_CLASSES):
        super().__init__()
        self.encoder = _make_encoder(in_dim, hidden_dim)

        self.conv1 = GCNConv(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.conv3 = GCNConv(hidden_dim, hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)

        self.node_head = _make_node_head(hidden_dim, num_classes)
        self.edge_head, self.table_edge_head = _make_edge_heads(hidden_dim)

    def forward(self, x, edge_index, edge_attr=None):
        h = self.encoder(x)
        h = h + self.norm1(F.relu(self.conv1(h, edge_index)))
        h = h + self.norm2(F.relu(self.conv2(h, edge_index)))
        h = h + self.norm3(F.relu(self.conv3(h, edge_index)))
        return h


# ═══════════════════════════════════════════════════════════════════════════
# Graph Transformer (GPS-style)
# ═══════════════════════════════════════════════════════════════════════════

class _GPSLayer(nn.Module):
    """One GPS layer: local GAT + global self-attention + FFN, with gating."""

    def __init__(self, hidden_dim: int, heads: int = 4):
        super().__init__()
        self.local_conv = GATConv(hidden_dim, hidden_dim, heads=heads,
                                  concat=False, dropout=0.1,
                                  edge_dim=hidden_dim)
        self.global_attn = nn.MultiheadAttention(
            hidden_dim, num_heads=heads, dropout=0.1, batch_first=True,
        )
        self.gate = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.Sigmoid())
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, h, edge_index, edge_feat=None):
        h_local = self.local_conv(h, edge_index, edge_attr=edge_feat)
        h_global, _ = self.global_attn(
            h.unsqueeze(0), h.unsqueeze(0), h.unsqueeze(0),
        )
        h_global = h_global.squeeze(0)
        g = self.gate(torch.cat([h_local, h_global], dim=-1))
        h_combined = g * h_local + (1 - g) * h_global
        h = h + self.norm1(h_combined)
        h = h + self.norm2(self.ffn(h))
        return h


class GraphTransformerModel(BaseSpreadsheetModel):
    """GPS-style: local GATConv + global self-attention per layer."""

    def __init__(self, in_dim: int, hidden_dim: int = 128,
                 num_classes: int = NUM_CLASSES, heads: int = 4,
                 num_layers: int = 3, edge_dim: int = EDGE_TYPE_DIM,
                 use_cnn_grid: bool = False, cnn_grid_channels: int = 10,
                 cnn_grid_out_dim: int = 32):
        super().__init__()
        effective_in = in_dim + (cnn_grid_out_dim if use_cnn_grid else 0)
        self.encoder = _make_encoder(effective_in, hidden_dim)
        self.edge_encoder = nn.Linear(edge_dim, hidden_dim)

        self.use_cnn_grid = use_cnn_grid
        if use_cnn_grid:
            self.cnn_grid = CNNGridEncoder(cnn_grid_channels, cnn_grid_out_dim)

        self.layers = nn.ModuleList(
            [_GPSLayer(hidden_dim, heads) for _ in range(num_layers)]
        )

        self.node_head = _make_node_head(hidden_dim, num_classes)
        self.edge_head, self.table_edge_head = _make_edge_heads(hidden_dim)

    def forward(self, x, edge_index, edge_attr=None,
                grid_features=None, grid_row_col=None, grid_valid=None):
        if self.use_cnn_grid and grid_features is not None:
            cnn_feats = self.cnn_grid(grid_features, grid_row_col, grid_valid)
            x = torch.cat([x, cnn_feats], dim=-1)
        h = self.encoder(x)
        edge_feat = self.edge_encoder(edge_attr) if edge_attr is not None else None
        for layer in self.layers:
            h = layer(h, edge_index, edge_feat)
        return h


# ═══════════════════════════════════════════════════════════════════════════
# MLP — no message passing
# ═══════════════════════════════════════════════════════════════════════════

class MLPModel(BaseSpreadsheetModel):
    """Per-node MLP with no graph message passing.

    Accepts (and ignores) *edge_index* / *edge_attr* so the training
    harness can use the same calling convention for all models.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 128,
                 num_classes: int = NUM_CLASSES):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
        )

        self.node_head = _make_node_head(hidden_dim, num_classes)
        self.edge_head, self.table_edge_head = _make_edge_heads(hidden_dim)

    def forward(self, x, edge_index=None, edge_attr=None):
        return self.mlp(x)


# ═══════════════════════════════════════════════════════════════════════════
# Sequence Transformer — row-major order + 2-D positional encoding
# ═══════════════════════════════════════════════════════════════════════════

class _PositionalEncoding2D(nn.Module):
    """Sinusoidal 2-D positional encoding appended to features."""

    def __init__(self, d_model: int, max_len: int = 512):
        super().__init__()
        self.d_model = d_model

    def forward(self, x: torch.Tensor,
                rows: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
        half = self.d_model // 4
        if half == 0:
            return x
        device = x.device
        div_term = torch.exp(
            torch.arange(0, half, device=device).float()
            * -(math.log(10000.0) / half)
        )
        pe_r_sin = torch.sin(rows.unsqueeze(-1).float() * div_term)
        pe_r_cos = torch.cos(rows.unsqueeze(-1).float() * div_term)
        pe_c_sin = torch.sin(cols.unsqueeze(-1).float() * div_term)
        pe_c_cos = torch.cos(cols.unsqueeze(-1).float() * div_term)
        pe = torch.cat([pe_r_sin, pe_r_cos, pe_c_sin, pe_c_cos], dim=-1)
        return torch.cat([x, pe], dim=-1)


class SequenceTransformerModel(BaseSpreadsheetModel):
    """Transformer encoder on row-major-ordered cells with 2-D pos encoding.

    Accepts (and ignores) *edge_index* / *edge_attr*.  The ``row``/``col``
    coordinates are extracted from the first two raw features (normalised
    row/col, stored at feature dims 0-1 by ``_cell_features``).
    """

    def __init__(self, in_dim: int, hidden_dim: int = 128,
                 num_classes: int = NUM_CLASSES,
                 num_heads: int = 4, num_layers: int = 4,
                 pe_dim: int = 64):
        super().__init__()
        self.pe = _PositionalEncoding2D(pe_dim)
        self.proj = nn.Linear(in_dim + pe_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads,
            dim_feedforward=hidden_dim * 2, dropout=0.1,
            activation="gelu", batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers,
        )
        self.norm = nn.LayerNorm(hidden_dim)

        self.node_head = _make_node_head(hidden_dim, num_classes)
        self.edge_head, self.table_edge_head = _make_edge_heads(hidden_dim)

    def forward(self, x, edge_index=None, edge_attr=None):
        rows = x[:, 0]
        cols = x[:, 1]
        x_pe = self.pe(x, rows, cols)
        h = self.proj(x_pe)
        h = self.transformer(h.unsqueeze(0)).squeeze(0)
        return self.norm(h)


# ═══════════════════════════════════════════════════════════════════════════
# Adjacency Head (shared by graph-structure-learning models)
# ═══════════════════════════════════════════════════════════════════════════

class _AdjacencyHead(nn.Module):
    """σ(Q @ K^T) head that predicts an N×N adjacency logit matrix.

    Following ClusterTabNet: the hidden states are projected into Q and K,
    and the outer product gives pairwise logits.
    """

    def __init__(self, hidden_dim: int, proj_dim: int = 64):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, proj_dim),
            nn.GELU(),
            nn.LayerNorm(proj_dim),
            nn.Dropout(0.1),
            nn.Linear(proj_dim, proj_dim),
        )
        self.half_dim = proj_dim // 2
        self.scale = (proj_dim // 2) ** -0.5

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Return (N, N) logits (pre-sigmoid), scaled by 1/sqrt(d)."""
        out = self.proj(h)
        q, k = out[:, :self.half_dim], out[:, self.half_dim:]
        return (q @ k.T) * self.scale


# ═══════════════════════════════════════════════════════════════════════════
# AdjTransformer — ClusterTabNet-style (Architecture 1)
# ═══════════════════════════════════════════════════════════════════════════

class AdjTransformerModel(BaseSpreadsheetModel):
    """Transformer encoder + multi-head σ(QK^T) adjacency prediction.

    Genuinely learns graph structure: the model outputs adjacency matrices
    for table membership, hierarchy, same-row, and same-column relations.
    Inspired by ClusterTabNet (Polewczyk & Spinaci, DAS 2024).
    """

    def __init__(self, in_dim: int, hidden_dim: int = 256,
                 num_classes: int = NUM_CLASSES,
                 num_heads: int = 4, num_layers: int = 4,
                 adj_proj_dim: int = 64,
                 max_pos: int = 1024,
                 use_structure_refinement: bool = True, **kwargs):
        super().__init__()
        self.row_embed = nn.Embedding(max_pos, hidden_dim // 2)
        self.col_embed = nn.Embedding(max_pos, hidden_dim // 2)
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads,
            dim_feedforward=hidden_dim * 2, dropout=0.1,
            activation="gelu", batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers,
        )
        self.norm = nn.LayerNorm(hidden_dim)

        self.node_head = _make_node_head(hidden_dim, num_classes)
        self.edge_head, self.table_edge_head = _make_edge_heads(hidden_dim)

        self.adj_table_head = _AdjacencyHead(hidden_dim, adj_proj_dim)
        self.adj_hier_head = _AdjacencyHead(hidden_dim, adj_proj_dim)
        self.adj_row_head = _AdjacencyHead(hidden_dim, adj_proj_dim)
        self.adj_col_head = _AdjacencyHead(hidden_dim, adj_proj_dim)

        self.struct_refine = (StructureRefinementGNN(hidden_dim, heads=num_heads)
                              if use_structure_refinement else None)
        self._struct_refine_active = False

        self._is_graph_learner = True

    def forward(self, x: torch.Tensor, edge_index=None, edge_attr=None,
                node_rows: torch.Tensor | None = None,
                node_cols: torch.Tensor | None = None) -> torch.Tensor:
        h = self.input_proj(x)
        if node_rows is not None and node_cols is not None:
            rows_clamped = node_rows.clamp(0, self.row_embed.num_embeddings - 1)
            cols_clamped = node_cols.clamp(0, self.col_embed.num_embeddings - 1)
            pos = torch.cat([self.row_embed(rows_clamped),
                             self.col_embed(cols_clamped)], dim=-1)
            h = h + pos
        h = self.transformer(h.unsqueeze(0)).squeeze(0)
        h = self.norm(h)

        if self.struct_refine is not None and self._struct_refine_active:
            adj_logits = self.predict_adjacency(h)
            pred_ei = StructureRefinementGNN.adj_logits_to_edge_index(adj_logits)
            h = self.struct_refine(h, pred_ei)

        return h

    def predict_adjacency(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return dict of (N, N) logit matrices for each adjacency type."""
        return {
            "table": self.adj_table_head(h),
            "hier": self.adj_hier_head(h),
            "row": self.adj_row_head(h),
            "col": self.adj_col_head(h),
        }


# ═══════════════════════════════════════════════════════════════════════════
# SpatialEdgeTransformer — Expert-recommended (Architecture 2)
# ═══════════════════════════════════════════════════════════════════════════

class _SpatialBiasedAttention(nn.Module):
    """Multi-head self-attention with additive spatial bias.

    A_ij = softmax( (Q_i K_j^T)/sqrt(d_k) + W_space @ S_ij )
    """
    SPATIAL_DIM = 7  # [Δrow, Δcol, |Δrow|, |Δcol|, euclid, same_row, same_col]

    def __init__(self, hidden_dim: int, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.spatial_proj = nn.Linear(self.SPATIAL_DIM, num_heads)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(0.1)

    MAX_SPATIAL_NODES = 512

    @staticmethod
    def compute_spatial_features(rows: torch.Tensor, cols: torch.Tensor) -> torch.Tensor:
        """Compute (N, N, 7) pairwise spatial feature tensor.

        For graphs larger than MAX_SPATIAL_NODES, returns a zero tensor to
        avoid O(N²) memory/compute blowup on CPU.
        """
        n = rows.size(0)
        if n > _SpatialBiasedAttention.MAX_SPATIAL_NODES:
            return torch.zeros(n, n, _SpatialBiasedAttention.SPATIAL_DIM,
                               device=rows.device)
        dr = rows.unsqueeze(1).float() - rows.unsqueeze(0).float()
        dc = cols.unsqueeze(1).float() - cols.unsqueeze(0).float()
        abs_dr = dr.abs()
        abs_dc = dc.abs()
        euclid = (dr ** 2 + dc ** 2).sqrt()
        same_row = (abs_dr < 0.5).float()
        same_col = (abs_dc < 0.5).float()
        return torch.stack([dr, dc, abs_dr, abs_dc, euclid, same_row, same_col], dim=-1)

    def forward(self, h: torch.Tensor,
                spatial_feats: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: (N, D) node embeddings
            spatial_feats: (N, N, 7) pairwise spatial features
        """
        n, d = h.shape
        qkv = self.qkv(h).reshape(n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]

        attn = torch.einsum("nhd,mhd->nmh", q, k) * self.scale

        if n <= self.MAX_SPATIAL_NODES:
            spatial_bias = self.spatial_proj(spatial_feats)
            attn = attn + spatial_bias

        attn = attn.softmax(dim=1)
        attn = self.dropout(attn)

        out = torch.einsum("nmh,mhd->nhd", attn, v)
        out = out.reshape(n, d)
        return self.out_proj(out)


class _SpatialTransformerLayer(nn.Module):
    """One layer: spatial-biased attention + FFN with pre-norm."""

    def __init__(self, hidden_dim: int, num_heads: int = 4):
        super().__init__()
        self.attn = _SpatialBiasedAttention(hidden_dim, num_heads)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, h: torch.Tensor,
                spatial_feats: torch.Tensor) -> torch.Tensor:
        h = h + self.attn(self.norm1(h), spatial_feats)
        h = h + self.ffn(self.norm2(h))
        return h


class SpatialEdgeTransformerModel(BaseSpreadsheetModel):
    """Coordinate-aware Transformer + pairwise typed edge scorer.

    Uses PyTorch's optimized TransformerEncoder for the backbone (fast on
    CPU), then predicts typed edges over candidate cell pairs using an MLP
    that sees contextualised embeddings + spatial relationship vectors.
    """

    NUM_EDGE_TYPES = 5  # no_edge, same_table, hier, same_row, same_col

    def __init__(self, in_dim: int, hidden_dim: int = 256,
                 num_classes: int = NUM_CLASSES,
                 num_heads: int = 4, num_layers: int = 4,
                 spatial_radius: int = 50,
                 max_pos: int = 1024,
                 use_structure_refinement: bool = True, **kwargs):
        super().__init__()
        self.spatial_radius = spatial_radius
        self.input_proj = _make_encoder(in_dim, hidden_dim)

        self.row_embed = nn.Embedding(max_pos, hidden_dim // 2)
        self.col_embed = nn.Embedding(max_pos, hidden_dim // 2)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads,
            dim_feedforward=hidden_dim * 2, dropout=0.1,
            activation="gelu", batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers,
        )
        self.norm = nn.LayerNorm(hidden_dim)

        self.node_head = _make_node_head(hidden_dim, num_classes)
        self.edge_head, self.table_edge_head = _make_edge_heads(hidden_dim)

        spatial_vec_dim = _SpatialBiasedAttention.SPATIAL_DIM
        self.typed_edge_scorer = nn.Sequential(
            nn.Linear(hidden_dim * 2 + spatial_vec_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, self.NUM_EDGE_TYPES),
        )

        self.struct_refine = (StructureRefinementGNN(hidden_dim, heads=num_heads)
                              if use_structure_refinement else None)
        self._struct_refine_active = False
        self._fwd_node_rows = None
        self._fwd_node_cols = None

        self._is_graph_learner = True

    def forward(self, x: torch.Tensor, edge_index=None, edge_attr=None,
                node_rows: torch.Tensor | None = None,
                node_cols: torch.Tensor | None = None) -> torch.Tensor:
        self._fwd_node_rows = node_rows
        self._fwd_node_cols = node_cols

        h = self.input_proj(x)
        if node_rows is not None and node_cols is not None:
            rows_c = node_rows.clamp(0, self.row_embed.num_embeddings - 1)
            cols_c = node_cols.clamp(0, self.col_embed.num_embeddings - 1)
            pos = torch.cat([self.row_embed(rows_c),
                             self.col_embed(cols_c)], dim=-1)
            h = h + pos
        h = self.transformer(h.unsqueeze(0)).squeeze(0)
        h = self.norm(h)

        if (self.struct_refine is not None and self._struct_refine_active
                and node_rows is not None):
            adj_logits = self.predict_adjacency(h, node_rows, node_cols)
            pred_ei = StructureRefinementGNN.adj_logits_to_edge_index(adj_logits)
            h = self.struct_refine(h, pred_ei)

        return h

    @staticmethod
    @torch.no_grad()
    def precompute_spatial(g, spatial_radius: int = 50) -> None:
        """Cache spatial features and candidate pairs on a PyG Data object.

        Call once per graph before training to avoid recomputing every epoch.
        *spatial_radius* must match the model's ``spatial_radius`` (default 50).
        """
        nr = getattr(g, "node_rows", None)
        nc = getattr(g, "node_cols", None)
        if nr is None or hasattr(g, "_spatial_feats"):
            return
        g._spatial_feats = _SpatialBiasedAttention.compute_spatial_features(nr, nc)
        n = nr.size(0)
        rows_f = nr.float()
        cols_f = nc.float()
        dr = (rows_f.unsqueeze(1) - rows_f.unsqueeze(0)).abs()
        dc = (cols_f.unsqueeze(1) - cols_f.unsqueeze(0)).abs()
        mask = ((dr ** 2 + dc ** 2).sqrt() <= spatial_radius)
        mask.fill_diagonal_(False)
        g._candidate_pairs = mask.nonzero(as_tuple=False).T

    def get_candidate_pairs(self, node_rows: torch.Tensor,
                            node_cols: torch.Tensor,
                            g=None) -> torch.Tensor:
        """Return candidate pairs — from cache if available."""
        if g is not None and hasattr(g, "_candidate_pairs"):
            return g._candidate_pairs.to(node_rows.device)
        n = node_rows.size(0)
        rows_f = node_rows.float()
        cols_f = node_cols.float()
        dr = (rows_f.unsqueeze(1) - rows_f.unsqueeze(0)).abs()
        dc = (cols_f.unsqueeze(1) - cols_f.unsqueeze(0)).abs()
        mask = ((dr ** 2 + dc ** 2).sqrt() <= self.spatial_radius)
        mask.fill_diagonal_(False)
        return mask.nonzero(as_tuple=False).T

    def get_spatial_feats(self, node_rows, node_cols, g=None):
        """Return spatial features — from cache if available."""
        if g is not None and hasattr(g, "_spatial_feats"):
            return g._spatial_feats.to(node_rows.device)
        return _SpatialBiasedAttention.compute_spatial_features(node_rows, node_cols)

    def predict_typed_edges(self, h: torch.Tensor,
                            pairs: torch.Tensor,
                            spatial_feats: torch.Tensor) -> torch.Tensor:
        """Predict edge type distribution for candidate pairs.

        Returns (E, NUM_EDGE_TYPES) logits.
        """
        if pairs.size(1) == 0:
            return torch.zeros(0, self.NUM_EDGE_TYPES, device=h.device)
        src_emb = h[pairs[0]]
        dst_emb = h[pairs[1]]
        s_ij = spatial_feats[pairs[0], pairs[1]]
        feat = torch.cat([src_emb, s_ij, dst_emb], dim=-1)
        return self.typed_edge_scorer(feat)

    def predict_adjacency(self, h: torch.Tensor,
                          node_rows: torch.Tensor,
                          node_cols: torch.Tensor) -> dict[str, torch.Tensor]:
        """Predict typed adjacency from pairwise edge scoring.

        Returns dict of (N, N) logit matrices.
        """
        n = h.size(0)
        device = h.device
        pairs = self.get_candidate_pairs(node_rows, node_cols)
        sf = _SpatialBiasedAttention.compute_spatial_features(node_rows, node_cols)
        logits = self.predict_typed_edges(h, pairs, sf)

        result = {}
        type_names = ["no_edge", "table", "hier", "row", "col"]
        for idx, name in enumerate(type_names):
            if name == "no_edge":
                continue
            mat = torch.full((n, n), float("-inf"), device=device)
            if pairs.size(1) > 0:
                mat[pairs[0], pairs[1]] = logits[:, idx]
            result[name] = mat
        return result


# ═══════════════════════════════════════════════════════════════════════════
# SpatialBilinearTransformer — fast hybrid (Architecture 2b)
# ═══════════════════════════════════════════════════════════════════════════

class _SpatialAdjHead(nn.Module):
    """σ(Q @ K^T / √d + W_spatial @ S_ij) — bilinear scorer with spatial bias.

    Combines AdjTransformer's fast matrix-multiply edge scoring with
    SpatialEdgeTransformer's spatial relationship awareness.
    """
    SPATIAL_DIM = 7

    def __init__(self, hidden_dim: int, proj_dim: int = 64):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, proj_dim),
            nn.GELU(),
            nn.LayerNorm(proj_dim),
            nn.Dropout(0.1),
            nn.Linear(proj_dim, proj_dim),
        )
        self.half_dim = proj_dim // 2
        self.scale = (proj_dim // 2) ** -0.5
        self.spatial_bias = nn.Linear(self.SPATIAL_DIM, 1, bias=True)

    def forward(self, h: torch.Tensor,
                spatial_feats: torch.Tensor | None = None) -> torch.Tensor:
        """Return (N, N) logits with optional spatial bias."""
        out = self.proj(h)
        q, k = out[:, :self.half_dim], out[:, self.half_dim:]
        logits = (q @ k.T) * self.scale
        if spatial_feats is not None and spatial_feats.numel() > 0:
            bias = self.spatial_bias(spatial_feats).squeeze(-1)
            logits = logits + bias
        return logits


class SpatialBilinearTransformerModel(BaseSpreadsheetModel):
    """Fast hybrid: Transformer + σ(QK^T + spatial_bias) adjacency heads.

    Combines the speed of AdjTransformer (~11 min/fold) with the spatial
    awareness of SpatialEdgeTransformer (edge F1 ~0.65). The key insight:
    replace the slow per-pair MLP with a matrix-multiply outer product plus
    an additive spatial bias computed from pairwise geometric features.

    Also predicts joint 5-way edge types for evaluation compatibility.
    """

    NUM_EDGE_TYPES = 5

    def __init__(self, in_dim: int, hidden_dim: int = 256,
                 num_classes: int = NUM_CLASSES,
                 num_heads: int = 4, num_layers: int = 4,
                 adj_proj_dim: int = 64,
                 max_pos: int = 1024,
                 use_structure_refinement: bool = True, **kwargs):
        super().__init__()
        self.row_embed = nn.Embedding(max_pos, hidden_dim // 2)
        self.col_embed = nn.Embedding(max_pos, hidden_dim // 2)
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads,
            dim_feedforward=hidden_dim * 2, dropout=0.1,
            activation="gelu", batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers,
        )
        self.norm = nn.LayerNorm(hidden_dim)

        self.node_head = _make_node_head(hidden_dim, num_classes)
        self.edge_head, self.table_edge_head = _make_edge_heads(hidden_dim)

        self.adj_table_head = _SpatialAdjHead(hidden_dim, adj_proj_dim)
        self.adj_hier_head = _SpatialAdjHead(hidden_dim, adj_proj_dim)
        self.adj_row_head = _SpatialAdjHead(hidden_dim, adj_proj_dim)
        self.adj_col_head = _SpatialAdjHead(hidden_dim, adj_proj_dim)

        self.struct_refine = (StructureRefinementGNN(hidden_dim, heads=num_heads)
                              if use_structure_refinement else None)
        self._struct_refine_active = False

        self._is_graph_learner = True

    MAX_SPATIAL_NODES = 1500

    @staticmethod
    @torch.no_grad()
    def compute_spatial_features(rows: torch.Tensor,
                                 cols: torch.Tensor) -> torch.Tensor:
        """Compute (N, N, 7) pairwise spatial features. Zero-fills if too large."""
        n = rows.size(0)
        if n > SpatialBilinearTransformerModel.MAX_SPATIAL_NODES:
            return torch.zeros(n, n, 7, device=rows.device)
        dr = rows.unsqueeze(1).float() - rows.unsqueeze(0).float()
        dc = cols.unsqueeze(1).float() - cols.unsqueeze(0).float()
        return torch.stack([
            dr, dc, dr.abs(), dc.abs(),
            (dr ** 2 + dc ** 2).sqrt(),
            (dr.abs() < 0.5).float(),
            (dc.abs() < 0.5).float(),
        ], dim=-1)

    def forward(self, x: torch.Tensor, edge_index=None, edge_attr=None,
                node_rows: torch.Tensor | None = None,
                node_cols: torch.Tensor | None = None) -> torch.Tensor:
        h = self.input_proj(x)
        if node_rows is not None and node_cols is not None:
            rows_c = node_rows.clamp(0, self.row_embed.num_embeddings - 1)
            cols_c = node_cols.clamp(0, self.col_embed.num_embeddings - 1)
            pos = torch.cat([self.row_embed(rows_c),
                             self.col_embed(cols_c)], dim=-1)
            h = h + pos
        h = self.transformer(h.unsqueeze(0)).squeeze(0)
        h = self.norm(h)

        if self.struct_refine is not None and self._struct_refine_active:
            adj_logits = self.predict_adjacency(h, node_rows, node_cols)
            pred_ei = StructureRefinementGNN.adj_logits_to_edge_index(adj_logits)
            h = self.struct_refine(h, pred_ei)

        return h

    def predict_adjacency(self, h: torch.Tensor,
                          node_rows: torch.Tensor | None = None,
                          node_cols: torch.Tensor | None = None,
                          ) -> dict[str, torch.Tensor]:
        """Predict adjacency with spatial bias when coordinates are available."""
        sf = None
        if node_rows is not None and node_cols is not None:
            sf = self.compute_spatial_features(node_rows, node_cols)
        return {
            "table": self.adj_table_head(h, sf),
            "hier": self.adj_hier_head(h, sf),
            "row": self.adj_row_head(h, sf),
            "col": self.adj_col_head(h, sf),
        }


# ═══════════════════════════════════════════════════════════════════════════
# DualModalityGNN — SDMG-R-inspired (Architecture 3)
# ═══════════════════════════════════════════════════════════════════════════

class _BilinearFusion(nn.Module):
    """Block-diagonal bilinear fusion of two modality embeddings.

    Efficient approximation of the Kronecker product via block-diagonal
    core tensor (SDMG-R, Hong et al. 2021).
    """

    def __init__(self, dim_a: int, dim_b: int, out_dim: int, n_blocks: int = 8):
        super().__init__()
        self.n_blocks = n_blocks
        block_size = out_dim // n_blocks
        self.proj_a = nn.Linear(dim_a, n_blocks * block_size)
        self.proj_b = nn.Linear(dim_b, n_blocks * block_size)
        self.out_proj = nn.Linear(n_blocks * block_size, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.block_size = block_size

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        pa = self.proj_a(a).view(-1, self.n_blocks, self.block_size)
        pb = self.proj_b(b).view(-1, self.n_blocks, self.block_size)
        fused = (pa * pb).view(-1, self.n_blocks * self.block_size)
        return self.norm(self.out_proj(fused))


class _GraphReasoningLayer(nn.Module):
    """One iteration of graph reasoning with dynamic attention (SDMG-R-style).

    Edge weights are recomputed at each iteration based on current node
    embeddings and spatial edge features.
    """
    SPATIAL_DIM = 7

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + self.SPATIAL_DIM, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.attn_score = nn.Linear(hidden_dim, 1)
        self.update = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h: torch.Tensor,
                edge_index: torch.Tensor,
                spatial_edge_feats: torch.Tensor) -> torch.Tensor:
        """
        Args:
            h: (N, D) node embeddings
            edge_index: (2, E) edge list
            spatial_edge_feats: (E, 7) spatial features per edge
        """
        if edge_index.size(1) == 0:
            return h
        src_emb = h[edge_index[0]]
        dst_emb = h[edge_index[1]]
        e_feat = torch.cat([src_emb, dst_emb, spatial_edge_feats], dim=-1)
        e_hidden = self.edge_mlp(e_feat)

        alpha = self.attn_score(e_hidden).squeeze(-1)
        # Sparse softmax per destination node
        from torch_geometric.utils import softmax as pyg_softmax
        alpha = pyg_softmax(alpha, edge_index[0], num_nodes=h.size(0))

        weighted = alpha.unsqueeze(-1) * e_hidden
        agg = torch.zeros_like(h)
        agg.scatter_add_(0, edge_index[0].unsqueeze(-1).expand_as(weighted), weighted)

        return h + self.norm(F.relu(self.update(agg)))


class DualModalityGNNModel(BaseSpreadsheetModel):
    """Dual content/format encoders + learned k-NN graph + graph reasoning.

    Genuinely learns graph structure via differentiable k-NN in the fused
    embedding space, then refines through iterative message passing.
    Inspired by SDMG-R (Hong et al., 2021).
    """

    CONTENT_INDICES = list(range(3, 12)) + list(range(32, 56)) + list(range(56, 71))
    FORMAT_INDICES = list(range(0, 3)) + list(range(12, 32))

    def __init__(self, in_dim: int, hidden_dim: int = 256,
                 num_classes: int = NUM_CLASSES,
                 k_neighbors: int = 16,
                 num_reasoning_layers: int = 2,
                 adj_proj_dim: int = 64,
                 use_structure_refinement: bool = True, **kwargs):
        super().__init__()
        self.k_neighbors = k_neighbors
        structural_dim = 71  # known from feature engineering

        content_dim = len(self.CONTENT_INDICES)
        format_dim = len(self.FORMAT_INDICES)
        embed_dim = in_dim - structural_dim

        self.content_encoder = nn.Sequential(
            nn.Linear(content_dim + embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.format_encoder = nn.Sequential(
            nn.Linear(format_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.fusion = _BilinearFusion(hidden_dim, hidden_dim, hidden_dim)

        self.reasoning_layers = nn.ModuleList([
            _GraphReasoningLayer(hidden_dim)
            for _ in range(num_reasoning_layers)
        ])

        self.node_head = _make_node_head(hidden_dim, num_classes)
        self.edge_head, self.table_edge_head = _make_edge_heads(hidden_dim)

        self.adj_table_head = _AdjacencyHead(hidden_dim, adj_proj_dim)
        self.adj_hier_head = _AdjacencyHead(hidden_dim, adj_proj_dim)
        self.adj_row_head = _AdjacencyHead(hidden_dim, adj_proj_dim)
        self.adj_col_head = _AdjacencyHead(hidden_dim, adj_proj_dim)

        self.struct_refine = (StructureRefinementGNN(hidden_dim, heads=4)
                              if use_structure_refinement else None)
        self._struct_refine_active = False

        self._is_graph_learner = True
        self._structural_dim = structural_dim

    def _split_features(self, x: torch.Tensor):
        struct = x[:, :self._structural_dim]
        embed = x[:, self._structural_dim:]
        content_feats = struct[:, self.CONTENT_INDICES]
        format_feats = struct[:, self.FORMAT_INDICES]
        content_input = torch.cat([content_feats, embed], dim=-1)
        return content_input, format_feats

    MAX_KNN_NODES = 2000

    def _build_knn_graph(self, h: torch.Tensor,
                         node_rows: torch.Tensor | None,
                         node_cols: torch.Tensor | None,
                         spatial_weight: float = 0.3) -> torch.Tensor:
        """Build k-NN graph in fused embedding space with spatial penalty.

        For large graphs (>MAX_KNN_NODES), falls back to using the
        pre-existing edge_index to avoid O(N²) distance computation.
        """
        n = h.size(0)
        k = min(self.k_neighbors, n - 1)
        if k <= 0:
            return torch.zeros((2, 0), dtype=torch.long, device=h.device)

        if n > self.MAX_KNN_NODES:
            self._knn_fallback = True
            return torch.zeros((2, 0), dtype=torch.long, device=h.device)

        self._knn_fallback = False
        dist = torch.cdist(h, h, p=2)

        if node_rows is not None and node_cols is not None:
            dr = (node_rows.float().unsqueeze(1) - node_rows.float().unsqueeze(0))
            dc = (node_cols.float().unsqueeze(1) - node_cols.float().unsqueeze(0))
            spatial_dist = (dr ** 2 + dc ** 2).sqrt()
            spatial_dist = spatial_dist / (spatial_dist.max() + 1e-8)
            dist = dist + spatial_weight * spatial_dist

        dist.fill_diagonal_(float("inf"))
        _, topk_idx = dist.topk(k, dim=1, largest=False)
        src = torch.arange(n, device=h.device).unsqueeze(1).expand_as(topk_idx).reshape(-1)
        dst = topk_idx.reshape(-1)
        return torch.stack([src, dst], dim=0)

    def forward(self, x: torch.Tensor, edge_index=None, edge_attr=None,
                node_rows: torch.Tensor | None = None,
                node_cols: torch.Tensor | None = None) -> torch.Tensor:
        content_input, format_feats = self._split_features(x)
        h_content = self.content_encoder(content_input)
        h_format = self.format_encoder(format_feats)
        h = self.fusion(h_content, h_format)

        knn_edges = self._build_knn_graph(h, node_rows, node_cols)
        if knn_edges.size(1) == 0 and edge_index is not None:
            knn_edges = edge_index

        if knn_edges.size(1) > 0 and node_rows is not None:
            rows_f = node_rows.float()
            cols_f = node_cols.float()
            s, d = knn_edges[0], knn_edges[1]
            dr = rows_f[d] - rows_f[s]
            dc = cols_f[d] - cols_f[s]
            spatial_e = torch.stack([
                dr, dc, dr.abs(), dc.abs(),
                (dr ** 2 + dc ** 2).sqrt(),
                (dr.abs() < 0.5).float(),
                (dc.abs() < 0.5).float(),
            ], dim=-1)
        else:
            spatial_e = torch.zeros(knn_edges.size(1),
                                    _GraphReasoningLayer.SPATIAL_DIM,
                                    device=h.device)

        for layer in self.reasoning_layers:
            h = layer(h, knn_edges, spatial_e)

        if self.struct_refine is not None and self._struct_refine_active:
            adj_logits = self.predict_adjacency(h)
            pred_ei = StructureRefinementGNN.adj_logits_to_edge_index(adj_logits)
            h = self.struct_refine(h, pred_ei)

        return h

    def predict_adjacency(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "table": self.adj_table_head(h),
            "hier": self.adj_hier_head(h),
            "row": self.adj_row_head(h),
            "col": self.adj_col_head(h),
        }


# ═══════════════════════════════════════════════════════════════════════════
# Registry
# ═══════════════════════════════════════════════════════════════════════════

GRAPH_LEARNER_ARCHS = {"adj_transformer", "spatial_edge_transformer",
                       "spatial_bilinear_transformer", "dual_modality_gnn"}

LAYOUTLM_ARCHS = {"layoutlm_frozen", "layoutlm_finetune"}

# Cell-role heads on a **fixed** PyG graph (engineered edges); see ``architectures.md``.
NODE_CLASSIFICATION_ARCHS = {"mlp", "gcn", "gat", "graph_transformer"}


# ═══════════════════════════════════════════════════════════════════════════
# LayoutLM — published baseline comparison
# ═══════════════════════════════════════════════════════════════════════════

class LayoutLMClassifier(BaseSpreadsheetModel):
    """LayoutLMv3 with a classification head for cell role prediction.

    Operates on raw cell text + 2-D bounding boxes (no graph edges).
    Two modes controlled by *frozen*:
      - frozen=True:  feature extraction — backbone weights fixed, only head trains
      - frozen=False: end-to-end fine-tuning with lower backbone LR

    The standard ``forward(x, edge_index, edge_attr)`` signature is accepted
    for compatibility but ignored; the model reads from ``cells`` kwarg or
    from the raw cell data stored on the PyG Data object.
    """

    _is_layoutlm = True
    MODEL_DIM = 768

    def __init__(self, in_dim: int, hidden_dim: int = 256,
                 num_classes: int = NUM_CLASSES, frozen: bool = True,
                 max_cells: int = 512, model_name: str = "microsoft/layoutlmv3-base",
                 **kwargs):
        super().__init__()
        self._frozen = frozen
        self.max_cells = max_cells
        self._num_classes = num_classes

        try:
            from transformers import LayoutLMv3Model, LayoutLMv3Tokenizer
        except ImportError:
            raise ImportError(
                "LayoutLMv3 requires `pip install transformers`. "
                "Install it to use the LayoutLM classifier."
            )

        self.tokenizer = LayoutLMv3Tokenizer.from_pretrained(model_name)
        self.backbone = LayoutLMv3Model.from_pretrained(model_name)

        if frozen:
            for param in self.backbone.parameters():
                param.requires_grad = False

        self.node_head = nn.Sequential(
            nn.Linear(self.MODEL_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_classes),
        )
        edge_head, table_edge_head = _make_edge_heads(hidden_dim)
        self.edge_head = edge_head
        self.table_edge_head = table_edge_head
        self._hidden_dim = hidden_dim

    def _cells_to_inputs(self, cells: list[dict], device: torch.device
                         ) -> tuple[dict[str, torch.Tensor], int]:
        """Convert cell dicts to LayoutLMv3 tokenizer inputs."""
        # Model max len is 512 tokens: [CLS] + one token per cell + [SEP] → n <= 510
        n = min(len(cells), self.max_cells, 510)
        max_row = max((c["row"] for c in cells), default=1) + 1
        max_col = max((c["col"] for c in cells), default=1) + 1
        row_scale = 1000.0 / max(max_row, 1)
        col_scale = 1000.0 / max(max_col, 1)

        words = []
        boxes = []
        for i in range(n):
            val = cells[i].get("value", "") or ""
            words.append(val[:50] if val else "[empty]")
            r, c = cells[i]["row"], cells[i]["col"]
            x0 = int(c * col_scale)
            y0 = int(r * row_scale)
            x1 = min(x0 + int(col_scale), 1000)
            y1 = min(y0 + int(row_scale), 1000)
            boxes.append([x0, y0, x1, y1])

        encoding = self.tokenizer(
            words,
            boxes=boxes,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=n + 2,
            is_split_into_words=True,
        )
        return {k: v.to(device) for k, v in encoding.items()}, n

    def _extract_cell_embeddings(self, hidden: torch.Tensor,
                                 n_cells: int, total_cells: int,
                                 device: torch.device) -> torch.Tensor:
        """Extract one embedding per cell from the transformer output."""
        embeddings = []
        token_idx = 1  # skip [CLS]
        for i in range(n_cells):
            if token_idx < hidden.size(0) - 1:
                embeddings.append(hidden[token_idx])
                token_idx += 1
            else:
                embeddings.append(torch.zeros(self.MODEL_DIM, device=device))
        while len(embeddings) < total_cells:
            embeddings.append(torch.zeros(self.MODEL_DIM, device=device))
        return torch.stack(embeddings[:total_cells])

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor = None,
                edge_attr: torch.Tensor = None, *,
                cells: list[dict] | None = None,
                **kwargs) -> torch.Tensor:
        """Produce per-cell hidden representations.

        Args:
            x: (N, D) feature tensor — ignored, present for API compatibility.
            edge_index: ignored.
            edge_attr: ignored.
            cells: list of cell dicts with 'value', 'row', 'col' keys.

        Returns:
            (N, hidden_dim) tensor of cell representations.
        """
        if cells is None:
            raise ValueError("LayoutLMClassifier requires 'cells' kwarg")

        device = next(self.backbone.parameters()).device
        total_cells = len(cells)
        inputs, n = self._cells_to_inputs(cells, device)

        if self._frozen:
            with torch.no_grad():
                outputs = self.backbone(**inputs)
        else:
            outputs = self.backbone(**inputs)

        hidden = outputs.last_hidden_state[0]
        cell_emb = self._extract_cell_embeddings(hidden, n, total_cells, device)

        # Project through a linear layer to match hidden_dim for edge heads
        # node_head expects MODEL_DIM input; edge heads expect hidden_dim
        # Store the raw embeddings as the "h" representation
        return cell_emb

    def classify_nodes(self, h: torch.Tensor) -> torch.Tensor:
        return self.node_head(h)

    def predict_edges(self, h: torch.Tensor, edge_pairs: torch.Tensor) -> torch.Tensor:
        if edge_pairs.size(1) == 0:
            return torch.zeros(0, device=h.device)
        # Project h to hidden_dim for the edge head
        src_emb = h[edge_pairs[0]]
        dst_emb = h[edge_pairs[1]]
        # Edge head expects hidden_dim*2; h is MODEL_DIM, so we truncate/pad
        # Use the first hidden_dim dims as proxy
        d = self._hidden_dim
        pair_feat = torch.cat([src_emb[:, :d], dst_emb[:, :d]], dim=-1)
        return self.edge_head(pair_feat).squeeze(-1)

    def predict_table_edges(self, h: torch.Tensor, edge_pairs: torch.Tensor) -> torch.Tensor:
        if edge_pairs.size(1) == 0:
            return torch.zeros(0, device=h.device)
        d = self._hidden_dim
        src_emb = h[edge_pairs[0]]
        dst_emb = h[edge_pairs[1]]
        pair_feat = torch.cat([src_emb[:, :d], dst_emb[:, :d]], dim=-1)
        return self.table_edge_head(pair_feat).squeeze(-1)

    def backbone_params(self):
        """Yield backbone parameters (for differential LR)."""
        return self.backbone.parameters()

    def head_params(self):
        """Yield classification/edge head parameters."""
        for module in [self.node_head, self.edge_head, self.table_edge_head]:
            yield from module.parameters()

    @staticmethod
    def is_available() -> bool:
        try:
            from transformers import LayoutLMv3Model
            return True
        except ImportError:
            return False


# ═══════════════════════════════════════════════════════════════════════════
# Registry
# ═══════════════════════════════════════════════════════════════════════════

ARCH_REGISTRY: dict[str, type[BaseSpreadsheetModel]] = {
    "gat": GATModel,
    "gcn": GCNModel,
    "graph_transformer": GraphTransformerModel,
    "mlp": MLPModel,
    "seq_transformer": SequenceTransformerModel,
    "adj_transformer": AdjTransformerModel,
    "spatial_edge_transformer": SpatialEdgeTransformerModel,
    "spatial_bilinear_transformer": SpatialBilinearTransformerModel,
    "dual_modality_gnn": DualModalityGNNModel,
    "layoutlm_frozen": LayoutLMClassifier,
    "layoutlm_finetune": LayoutLMClassifier,
}


def build_model(arch: str, in_dim: int, hidden_dim: int = 128,
                num_classes: int = NUM_CLASSES,
                edge_dim: int = EDGE_TYPE_DIM, **kwargs) -> BaseSpreadsheetModel:
    """Instantiate a model by architecture name."""
    if arch not in ARCH_REGISTRY:
        raise ValueError(f"Unknown architecture '{arch}'. "
                         f"Choose from: {list(ARCH_REGISTRY)}")
    cls = ARCH_REGISTRY[arch]
    init_kwargs = {"in_dim": in_dim, "hidden_dim": hidden_dim,
                   "num_classes": num_classes}
    import inspect
    sig = inspect.signature(cls.__init__)
    if "edge_dim" in sig.parameters:
        init_kwargs["edge_dim"] = edge_dim
    if arch == "layoutlm_frozen":
        init_kwargs["frozen"] = True
    elif arch == "layoutlm_finetune":
        init_kwargs["frozen"] = False
    init_kwargs.update(kwargs)
    return cls(**init_kwargs)
