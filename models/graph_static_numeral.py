"""
Phase 2: GraphStaticNumeralDiscriminator for SETU-Graph v3.

Separates overlapping ISL Static Letters (A-Z) and Numerals (0-9) using a
multi-partition Spatial Graph Convolutional Network (self, kinematic bones,
thumb-loop + torso bridges) fused with camera-space SO(3) palm orientation,
joint angles, and twin hard-negative margin learning.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from training.features.graph_v3 import (
    GRAPH_V3_FLAT_DIM,
    GRAPH_V3_GLOBAL_DIM,
    GRAPH_V3_NODE_DIM,
    GRAPH_V3_NUM_NODES,
    build_graph_v3_adjacency,
)

CLASSES_36: Tuple[str, ...] = tuple(chr(ord("A") + i) for i in range(26)) + tuple(str(d) for d in range(10))
CLASS_TO_IDX_36: Dict[str, int] = {c: i for i, c in enumerate(CLASSES_36)}

# Cross-domain homograph twins requiring hard-negative margin separation
CROSS_DOMAIN_TWINS: Dict[str, Tuple[str, ...]] = {
    "V": ("2", "U"),
    "U": ("2", "5", "V"),
    "O": ("0", "S", "C"),
    "S": ("0", "O", "C"),
    "C": ("0", "9", "O"),
    "L": ("7",),
    "W": ("3", "5", "6"),
    "Q": ("9",),
    "0": ("O", "S", "C"),
    "2": ("V", "U"),
    "3": ("W", "6"),
    "5": ("U", "W"),
    "6": ("W", "3"),
    "7": ("L",),
    "9": ("C", "Q", "F"),
    "F": ("9",),
}


def build_twin_lookup_tensor(device: Optional[torch.device] = None) -> torch.Tensor:
    """Returns `(36, 36)` boolean mask where `mask[c, t]` is True if `t` is a hard twin of `c`."""
    mat = torch.zeros((36, 36), dtype=torch.bool, device=device)
    for src, partners in CROSS_DOMAIN_TWINS.items():
        si = CLASS_TO_IDX_36[src]
        for p in partners:
            if p in CLASS_TO_IDX_36 and p != src:
                mat[si, CLASS_TO_IDX_36[p]] = True
    return mat


class SpatialGraphConvBlock(nn.Module):
    """Multi-partition spatial GCN block over 48 hand+torso nodes."""

    def __init__(self, in_dim: int, out_dim: int, num_partitions: int = 3, dropout: float = 0.12) -> None:
        super().__init__()
        self.num_partitions = num_partitions
        self.proj = nn.Linear(in_dim, out_dim * num_partitions, bias=False)
        self.norm = nn.LayerNorm(out_dim)
        self.ffn = nn.Sequential(
            nn.Linear(out_dim, out_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim * 2, out_dim),
        )
        self.norm2 = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(dropout)
        self.res_proj = nn.Identity() if in_dim == out_dim else nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: (B, V, C_in), adj: (P, V, V); matmul+sum matches einsum("puv,bpvc->buc") and exports cleanly to ONNX
        B, V, _ = x.shape
        h_p = self.proj(x).view(B, V, self.num_partitions, -1).permute(0, 2, 1, 3)  # (B, P, V, D)
        agg = torch.matmul(adj.unsqueeze(0), h_p).sum(dim=1)
        h = self.norm(self.res_proj(x) + self.drop(agg))
        h = self.norm2(h + self.drop(self.ffn(h)))
        return h


class GraphStaticNumeralDiscriminator(nn.Module):
    """
    Lightweight Spatial-Graph + SO(3) Orientation Disambiguator (~1.0M params).
    Input can be packed flat `(B, 648)` OR explicit `(nodes (B, 48, 12), gvec (B, 72))`.
    """

    def __init__(self, gcn_dim: int = 96, trunk_dim: int = 256, dropout: float = 0.18) -> None:
        super().__init__()
        adj_np = build_graph_v3_adjacency()
        self.register_buffer("adj", torch.from_numpy(adj_np))

        # Spatial channels 3..8 (`pos_local`, `bone_dir`) stay scale-invariant across close webcam and full-body photos
        self.node_stem = nn.Sequential(
            nn.Linear(6, gcn_dim),
            nn.LayerNorm(gcn_dim),
            nn.GELU(),
        )
        self.gcn1 = SpatialGraphConvBlock(gcn_dim, gcn_dim, num_partitions=3, dropout=dropout * 0.6)
        self.gcn2 = SpatialGraphConvBlock(gcn_dim, gcn_dim, num_partitions=3, dropout=dropout * 0.6)
        self.torso_anchor_stem = nn.Sequential(
            nn.Linear(6, 48),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )

        # Global geometry branch: angles(30) + dists(16) + inter(4) + flags(4) = 54-D
        self.anat_stem = nn.Sequential(
            nn.Linear(54, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        # Camera SO(3) palm basis branch (18-D) cleanly gated by `has_camera_orientation` flag
        self.orient_stem = nn.Sequential(
            nn.Linear(18, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(96, 96),
            nn.GELU(),
        )

        # Pooled: RH (mean+max = 2*gcn_dim) + LH (mean+max = 2*gcn_dim) + Torso (gcn_dim) + anchor(48) + anat(128) + orient(96)
        fused_in = 5 * gcn_dim + 48 + 128 + 96
        self.fusion_trunk = nn.Sequential(
            nn.Linear(fused_in, trunk_dim),
            nn.LayerNorm(trunk_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(trunk_dim, trunk_dim),
            nn.LayerNorm(trunk_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.head_36 = nn.Linear(trunk_dim, 36)
        self.head_domain = nn.Linear(trunk_dim, 2)       # 0 = Letter (A-Z), 1 = Numeral (0-9)
        self.head_static_valid = nn.Linear(trunk_dim, 1) # Static A-Z/0-9 vs OOD/Rest/Dynamic

    def _split_inputs(
        self, x_or_nodes: torch.Tensor, gvec: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if gvec is not None:
            return x_or_nodes, gvec
        split = GRAPH_V3_NUM_NODES * GRAPH_V3_NODE_DIM
        nodes = x_or_nodes[..., :split].view(-1, GRAPH_V3_NUM_NODES, GRAPH_V3_NODE_DIM)
        g = x_or_nodes[..., split : split + GRAPH_V3_GLOBAL_DIM]
        return nodes, g

    def forward_all(
        self, x_or_nodes: torch.Tensor, gvec: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        nodes, g = self._split_inputs(x_or_nodes, gvec)
        h = self.node_stem(nodes[:, :, 3:9])
        h = self.gcn1(h, self.adj)
        h = self.gcn2(h, self.adj)

        rh = h[:, 0:21, :]
        lh = h[:, 21:42, :]
        torso = h[:, 42:48, :]
        rh_mask = (g[:, 68:69] > 0.5).float()
        lh_mask = (g[:, 69:70] > 0.5).float()
        pose_mask = (g[:, 70:71] > 0.5).float()
        orient_mask = (g[:, 71:72] > 0.5).float()

        rh_pool = torch.cat([rh.mean(dim=1), rh.max(dim=1).values], dim=-1) * rh_mask
        lh_pool = torch.cat([lh.mean(dim=1), lh.max(dim=1).values], dim=-1) * lh_mask
        torso_pool = torso.mean(dim=1) * pose_mask
        wrist_torso = torch.clamp(torch.cat([nodes[:, 0, 0:3] * rh_mask, nodes[:, 21, 0:3] * lh_mask], dim=-1), -3.0, 3.0)
        anchor_feat = self.torso_anchor_stem(wrist_torso) * pose_mask

        anat_feat = self.anat_stem(g[:, 18:72])
        orient_feat = self.orient_stem(g[:, 0:18]) * orient_mask

        fused = torch.cat([rh_pool, lh_pool, torso_pool, anchor_feat, anat_feat, orient_feat], dim=-1)
        emb = self.fusion_trunk(fused)
        logits_36 = self.head_36(emb)
        domain_logits = self.head_domain(emb)
        valid_logit = self.head_static_valid(emb).squeeze(-1)
        return logits_36, domain_logits, valid_logit, emb

    def forward(self, x_or_nodes: torch.Tensor, gvec: Optional[torch.Tensor] = None) -> torch.Tensor:
        logits_36, _, _, _ = self.forward_all(x_or_nodes, gvec)
        return logits_36


def twin_hard_negative_margin_loss(
    logits_36: torch.Tensor,
    targets: torch.Tensor,
    twin_mask: torch.Tensor,
    margin: float = 2.0,
) -> torch.Tensor:
    """
    Enforces explicit logit margin `(z_y - max_{t in twins(y)} z_t >= margin)`
    so overlapping letter/numeral pairs (L/7, O/0, V/2, W/3/5) never hover at 50/50.
    """
    row_twins = twin_mask[targets]  # (B, 36)
    has_twin = row_twins.any(dim=1)
    if not torch.any(has_twin):
        return logits_36.new_zeros(())

    sub_logits = logits_36[has_twin]
    sub_targets = targets[has_twin]
    sub_twins = row_twins[has_twin]

    pos_scores = sub_logits.gather(1, sub_targets.unsqueeze(1)).squeeze(1)
    masked_twin_logits = torch.where(sub_twins, sub_logits, torch.full_like(sub_logits, -1e4))
    hardest_twin_scores = masked_twin_logits.max(dim=1).values
    return F.relu(hardest_twin_scores + margin - pos_scores).mean()
