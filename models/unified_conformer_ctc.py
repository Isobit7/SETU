"""
Phase 3: Compact SlowFast Spatial-Temporal Graph Conformer-CTC (~3.8-4.2M params).

Unifies static A-Z, numerals 0-9, fingerspelling, and dynamic words (including all
previously colliding dynamic words) in one end-to-end streaming causal Conformer-CTC
architecture scoped for RTX 3050 (6 GB VRAM, fp16 AMP).
"""

from __future__ import annotations

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.graph_static_numeral import SpatialGraphConvBlock
from training.features.graph_v3 import (
    GRAPH_V3_GLOBAL_DIM,
    GRAPH_V3_NODE_DIM,
    GRAPH_V3_NUM_NODES,
    build_graph_v3_adjacency,
)


class CausalConv1d(nn.Module):
    """Left-padded causal 1D convolution so streaming chunk inference sees zero future leak."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, dilation: int = 1, groups: int = 1, bias: bool = True) -> None:
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation, groups=groups, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad > 0:
            x = F.pad(x, (self.pad, 0))
        return self.conv(x)


class ConformerConvModule(nn.Module):
    """Causal Conformer depthwise convolution module with GLU gating and frame-wise LayerNorm."""

    def __init__(self, d_model: int, kernel_size: int = 7, dropout: float = 0.12) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.pw_in = nn.Linear(d_model, d_model * 2)
        self.dw_conv = CausalConv1d(d_model, d_model, kernel_size=kernel_size, groups=d_model)
        self.dw_norm = nn.LayerNorm(d_model)
        self.act = nn.SiLU()
        self.pw_out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        h = self.pw_in(self.norm(x))
        a, b = h.chunk(2, dim=-1)
        h = (a * torch.sigmoid(b)).transpose(1, 2)  # (B, D, T)
        h = self.dw_conv(h).transpose(1, 2)        # (B, T, D) strictly causal
        h = self.act(self.dw_norm(h))
        return self.drop(self.pw_out(h))


class CausalConformerBlock(nn.Module):
    """Macaron-style Conformer block (FFN/2 -> MHSA -> CausalConv -> FFN/2)."""

    def __init__(
        self,
        d_model: int = 224,
        n_heads: int = 4,
        ffn_mult: int = 3,
        conv_kernel: int = 7,
        dropout: float = 0.12,
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.causal = causal
        d_ff = d_model * ffn_mult

        self.ff1_norm = nn.LayerNorm(d_model)
        self.ff1 = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.attn_drop = nn.Dropout(dropout)

        self.conv_mod = ConformerConvModule(d_model, kernel_size=conv_kernel, dropout=dropout)

        self.ff2_norm = nn.LayerNorm(d_model)
        self.ff2 = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + 0.5 * self.ff1(self.ff1_norm(x))

        T = x.shape[1]
        attn_mask = None
        if self.causal and T > 1:
            attn_mask = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)
        xn = self.attn_norm(x)
        attn_out, _ = self.attn(
            xn, xn, xn,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + self.attn_drop(attn_out)
        x = x + self.conv_mod(x)
        x = x + 0.5 * self.ff2(self.ff2_norm(x))
        return self.final_norm(x)


class UnifiedSlowFastConformerCTC(nn.Module):
    """
    Two-stream Slow (Spatial Graph + SO(3) Orientation) + Fast (Kinematic Vel/Accel TCN)
    encoder fed into a Causal Conformer backbone with CTC & boundary state heads.
    """

    def __init__(
        self,
        vocab_size: int = 88,
        gcn_dim: int = 80,
        d_slow: int = 160,
        d_fast: int = 96,
        d_model: int = 224,
        num_layers: int = 4,
        n_heads: int = 4,
        conv_kernel: int = 7,
        dropout: float = 0.14,
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        adj_np = build_graph_v3_adjacency()
        self.register_buffer("adj", torch.from_numpy(adj_np))

        # --- SLOW STREAM: Spatial GCN + Camera SO(3) Orientation + Anatomy ---
        self.node_stem = nn.Sequential(
            nn.Linear(6, gcn_dim),
            nn.LayerNorm(gcn_dim),
            nn.GELU(),
        )
        self.gcn1 = SpatialGraphConvBlock(gcn_dim, gcn_dim, num_partitions=3, dropout=dropout * 0.5)
        self.gcn2 = SpatialGraphConvBlock(gcn_dim, gcn_dim, num_partitions=3, dropout=dropout * 0.5)
        self.torso_anchor_proj = nn.Sequential(nn.Linear(6, 48), nn.LayerNorm(48), nn.GELU())
        self.anat_proj = nn.Sequential(nn.Linear(54, 96), nn.LayerNorm(96), nn.GELU())
        self.orient_proj = nn.Sequential(nn.Linear(18, 80), nn.LayerNorm(80), nn.GELU())
        self.slow_proj = nn.Sequential(
            nn.Linear(5 * gcn_dim + 48 + 96 + 80, d_slow),
            nn.LayerNorm(d_slow),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )

        # --- FAST STREAM: Velocity, Acceleration & Palm Angular Speed + Dilated Causal TCN ---
        # Kin vector per frame: rh_wrist_vel(3) + rh_tips_mean_vel(3) + rh_accel_norm(1)
        #   + lh_wrist_vel(3) + lh_tips_mean_vel(3) + lh_accel_norm(1)
        #   + torso_vel(3) + palm_rot_speed(2) + inter_wrist_vel(3) + flags(4) = 26-D
        self.fast_in = nn.Sequential(nn.Linear(26, d_fast), nn.LayerNorm(d_fast), nn.SiLU())
        self.fast_tcn1 = CausalConv1d(d_fast, d_fast, kernel_size=3, dilation=1)
        self.fast_norm1 = nn.LayerNorm(d_fast)
        self.fast_tcn2 = CausalConv1d(d_fast, d_fast, kernel_size=3, dilation=2)
        self.fast_norm2 = nn.LayerNorm(d_fast)

        # --- FUSION + CAUSAL CONFORMER BACKBONE ---
        self.fuse_proj = nn.Sequential(
            nn.Linear(d_slow + d_fast, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout * 0.5),
        )
        self.blocks = nn.ModuleList([
            CausalConformerBlock(
                d_model=d_model,
                n_heads=n_heads,
                ffn_mult=3,
                conv_kernel=conv_kernel,
                dropout=dropout,
                causal=causal,
            )
            for _ in range(num_layers)
        ])

        self.ctc_head = nn.Linear(d_model, vocab_size)
        self.state_head = nn.Linear(d_model, 3)  # 0=Rest/Trans, 1=StaticHold, 2=DynamicStroke

    @staticmethod
    def _unpack_flat(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        split = GRAPH_V3_NUM_NODES * GRAPH_V3_NODE_DIM
        nodes = x[..., :split].view(B, T, GRAPH_V3_NUM_NODES, GRAPH_V3_NODE_DIM)
        gvec = x[..., split : split + GRAPH_V3_GLOBAL_DIM]
        return nodes, gvec

    def _compute_fast_kinematics(self, nodes: torch.Tensor, gvec: torch.Tensor) -> torch.Tensor:
        """Extracts 26-D velocity, acceleration, and angular palm speed tensor `(B, T, 26)`."""
        vel = nodes[..., 9:12]  # (B, T, 48, 3)
        accel = torch.zeros_like(vel)
        if vel.shape[1] > 1:
            accel[:, 1:] = vel[:, 1:] - vel[:, :-1]

        rh_w_vel = vel[:, :, 0, :]
        rh_tips_vel = vel[:, :, [4, 8, 12, 16, 20], :].mean(dim=2)
        rh_acc = accel[:, :, [0, 4, 8, 12, 16, 20], :].norm(dim=-1).mean(dim=-1, keepdim=True)

        lh_w_vel = vel[:, :, 21, :]
        lh_tips_vel = vel[:, :, [25, 29, 33, 37, 41], :].mean(dim=2)
        lh_acc = accel[:, :, [21, 25, 29, 33, 37, 41], :].norm(dim=-1).mean(dim=-1, keepdim=True)

        torso_vel = vel[:, :, 42:48, :].mean(dim=2)

        # Palm heading/normal angular speed & inter-wrist relative speed
        rot_speed = torch.zeros((*vel.shape[:2], 2), device=vel.device, dtype=vel.dtype)
        inter_vel = torch.zeros((*vel.shape[:2], 3), device=vel.device, dtype=vel.dtype)
        if vel.shape[1] > 1:
            rot_speed[:, 1:, 0] = (gvec[:, 1:, 6:9] - gvec[:, :-1, 6:9]).norm(dim=-1)
            rot_speed[:, 1:, 1] = (gvec[:, 1:, 15:18] - gvec[:, :-1, 15:18]).norm(dim=-1)
            inter_vel[:, 1:, :] = gvec[:, 1:, 64:67] - gvec[:, :-1, 64:67]

        flags = gvec[..., 68:72]
        return torch.cat(
            [rh_w_vel, rh_tips_vel, rh_acc, lh_w_vel, lh_tips_vel, lh_acc, torso_vel, rot_speed, inter_vel, flags],
            dim=-1,
        )

    def encode(
        self,
        x_flat: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Extracts hidden trajectory `(B, T, d_model)` before CTC/State projection heads
        for downstream Pose-to-LLM cross-attention resampling and edge distillation.
        """
        B, T, _ = x_flat.shape
        nodes, gvec = self._unpack_flat(x_flat)

        # 1. Slow Spatial Graph Stream over B*T frames (hand-intrinsic shape separated from torso anchor)
        h_n = self.node_stem(nodes[..., 3:9].reshape(B * T, GRAPH_V3_NUM_NODES, 6))
        h_n = self.gcn1(h_n, self.adj)
        h_n = self.gcn2(h_n, self.adj).view(B, T, GRAPH_V3_NUM_NODES, -1)

        rh, lh, torso = h_n[:, :, 0:21], h_n[:, :, 21:42], h_n[:, :, 42:48]
        rh_m = (gvec[:, :, 68:69] > 0.5).float()
        lh_m = (gvec[:, :, 69:70] > 0.5).float()
        po_m = (gvec[:, :, 70:71] > 0.5).float()
        or_m = (gvec[:, :, 71:72] > 0.5).float()

        rh_pool = torch.cat([rh.mean(dim=2), rh.max(dim=2).values], dim=-1) * rh_m
        lh_pool = torch.cat([lh.mean(dim=2), lh.max(dim=2).values], dim=-1) * lh_m
        torso_pool = torso.mean(dim=2) * po_m
        wrist_torso = torch.clamp(torch.cat([nodes[:, :, 0, 0:3] * rh_m, nodes[:, :, 21, 0:3] * lh_m], dim=-1), -3.0, 3.0)
        torso_anchor = self.torso_anchor_proj(wrist_torso) * po_m

        anat = self.anat_proj(gvec[:, :, 18:72])
        orient = self.orient_proj(gvec[:, :, 0:18]) * or_m
        slow_feat = self.slow_proj(torch.cat([rh_pool, lh_pool, torso_pool, torso_anchor, anat, orient], dim=-1))

        # 2. Fast Kinematic TCN Stream (strictly causal per-frame LayerNorm)
        kin = self._compute_fast_kinematics(nodes, gvec)
        fast = self.fast_in(kin)  # (B, T, D_f)
        fast = fast + F.silu(self.fast_norm1(self.fast_tcn1(fast.transpose(1, 2)).transpose(1, 2)))
        fast = fast + F.silu(self.fast_norm2(self.fast_tcn2(fast.transpose(1, 2)).transpose(1, 2)))
        fast_feat = fast

        # 3. Causal Conformer Encoder
        key_padding_mask = None
        if lengths is not None:
            idx = torch.arange(T, device=x_flat.device).unsqueeze(0)
            key_padding_mask = idx >= lengths.unsqueeze(1)

        enc = self.fuse_proj(torch.cat([slow_feat, fast_feat], dim=-1))
        for blk in self.blocks:
            enc = blk(enc, key_padding_mask=key_padding_mask)
        return enc

    def forward(
        self,
        x_flat: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x_flat: `(B, T, 648)` packed SETU-Graph v3 tensor
            lengths: optional `(B,)` valid frame lengths
        Returns:
            ctc_logits: `(B, T, vocab_size)`
            state_logits: `(B, T, 3)`
        """
        enc = self.encode(x_flat, lengths=lengths)
        return self.ctc_head(enc), self.state_head(enc)
