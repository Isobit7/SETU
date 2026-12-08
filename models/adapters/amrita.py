"""
SETU — Amrita SLR Continuous Dynamic Phrase Classifier Adapter.

Serves the trained 2-Layer Bidirectional PyTorch LSTM with Temporal Attention
for real-time 49-class Indian Sign Language phrase recognition from 316-D spatio-temporal features.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.adapters.realsign import load_calibrated_temperature

logger = logging.getLogger("setu.models.amrita")

DEFAULT_AMRITA_MODEL_PATH = Path("models/weights/amrita_isl_phrase_bilstm.pth")


@dataclass(frozen=True)
class AmritaPrediction:
    """Represents a continuous 49-class phrase inference result."""
    phrase: str
    confidence: float
    is_known_sign: bool
    probabilities: Dict[str, float]
    top_3: List[Tuple[str, float]]
    top_5: List[Tuple[str, float]]
    raw_class_idx: int

    @property
    def label(self) -> str:
        return self.phrase


class AmritaPhraseBiLSTM(nn.Module):
    """2-Layer Bidirectional PyTorch LSTM with Temporal Attention."""

    def __init__(
        self,
        input_size: int = 316,
        hidden_size: int = 128,
        num_layers: int = 2,
        num_classes: int = 49,
        dropout: float = 0.30,
        use_deep_head: bool = False,
    ) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(input_size)
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        lstm_out_dim = hidden_size * 2

        self.attention = nn.Sequential(
            nn.Linear(lstm_out_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1, bias=False),
        )

        if use_deep_head:
            self.classifier = nn.Sequential(
                nn.Linear(lstm_out_dim, 128),
                nn.LayerNorm(128),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(128, 64),
                nn.LayerNorm(64),
                nn.SiLU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(64, num_classes),
            )
        else:
            self.classifier = nn.Sequential(
                nn.Linear(lstm_out_dim, 128),
                nn.LayerNorm(128),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(128, num_classes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(0)
        x = self.input_norm(x)
        lstm_out, _ = self.lstm(x)
        attn_weights = self.attention(lstm_out)
        attn_weights = torch.softmax(attn_weights, dim=1)
        context = torch.sum(attn_weights * lstm_out, dim=1)
        logits = self.classifier(context)
        return logits


class AmritaTemporalConvBiLSTM(nn.Module):
    """Per-channel standardized 1D Conv + 2-Layer BiLSTM + Attention/Mean-Max pooling."""

    def __init__(
        self,
        input_size: int = 316,
        hidden_size: int = 160,
        num_layers: int = 2,
        num_classes: int = 53,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.register_buffer("x_mean", torch.zeros(input_size))
        self.register_buffer("x_inv_std", torch.ones(input_size))
        self.proj = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.tconv = nn.Sequential(
            nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_size),
            nn.GELU(),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        lstm_out_dim = hidden_size * 2
        self.attention = nn.Sequential(
            nn.Linear(lstm_out_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1, bias=False),
        )
        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_dim * 2, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(192, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(0)
        x = (x - self.x_mean) * self.x_inv_std
        h = self.proj(x)
        h_conv = self.tconv(h.transpose(1, 2)).transpose(1, 2)
        h = h + h_conv
        lstm_out, _ = self.lstm(h)
        attn_w = torch.softmax(self.attention(lstm_out), dim=1)
        attn_ctx = torch.sum(attn_w * lstm_out, dim=1)
        max_ctx = torch.max(lstm_out, dim=1).values
        return self.classifier(torch.cat([attn_ctx, max_ctx], dim=-1))


class _SEBlock1D(nn.Module):
    """Channel Squeeze-and-Excitation gating across temporal hidden channels."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(16, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.SiLU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x.mean(dim=1)).unsqueeze(1)


class _MultiScaleResTCNBlock(nn.Module):
    """Multi-scale dilated temporal convolution residual block with LayerNorm & SE."""

    def __init__(self, channels: int, dropout: float = 0.22) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.c3 = nn.Conv1d(channels, channels // 2, kernel_size=3, padding=1)
        self.c5 = nn.Conv1d(channels, channels // 2, kernel_size=5, padding=2)
        self.d2 = nn.Conv1d(channels, channels, kernel_size=3, padding=2, dilation=2)
        self.proj = nn.Linear(channels * 2, channels)
        self.norm2 = nn.LayerNorm(channels)
        self.se = _SEBlock1D(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ht = F.silu(self.norm1(x)).transpose(1, 2)
        m = torch.cat([self.c3(ht), self.c5(ht), self.d2(ht)], dim=1).transpose(1, 2)
        m = self.se(F.silu(self.norm2(self.proj(m))))
        return x + self.drop(m)


class _CosineHybridHead(nn.Module):
    """L2-normalized cosine prototype + residual linear classifier for small-shot classes."""

    def __init__(self, in_dim: int, num_classes: int, dropout: float = 0.35) -> None:
        super().__init__()
        self.pre = nn.Sequential(
            nn.Linear(in_dim, 224),
            nn.LayerNorm(224),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.weight_cos = nn.Parameter(torch.randn(num_classes, 224) * 0.05)
        self.scale_cos = nn.Parameter(torch.tensor(16.0))
        self.linear_bias = nn.Linear(224, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.pre(x)
        s = torch.clamp(self.scale_cos, 4.0, 30.0)
        return s * F.linear(F.normalize(feat, dim=-1), F.normalize(self.weight_cos, dim=-1)) + 0.35 * self.linear_bias(feat)


class AmritaHybridDynamicNet(nn.Module):
    """Dual-stream masked spatial/kinematic ResTCN + BiGRU & Temporal Transformer ensemble."""

    def __init__(
        self,
        input_size: int = 316,
        hidden_size: int = 160,
        num_layers: int = 2,
        num_classes: int = 53,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.register_buffer("x_mean", torch.zeros(input_size))
        self.register_buffer("x_inv_std", torch.ones(input_size))

        stem_d = hidden_size // 2
        self.spatial_stem = nn.Sequential(
            nn.Linear(158 + 158, stem_d),
            nn.LayerNorm(stem_d),
            nn.SiLU(),
            nn.Dropout(dropout * 0.4),
        )
        self.motion_stem = nn.Sequential(
            nn.Linear(158 + 146 + 146 + 8, stem_d),
            nn.LayerNorm(stem_d),
            nn.SiLU(),
            nn.Dropout(dropout * 0.4),
        )
        fused_d = stem_d * 2

        # Branch A: Multi-Scale Dilated ResTCN + BiGRU + 2-Head Attn/Mean/Max
        self.tcn1 = _MultiScaleResTCNBlock(fused_d, dropout=dropout * 0.6)
        self.tcn2 = _MultiScaleResTCNBlock(fused_d, dropout=dropout * 0.6)
        self.gru = nn.GRU(
            input_size=fused_d,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        d_bi = hidden_size * 2
        self.gru_attn = nn.Sequential(nn.Linear(d_bi, 96), nn.Tanh(), nn.Linear(96, 2, bias=False))
        self.gru_head = _CosineHybridHead(d_bi * 4, num_classes, dropout=dropout)

        # Branch B: Positional Temporal Self-Attention Transformer Encoder
        self.pos_emb = nn.Parameter(torch.randn(1, 32, fused_d) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=fused_d,
            nhead=4,
            dim_feedforward=fused_d * 2,
            dropout=min(0.30, dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.tf_norm = nn.LayerNorm(fused_d)
        self.tf_attn = nn.Sequential(nn.Linear(fused_d, 64), nn.Tanh(), nn.Linear(64, 2, bias=False))
        self.tf_head = _CosineHybridHead(fused_d * 4, num_classes, dropout=dropout)

        self.blend_logit = nn.Parameter(torch.tensor(0.35))

    def _extract_kinematics(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        pos = x[:, :, :158]
        vel = x[:, :, 158:316]
        m_rh = (pos[:, :, 146:147] > 0.5).float()
        m_lh = (pos[:, :, 147:148] > 0.5).float()
        m_both = m_rh * m_lh
        mask_158 = torch.cat([
            m_rh.expand(-1, -1, 73),
            m_lh.expand(-1, -1, 73),
            torch.ones(B, T, 2, device=x.device, dtype=x.dtype),
            m_both.expand(-1, -1, 10),
        ], dim=-1)

        xn = (x - self.x_mean) * self.x_inv_std
        pos_std = xn[:, :, :158] * mask_158
        vel_std = xn[:, :, 158:316] * mask_158

        any_act = torch.clamp(m_rh + m_lh, 0.0, 1.0)
        act_denom = torch.clamp(mask_158.sum(dim=1, keepdim=True), min=1.0)
        mean_pos = (pos * mask_158).sum(dim=1, keepdim=True) / act_denom
        disp = (pos - mean_pos) * mask_158 * 3.0

        vh = vel[:, :, :146] * mask_158[:, :, :146]
        rms_v = torch.sqrt((vh * vh).mean(dim=(1, 2), keepdim=True) + 1e-3)
        vh_dir = torch.clamp(vh / rms_v, -4.0, 4.0)

        acc = torch.zeros_like(vh_dir)
        if T > 1:
            acc[:, 1:] = vh_dir[:, 1:] - vh_dir[:, :-1]
            acc[:, 0] = acc[:, 1]

        rh_spd = torch.sqrt((vel[:, :, :63] ** 2).sum(dim=-1, keepdim=True) + 1e-8) * m_rh
        lh_spd = torch.sqrt((vel[:, :, 73:136] ** 2).sum(dim=-1, keepdim=True) + 1e-8) * m_lh
        inter_spd = torch.sqrt((vel[:, :, 148:157] ** 2).sum(dim=-1, keepdim=True) + 1e-8) * m_both
        summary = torch.cat([
            torch.log1p(rh_spd * 0.2),
            torch.log1p(lh_spd * 0.2),
            torch.log1p(inter_spd * 0.2),
            torch.log1p(rms_v.expand(-1, T, -1) * 0.2),
            m_rh, m_lh, m_both, any_act.mean(dim=1, keepdim=True).expand(-1, T, -1),
        ], dim=-1)
        return torch.cat([pos_std, disp], dim=-1), torch.cat([vel_std, vh_dir, acc, summary], dim=-1)

    @staticmethod
    def _pool_sequence(seq: torch.Tensor, attn_proj: nn.Module) -> torch.Tensor:
        w = torch.softmax(attn_proj(seq), dim=1)
        c1 = (w[:, :, 0:1] * seq).sum(dim=1)
        c2 = (w[:, :, 1:2] * seq).sum(dim=1)
        return torch.cat([c1, c2, seq.mean(dim=1), seq.max(dim=1).values], dim=-1)

    def forward_with_branches(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (fused_logits, gru_branch_logits, transformer_branch_logits)."""
        if x.dim() == 2:
            x = x.unsqueeze(0)
        sp_in, mo_in = self._extract_kinematics(x)
        h = torch.cat([self.spatial_stem(sp_in), self.motion_stem(mo_in)], dim=-1)

        # Branch A: Multi-Scale TCN + BiGRU
        h_gru = self.tcn2(self.tcn1(h))
        gru_out, _ = self.gru(h_gru)
        z_gru = self.gru_head(self._pool_sequence(gru_out, self.gru_attn))

        # Branch B: Temporal Transformer Encoder
        T = h.shape[1]
        pos_slice = self.pos_emb[:, :min(T, self.pos_emb.shape[1]), :]
        if T > pos_slice.shape[1]:
            pos_slice = F.interpolate(pos_slice.transpose(1, 2), size=T, mode="linear", align_corners=False).transpose(1, 2)
        tf_out = self.tf_norm(self.transformer(h + pos_slice))
        z_tf = self.tf_head(self._pool_sequence(tf_out, self.tf_attn))

        w_gru = 0.45 + 0.30 * torch.sigmoid(self.blend_logit)
        z_fused = w_gru * z_gru + (1.0 - w_gru) * z_tf
        return z_fused, z_gru, z_tf

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z_fused, _, _ = self.forward_with_branches(x)
        return z_fused


def build_amrita_module(
    arch: Dict[str, Any],
    state_dict: Dict[str, Any],
    num_classes: int,
    fallback_meta: Optional[Dict[str, Any]] = None,
) -> nn.Module:
    """Instantiate the exact Amrita backbone matching checkpoint architecture metadata."""
    meta = fallback_meta or {}
    in_size = arch.get("input_size", arch.get("input_dim", meta.get("input_size", 316)))
    hid_size = arch.get("hidden_size", arch.get("hidden_dim", meta.get("hidden_size", 128)))
    n_layers = arch.get("num_layers", meta.get("num_layers", 2))
    drop = arch.get("dropout", meta.get("dropout", 0.3))

    with torch.device("cpu"):
        if arch.get("type") == "AmritaHybridDynamicNet" or "gru_head.weight_cos" in state_dict:
            return AmritaHybridDynamicNet(
                input_size=in_size,
                hidden_size=hid_size,
                num_layers=n_layers,
                num_classes=num_classes,
                dropout=drop,
            )
        if arch.get("type") == "AmritaTemporalConvBiLSTM" or "tconv.0.weight" in state_dict:
            return AmritaTemporalConvBiLSTM(
                input_size=in_size,
                hidden_size=hid_size,
                num_layers=n_layers,
                num_classes=num_classes,
                dropout=drop,
            )
        if any(k.startswith("bilstm.") for k in state_dict.keys()):
            from training.train_all_datasets_80_10_10 import SequenceBiLSTM

            return SequenceBiLSTM(
                input_size=in_size,
                hidden_size=hid_size,
                num_layers=n_layers,
                num_classes=num_classes,
                dropout=drop,
            )
        use_deep_head = any("classifier.4.weight" in k for k in state_dict.keys())
        return AmritaPhraseBiLSTM(
            input_size=in_size,
            hidden_size=hid_size,
            num_layers=n_layers,
            num_classes=num_classes,
            dropout=drop,
            use_deep_head=use_deep_head,
        )


class AmritaPhraseClassifier:
    """Inference adapter for Amrita SLR 49-class dynamic phrase recognition."""

    def __init__(self, weights_path: Path | str = DEFAULT_AMRITA_MODEL_PATH) -> None:
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Amrita model weights not found at {self.weights_path.resolve()}")

        ckpt = torch.load(str(self.weights_path), map_location="cpu", weights_only=False)
        raw_classes = ckpt.get("class_names") or ckpt.get("classes") or []
        self.class_names: List[str] = [str(c) for c in raw_classes]
        self.num_classes: int = len(self.class_names)
        arch = ckpt.get("architecture") or {}
        state_dict = ckpt["model_state_dict"]
        self.model = build_amrita_module(arch, state_dict, self.num_classes, fallback_meta=ckpt)
        self.model.load_state_dict(state_dict, assign=True)
        self.model.to("cpu")
        self.model.eval()

        self.test_accuracy = ckpt.get("test_accuracy", None)
        self.top3_accuracy = ckpt.get("top3_accuracy", None)
        self.calibration_temperature: float = (
            load_calibrated_temperature("dynamic_53", default_temp=1.0)
            if self.num_classes >= 50
            else 1.0
        )
        logger.info(
            "AmritaPhraseClassifier loaded from %s (Classes: %d, Accuracy: %s).",
            self.weights_path,
            self.num_classes,
            f"{self.test_accuracy * 100:.2f}%" if self.test_accuracy else "N/A",
        )

    @classmethod
    def from_module(
        cls,
        model: nn.Module,
        class_names: List[str],
        weights_path: Path | str = Path("models/weights/setu_unified_master.pth"),
        calibration_temperature: Optional[float] = None,
        test_accuracy: Optional[float] = None,
        top3_accuracy: Optional[float] = None,
    ) -> "AmritaPhraseClassifier":
        """Wrap an already-loaded dynamic Amrita module without reading disk weights."""
        inst = cls.__new__(cls)
        inst.weights_path = Path(weights_path)
        inst.class_names = [str(c) for c in class_names]
        inst.num_classes = len(inst.class_names)
        inst.model = model.eval()
        inst.test_accuracy = test_accuracy
        inst.top3_accuracy = top3_accuracy
        inst.calibration_temperature = (
            float(calibration_temperature)
            if calibration_temperature is not None
            else (load_calibrated_temperature("dynamic_53", default_temp=1.0) if inst.num_classes >= 50 else 1.0)
        )
        return inst

    @torch.inference_mode()
    def predict(
        self,
        features_sequence: np.ndarray,
        confidence_threshold: float = 0.40,
    ) -> AmritaPrediction:
        """
        Accepts a (T, 316) or (1, T, 316) numpy array and returns AmritaPrediction.
        """
        feat = np.asarray(features_sequence, dtype=np.float32)
        if feat.ndim == 2:
            feat = np.expand_dims(feat, axis=0)

        # Compute true [pos_158 | vel_158] when given raw 158/164/176-D trajectories
        from training.build_unified_dynamic_dataset import resample_to_20x316

        if feat.shape[-1] in (158, 164, 176):
            feat = np.expand_dims(resample_to_20x316(feat[0, :, :158]), axis=0)
        elif feat.shape[-1] < 316:
            pad_width = ((0, 0), (0, 0), (0, 316 - feat.shape[-1]))
            feat = np.pad(feat, pad_width, mode="constant")
        elif feat.shape[-1] > 316:
            feat = feat[:, :, :316]

        # Dual-view inference (full + active-trimmed) only when clip contains leading/trailing idle frames
        dev = next(self.model.parameters()).device
        if feat.shape[0] == 1 and feat.shape[1] == 20 and isinstance(self.model, AmritaHybridDynamicNet):
            act_idx = np.where((feat[0, :, 146] > 0.5) | (feat[0, :, 147] > 0.5))[0]
            if 3 <= len(act_idx) <= 16:
                a0, a1 = int(act_idx[0]), int(act_idx[-1]) + 1
                trimmed = resample_to_20x316(feat[0, a0:a1, :158])
                inp = torch.from_numpy(np.stack([feat[0], trimmed], axis=0)).to(dev)
                logits_b = self.model(inp).detach().cpu().numpy()
                logits = (0.5 * logits_b[0] + 0.5 * logits_b[1]).astype(np.float32)
            else:
                inp = torch.from_numpy(feat).to(dev)
                logits = self.model(inp).detach().cpu().numpy()[0]
        else:
            inp = torch.from_numpy(feat).to(dev)
            logits = self.model(inp).detach().cpu().numpy()[0]

        # Validation-calibrated softmax
        cal_temp = max(float(getattr(self, "calibration_temperature", 1.0)), 1e-3)
        scaled = (logits - np.max(logits)) / cal_temp
        exp_l = np.exp(scaled)
        probs = (exp_l / np.sum(exp_l)).astype(np.float32)

        sorted_indices = np.argsort(probs)[::-1]
        best_idx = int(sorted_indices[0])
        best_phrase = self.class_names[best_idx]
        p_top1 = float(probs[best_idx])

        is_known = p_top1 >= confidence_threshold
        final_phrase = best_phrase if is_known else "Awaiting Sign Input"

        top_3 = [(self.class_names[int(i)], float(probs[int(i)])) for i in sorted_indices[:3]]
        top_5 = [(self.class_names[int(i)], float(probs[int(i)])) for i in sorted_indices[:5]]
        probs_dict = {name: float(probs[i]) for i, name in enumerate(self.class_names)}

        return AmritaPrediction(
            phrase=final_phrase,
            confidence=p_top1 if is_known else 0.0,
            is_known_sign=is_known,
            probabilities=probs_dict,
            top_3=top_3,
            top_5=top_5,
            raw_class_idx=best_idx,
        )

    def predict_sequence(
        self,
        features_sequence: np.ndarray,
        confidence_threshold: float = 0.40,
    ) -> AmritaPrediction:
        """Alias for predict() to maintain interface parity with ISLSequenceLSTMClassifier."""
        return self.predict(features_sequence, confidence_threshold=confidence_threshold)

    def _empty_prediction(self) -> AmritaPrediction:
        """Returns baseline empty prediction structure when no motion or hands are detected."""
        return AmritaPrediction(
            phrase="Awaiting Sign Input",
            confidence=0.0,
            is_known_sign=False,
            probabilities={},
            top_3=[],
            top_5=[],
            raw_class_idx=-1,
        )

