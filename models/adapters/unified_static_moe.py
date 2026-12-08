"""
SETU — Merged 36-Class Static Mixture-of-Experts Adapter (Letters A–Z + Numerals 0–9).

Preserves the standalone 26-class Alphabet expert (realsign_multisigner_mlp.pth) and
10-class Numeral expert (isl_numerals_mlp.pth) inside a unified nn.Module, arbitrated
by an in-graph Domain Router over invariant hand geometry and expert confidence margins
plus optional temporal-linguistic context for physical homographs (V/2, S/0, O/0, W/5).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.adapters.realsign import (
    CLASSES_26,
    RealSignMLP,
    RealSignPrediction,
    load_calibrated_temperature,
    load_calibration_bounds,
)
from training.features.geometry import FINGER_JOINT_TRIPLETS_15, normalize_hand_landmarks

logger = logging.getLogger("setu.models.unified_static_moe")

CLASSES_36: List[str] = list(CLASSES_26) + [str(i) for i in range(10)]
DEFAULT_MOE_MODEL_PATH = Path("models/weights/setu_unified_static_moe_mlp.pth")

# Physical homograph clusters between 1-hand ISL alphabets and numerals:
# Only applied when both domain predictions are genuinely competing.
HOMOGRAPH_LETTER_TO_DIGITS: Dict[str, Tuple[str, ...]] = {
    "V": ("2",),
    "O": ("0",),
    "S": ("0",),
    "W": ("5",),
    "U": ("2", "5"),
    "Q": ("9",),
}
HOMOGRAPH_DIGIT_TO_LETTERS: Dict[str, Tuple[str, ...]] = {
    "2": ("V", "U"),
    "0": ("O", "S"),
    "5": ("W", "U"),
    "9": ("Q",),
}
# Restricted strictly to genuine 1-hand physical twins (preventing false triggers on B/D/F/I/K/R)
CROSS_DOMAIN_AMBIGUITY_PAIRS: Dict[str, Tuple[str, ...]] = {
    "V": ("2",),
    "U": ("2", "5"),
    "O": ("0",),
    "S": ("0",),
    "C": ("0", "9"),
    "L": ("7",),
    "W": ("3", "5"),
    "Q": ("9",),
}


class JointResidualBlock36(nn.Module):
    """LayerNorm-GELU residual block for joint 198-D coordinate + anatomical feature head."""

    def __init__(self, dim: int, dropout: float = 0.18) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class UnifiedStaticMoE(nn.Module):
    """Unified 36-class MoE combining Alphabet (26) + Numeral (10) MLPs with a joint 198-D geometric discriminator."""

    def __init__(
        self,
        alpha_arch: Optional[Dict[str, Any]] = None,
        num_arch: Optional[Dict[str, Any]] = None,
        router_hidden1: int = 128,
        router_hidden2: int = 64,
        dropout: float = 0.18,
        use_joint_head: bool = False,
        joint_hidden1: int = 384,
        joint_hidden2: int = 192,
        joint_dropout: float = 0.18,
        use_static_gate: bool = False,
    ) -> None:
        super().__init__()
        alpha_cfg = alpha_arch or {"input_dim": 126, "hidden1": 208, "hidden2": 96, "num_classes": 26, "dropout": 0.16, "use_batchnorm": True}
        num_cfg = num_arch or {"input_dim": 126, "hidden1": 256, "hidden2": 128, "num_classes": 10, "dropout": 0.22, "use_batchnorm": True}
        self.use_joint_head = bool(use_joint_head)
        self.use_static_gate = bool(use_static_gate)

        self.alpha_expert = RealSignMLP(
            input_dim=int(alpha_cfg.get("input_dim", 126)),
            hidden1=int(alpha_cfg.get("hidden1", 208)),
            hidden2=int(alpha_cfg.get("hidden2", 96)),
            num_classes=int(alpha_cfg.get("num_classes", 26)),
            dropout=float(alpha_cfg.get("dropout", 0.16)),
            use_batchnorm=bool(alpha_cfg.get("use_batchnorm", True)),
        )
        self.num_expert = RealSignMLP(
            input_dim=int(num_cfg.get("input_dim", 126)),
            hidden1=int(num_cfg.get("hidden1", 256)),
            hidden2=int(num_cfg.get("hidden2", 128)),
            num_classes=int(num_cfg.get("num_classes", 10)),
            dropout=float(num_cfg.get("dropout", 0.22)),
            use_batchnorm=bool(num_cfg.get("use_batchnorm", True)),
        )

        # Learnable log-temperatures keep domain softmax sharpness balanced cleanly
        self.log_temp_alpha = nn.Parameter(torch.zeros(1))
        self.log_temp_num = nn.Parameter(torch.zeros(1))

        triplets = torch.tensor(FINGER_JOINT_TRIPLETS_15, dtype=torch.long)
        self.register_buffer("triplet_a", triplets[:, 0])
        self.register_buffer("triplet_b", triplets[:, 1])
        self.register_buffer("triplet_c", triplets[:, 2])
        self.register_buffer("tip_idx", torch.tensor([4, 8, 12, 16, 20], dtype=torch.long))
        self.register_buffer("adj_a_idx", torch.tensor([4, 8, 12, 16], dtype=torch.long))
        self.register_buffer("adj_b_idx", torch.tensor([8, 12, 16, 20], dtype=torch.long))
        self.register_buffer("thumb_target_idx", torch.tensor([8, 12, 16, 20], dtype=torch.long))
        self.register_buffer("curl_tip_idx", torch.tensor([8, 12, 16], dtype=torch.long))
        self.register_buffer("curl_mcp_idx", torch.tensor([5, 9, 13], dtype=torch.long))

        if self.use_joint_head:
            self.rich_dim = 126 + 72  # 198-D raw + dual-hand anatomical descriptors
            self.joint_head_36 = nn.Sequential(
                nn.Linear(self.rich_dim, joint_hidden1),
                nn.LayerNorm(joint_hidden1),
                nn.GELU(),
                nn.Dropout(joint_dropout),
                JointResidualBlock36(joint_hidden1, dropout=joint_dropout),
                nn.Linear(joint_hidden1, joint_hidden2),
                nn.LayerNorm(joint_hidden2),
                nn.GELU(),
                nn.Dropout(joint_dropout * 0.5),
                nn.Linear(joint_hidden2, 36),
            )
            self.log_temp_joint = nn.Parameter(torch.zeros(1))
            self.mix_logit = nn.Parameter(torch.tensor([0.35], dtype=torch.float32))
            # 198 rich + 26 z_a + 10 z_n + 36 z_j + 2 j_dom + 10 stats = 282
            self.router_input_dim = 282
        else:
            self.rich_dim = 126 + 30
            # legacy aux features: 126 raw + 30 geom + 26 z_a + 10 z_n + 10 stats = 202
            self.router_input_dim = 202

        self.domain_router = nn.Sequential(
            nn.Linear(self.router_input_dim, router_hidden1),
            nn.LayerNorm(router_hidden1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(router_hidden1, router_hidden2),
            nn.LayerNorm(router_hidden2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(router_hidden2, 2),
        )
        if self.use_static_gate:
            self.static_validity_head = nn.Sequential(
                nn.Linear(self.router_input_dim, 96),
                nn.LayerNorm(96),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(96, 1),
            )
        else:
            self.static_validity_head = None

    def _extract_single_hand_anatomy(self, hand_63: torch.Tensor, valid_flag: torch.Tensor) -> torch.Tensor:
        """Compute 34-D ONNX-safe invariant anatomical descriptors for one 63-D normalized hand."""
        pts = hand_63.view(-1, 21, 3)
        tips = pts[:, self.tip_idx, :]
        wrist_d = torch.sqrt((tips * tips).sum(dim=-1) + 1e-8)

        p1 = pts[:, self.adj_a_idx, :]
        p2 = pts[:, self.adj_b_idx, :]
        adj_d = torch.sqrt(((p1 - p2) ** 2).sum(dim=-1) + 1e-8)

        thumb_d = torch.sqrt(((pts[:, self.thumb_target_idx, :] - pts[:, 4:5, :]) ** 2).sum(dim=-1) + 1e-8)

        v_ba = pts[:, self.triplet_a, :] - pts[:, self.triplet_b, :]
        v_bc = pts[:, self.triplet_c, :] - pts[:, self.triplet_b, :]
        dot = (v_ba * v_bc).sum(dim=-1)
        denom = torch.sqrt((v_ba * v_ba).sum(dim=-1) + 1e-7) * torch.sqrt((v_bc * v_bc).sum(dim=-1) + 1e-7)
        cosines = torch.clamp(dot / denom, -1.0, 1.0)

        # Palm plane normal from Index MCP(5) x Pinky MCP(17) around Wrist(0) without torch.cross
        v1 = pts[:, 5, :] - pts[:, 0, :]
        v2 = pts[:, 17, :] - pts[:, 0, :]
        cx = v1[:, 1:2] * v2[:, 2:3] - v1[:, 2:3] * v2[:, 1:2]
        cy = v1[:, 2:3] * v2[:, 0:1] - v1[:, 0:1] * v2[:, 2:3]
        cz = v1[:, 0:1] * v2[:, 1:2] - v1[:, 1:2] * v2[:, 0:1]
        norm_c = torch.sqrt(cx * cx + cy * cy + cz * cz + 1e-7)
        palm_norm = torch.cat([cx, cy, cz], dim=-1) / norm_c

        curl_dy = pts[:, self.curl_tip_idx, 1] - pts[:, self.curl_mcp_idx, 1]
        anat = torch.cat([wrist_d, adj_d, thumb_d, cosines, palm_norm, curl_dy], dim=-1)
        return anat * valid_flag

    def _compute_hand_geometry(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        lh = x[:, :63]
        rh = x[:, 63:]
        lh_norm = torch.sqrt((lh * lh).sum(dim=-1, keepdim=True) + 1e-8)
        rh_norm = torch.sqrt((rh * rh).sum(dim=-1, keepdim=True) + 1e-8)
        has_lh = (lh_norm > 0.05).float()
        has_rh = (rh_norm > 0.05).float()
        two_hand = has_lh * has_rh
        energy_ratio = torch.clamp(lh_norm / (rh_norm + 0.05), 0.0, 2.0)

        if self.use_joint_head:
            anat_lh = self._extract_single_hand_anatomy(lh, has_lh)
            anat_rh = self._extract_single_hand_anatomy(rh, has_rh)
            geom = torch.cat([has_lh, has_rh, two_hand, energy_ratio, anat_lh, anat_rh], dim=-1)
            return geom, two_hand

        p_flat = rh * has_rh + lh * (1.0 - has_rh)
        pts = p_flat.view(-1, 21, 3)

        tips = pts[:, [4, 8, 12, 16, 20], :]
        wrist_d = torch.sqrt((tips * tips).sum(dim=-1) + 1e-8)

        p1 = pts[:, [4, 8, 12, 16], :]
        p2 = pts[:, [8, 12, 16, 20], :]
        adj_d = torch.sqrt(((p1 - p2) ** 2).sum(dim=-1) + 1e-8)

        thumb_d = torch.sqrt(((pts[:, [8, 12, 16, 20], :] - pts[:, 4:5, :]) ** 2).sum(dim=-1) + 1e-8)

        v_ba = pts[:, self.triplet_a, :] - pts[:, self.triplet_b, :]
        v_bc = pts[:, self.triplet_c, :] - pts[:, self.triplet_b, :]
        dot = (v_ba * v_bc).sum(dim=-1)
        denom = torch.sqrt((v_ba * v_ba).sum(dim=-1) + 1e-7) * torch.sqrt((v_bc * v_bc).sum(dim=-1) + 1e-7)
        cosines = torch.clamp(dot / denom, -1.0, 1.0)

        geom = torch.cat([two_hand, energy_ratio, wrist_d, adj_d, thumb_d, cosines], dim=-1)
        return geom, two_hand

    def _compute_core(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Shared MoE computation returning (logits_36, gate_probs, p_alpha, p_num, two_hand, valid_logit, z_joint)."""
        geom, two_hand = self._compute_hand_geometry(x)
        z_alpha = self.alpha_expert(x)
        z_num = self.num_expert(x)

        t_alpha = torch.clamp(torch.exp(self.log_temp_alpha), min=0.45, max=2.5)
        t_num = torch.clamp(torch.exp(self.log_temp_num), min=0.45, max=2.5)
        p_alpha = F.softmax(z_alpha / t_alpha, dim=-1)
        p_num = F.softmax(z_num / t_num, dim=-1)

        a_top2 = torch.topk(p_alpha, 2, dim=-1).values
        n_top2 = torch.topk(p_num, 2, dim=-1).values
        a_margin = a_top2[:, 0:1] - a_top2[:, 1:2]
        n_margin = n_top2[:, 0:1] - n_top2[:, 1:2]
        a_ent = -(p_alpha * torch.log(p_alpha + 1e-7)).sum(dim=-1, keepdim=True) / 3.2580965
        n_ent = -(p_num * torch.log(p_num + 1e-7)).sum(dim=-1, keepdim=True) / 2.3025851
        a_lse = torch.logsumexp(z_alpha, dim=-1, keepdim=True) * 0.1
        n_lse = torch.logsumexp(z_num, dim=-1, keepdim=True) * 0.1
        a_zmax = z_alpha.max(dim=-1, keepdim=True).values * 0.1
        n_zmax = z_num.max(dim=-1, keepdim=True).values * 0.1
        stats = torch.cat([
            a_top2[:, 0:1], a_margin, a_ent, a_lse, a_zmax,
            n_top2[:, 0:1], n_margin, n_ent, n_lse, n_zmax,
        ], dim=-1)

        z_joint: Optional[torch.Tensor] = None
        if self.use_joint_head:
            rich_198 = torch.cat([x, geom], dim=-1)
            z_joint = self.joint_head_36(rich_198)
            t_joint = torch.clamp(torch.exp(self.log_temp_joint), min=0.45, max=2.5)
            p_joint = F.softmax(z_joint / t_joint, dim=-1)
            router_in = torch.cat([
                rich_198,
                torch.clamp(z_alpha * 0.1, -3.0, 3.0),
                torch.clamp(z_num * 0.1, -3.0, 3.0),
                torch.clamp(z_joint * 0.1, -3.0, 3.0),
                p_joint[:, :26].sum(dim=-1, keepdim=True),
                p_joint[:, 26:].sum(dim=-1, keepdim=True),
                stats,
            ], dim=-1)
            gate_probs = F.softmax(self.domain_router(router_in), dim=-1)
            p_moe = torch.cat([gate_probs[:, 0:1] * p_alpha, gate_probs[:, 1:2] * p_num], dim=-1)
            mix = 0.25 + 0.30 * torch.sigmoid(self.mix_logit)
            probs_36 = (1.0 - mix) * p_moe + mix * p_joint
        else:
            router_in = torch.cat([x, geom, torch.clamp(z_alpha * 0.1, -3.0, 3.0), torch.clamp(z_num * 0.1, -3.0, 3.0), stats], dim=-1)
            gate_probs = F.softmax(self.domain_router(router_in), dim=-1)
            probs_36 = torch.cat([gate_probs[:, 0:1] * p_alpha, gate_probs[:, 1:2] * p_num], dim=-1)

        logits_36 = torch.log(torch.clamp(probs_36, min=1e-7))
        if self.use_static_gate and self.static_validity_head is not None:
            valid_logit = self.static_validity_head(router_in).squeeze(-1)
            logits_36 = logits_36 * (0.06 + 0.94 * torch.sigmoid(valid_logit).unsqueeze(-1))
        else:
            valid_logit = torch.full((x.shape[0],), 5.0, device=x.device, dtype=x.dtype)
        return logits_36, gate_probs, p_alpha, p_num, two_hand, valid_logit, z_joint

    def forward_with_full_details(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run merged MoE forward pass returning (logits_36, gate_probs, p_alpha, p_num, two_hand, valid_prob)."""
        logits_36, gate_probs, p_alpha, p_num, two_hand, valid_logit, _ = self._compute_core(x)
        return logits_36, gate_probs, p_alpha, p_num, two_hand, torch.sigmoid(valid_logit)

    def forward_with_details(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run merged MoE forward pass returning (logits_36, gate_probs, p_alpha, p_num, two_hand)."""
        return self.forward_with_full_details(x)[:5]

    def forward_with_static_gate(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Training helper returning (logits_36, gate_probs, static_valid_logit, z_joint)."""
        logits_36, gate_probs, _, _, _, valid_logit, z_joint = self._compute_core(x)
        return logits_36, gate_probs, valid_logit, z_joint

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits_36, _, _, _, _ = self.forward_with_details(x)
        return logits_36


class UnifiedStaticMoEClassifier:
    """Inference adapter for SETU's merged 36-class Static Alphabet + Numeral Mixture-of-Experts."""

    DEFAULT_CONFIDENCE_THRESHOLD = 0.35

    def __init__(self, weights_path: Path | str = DEFAULT_MOE_MODEL_PATH) -> None:
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Merged MoE weights not found at {self.weights_path.resolve()}")

        ckpt = torch.load(str(self.weights_path), map_location="cpu", weights_only=False)
        self.class_names: List[str] = [str(c) for c in ckpt.get("classes", CLASSES_36)]
        self.num_classes: int = len(self.class_names)
        arch = ckpt.get("architecture", {}) if isinstance(ckpt, dict) else {}

        self.input_dim: int = int(arch.get("input_dim", 126))
        self.use_batchnorm: bool = True
        self.test_accuracy = ckpt.get("test_accuracy")
        self.macro_f1 = ckpt.get("macro_f1")

        self.model = UnifiedStaticMoE(
            alpha_arch=arch.get("alpha_arch"),
            num_arch=arch.get("num_arch"),
            router_hidden1=int(arch.get("router_hidden1", 128)),
            router_hidden2=int(arch.get("router_hidden2", 64)),
            dropout=float(arch.get("dropout", 0.18)),
            use_joint_head=bool(arch.get("use_joint_head", False)),
            joint_hidden1=int(arch.get("joint_hidden1", 384)),
            joint_hidden2=int(arch.get("joint_hidden2", 192)),
            joint_dropout=float(arch.get("joint_dropout", 0.18)),
            use_static_gate=bool(arch.get("use_static_gate", any(k.startswith("static_validity_head.") for k in ckpt["model_state_dict"]))),
        )
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.model.eval()

        self.ema_alpha: float = 0.40
        self._ema_probs: Optional[np.ndarray] = None
        self._last_mtime: float = self.weights_path.stat().st_mtime
        self.calibration_temperature: float = load_calibrated_temperature("static_moe_36", default_temp=1.24)
        bounds = load_calibration_bounds()
        self.min_margin: float = float(bounds.get("static_min_margin", 0.06))
        self.max_norm_entropy: float = float(bounds.get("static_max_norm_entropy", 0.68))

        logger.info(
            "UnifiedStaticMoEClassifier loaded from %s (%d classes A–Z+0–9, Test Acc: %s, Macro-F1: %s).",
            self.weights_path,
            self.num_classes,
            f"{self.test_accuracy * 100:.2f}%" if self.test_accuracy else "N/A",
            f"{self.macro_f1:.4f}" if self.macro_f1 else "N/A",
        )

    @classmethod
    def from_module(
        cls,
        model: UnifiedStaticMoE,
        weights_path: Path | str = Path("models/weights/setu_unified_master.pth"),
        classes: Optional[List[str]] = None,
        calibration_temperature: Optional[float] = None,
        test_accuracy: Optional[float] = None,
        macro_f1: Optional[float] = None,
    ) -> "UnifiedStaticMoEClassifier":
        """Wrap an already-loaded UnifiedStaticMoE module without re-reading standalone weights."""
        inst = cls.__new__(cls)
        inst.weights_path = Path(weights_path)
        inst.class_names = [str(c) for c in (classes or CLASSES_36)]
        inst.num_classes = len(inst.class_names)
        inst.input_dim = 126
        inst.use_batchnorm = True
        inst.test_accuracy = test_accuracy
        inst.macro_f1 = macro_f1
        inst.model = model.eval()
        inst.ema_alpha = 0.40
        inst._ema_probs = None
        inst._last_mtime = inst.weights_path.stat().st_mtime if inst.weights_path.exists() else 0.0
        inst.calibration_temperature = (
            float(calibration_temperature)
            if calibration_temperature is not None
            else load_calibrated_temperature("static_moe_36", default_temp=1.0)
        )
        bounds = load_calibration_bounds()
        inst.min_margin = float(bounds.get("static_min_margin", 0.06))
        inst.max_norm_entropy = float(bounds.get("static_max_norm_entropy", 0.68))
        return inst

    def reset_smoothing(self) -> None:
        self._ema_probs = None

    @staticmethod
    def _should_lock_numerals(
        allow_numerals: Optional[bool],
        two_hands_webcam: bool,
        p_alpha: np.ndarray,
    ) -> bool:
        """All ISL numerals 0-9 are 1-handed; lock digits out when both webcam hands actively sign a letter."""
        return bool(allow_numerals is False or (two_hands_webcam and float(np.max(p_alpha)) >= 0.30))

    @staticmethod
    def _mirror_126d(vec: np.ndarray) -> np.ndarray:
        """Mirror normalized left/right slots across sagittal X axis for ambidextrous support."""
        lh = vec[:63].copy().reshape(21, 3)
        rh = vec[63:].copy().reshape(21, 3)
        lh_has = float(np.linalg.norm(lh)) > 1e-3
        rh_has = float(np.linalg.norm(rh)) > 1e-3
        if lh_has and rh_has:
            lh[:, 0] *= -1.0
            rh[:, 0] *= -1.0
            return np.concatenate([rh.flatten(), lh.flatten()]).astype(np.float32)
        if lh_has and not rh_has:
            lh[:, 0] *= -1.0
            return np.concatenate([np.zeros(63, dtype=np.float32), lh.flatten()]).astype(np.float32)
        return vec

    @staticmethod
    def _apply_context_homograph_arbitration(
        probs: np.ndarray,
        p_alpha: np.ndarray,
        p_num: np.ndarray,
        gate_probs: np.ndarray,
        two_hand_active: bool,
        domain_context: Optional[str],
        allow_context_prior: bool = False,
        allow_numerals: Optional[bool] = None,
        two_hands_webcam: bool = False,
    ) -> np.ndarray:
        """
        Arbitrate two-hand geometry & physical homograph ties (V/2, S/0, O/0, W/5, U/2/5).
        By default runs purely on physical evidence (two_hand_active + router gate posterior);
        temporal domain_context prior is only applied when allow_context_prior=True.
        """
        out = probs.copy()

        # 0. Strict one-hand physical domain law for ISL numerals:
        # When explicitly disabled OR when both hands are actively raised and Alphabet expert sees a plausible sign,
        # zero out digits 0-9 completely so 2-hand letters never output digits or prompt numeral disambiguation.
        if UnifiedStaticMoEClassifier._should_lock_numerals(allow_numerals, two_hands_webcam, p_alpha):
            out[26:] = 0.0
            total_alpha = float(np.sum(out[:26]))
            if total_alpha > 1e-7:
                out = (out / total_alpha).astype(np.float32)
            return out

        # 1. Two-hand feature guard: 93% of ISL numerals are 1-handed, whereas 54% of A-Z use 2 hands.
        if two_hand_active:
            out[:26] *= 1.35
            out[26:] *= 0.35

        # 2. Optional explicit temporal context prior (disabled by default per Section 7)
        a_best_idx = int(np.argmax(p_alpha))
        n_best_idx = int(np.argmax(p_num))
        a_lbl = CLASSES_36[a_best_idx]
        n_lbl = CLASSES_36[26 + n_best_idx]
        a_conf = float(p_alpha[a_best_idx])
        n_conf = float(p_num[n_best_idx])

        is_known_homograph = (
            a_lbl in HOMOGRAPH_LETTER_TO_DIGITS and n_lbl in HOMOGRAPH_LETTER_TO_DIGITS[a_lbl]
        )

        if allow_context_prior and domain_context == "alpha":
            out[:26] *= 1.35
            out[26:] *= 0.55
            if is_known_homograph and a_conf >= 0.30 and float(gate_probs[0]) >= 0.22:
                out[a_best_idx] = max(out[a_best_idx], out[26 + n_best_idx] + 0.15)
        elif allow_context_prior and domain_context == "num":
            out[26:] *= 1.35
            out[:26] *= 0.55
            if is_known_homograph and n_conf >= 0.30 and float(gate_probs[1]) >= 0.22:
                out[26 + n_best_idx] = max(out[26 + n_best_idx], out[a_best_idx] + 0.15)
        elif is_known_homograph and a_conf >= 0.45 and n_conf >= 0.45 and not two_hand_active:
            # Cold start physical tie (e.g. single-handed upright 'V' vs '2' or 'O' vs '0'):
            # Only favor letter when the gated MoE posterior itself is genuinely ambiguous.
            p_a_gated = float(out[a_best_idx])
            p_n_gated = float(out[26 + n_best_idx])
            if float(gate_probs[0]) >= 0.30 and (p_n_gated - p_a_gated) < 0.15:
                out[a_best_idx] = max(out[a_best_idx], out[26 + n_best_idx] + 0.08)

        total = float(np.sum(out))
        if total > 1e-7:
            out = (out / total).astype(np.float32)
        return out

    def predict(
        self,
        features: np.ndarray,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        apply_smoothing: bool = False,
        apply_heuristic_boost: bool = False,
        raw_landmarks_21x3: Optional[np.ndarray] = None,
        domain_context: Optional[str] = None,
        allow_context_prior: bool = False,
        allow_numerals: Optional[bool] = None,
        two_hands_webcam: bool = False,
    ) -> RealSignPrediction:
        return self.predict_vector(
            features,
            confidence_threshold=confidence_threshold,
            apply_smoothing=apply_smoothing,
            apply_heuristic_boost=apply_heuristic_boost,
            raw_landmarks_21x3=raw_landmarks_21x3,
            domain_context=domain_context,
            allow_context_prior=allow_context_prior,
            allow_numerals=allow_numerals,
            two_hands_webcam=two_hands_webcam,
        )

    @torch.inference_mode()
    def predict_vector(
        self,
        features: np.ndarray,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        apply_smoothing: bool = False,
        apply_heuristic_boost: bool = False,
        raw_landmarks_21x3: Optional[np.ndarray] = None,
        domain_context: Optional[str] = None,
        allow_context_prior: bool = False,
        allow_numerals: Optional[bool] = None,
        two_hands_webcam: bool = False,
    ) -> RealSignPrediction:
        feat_vec = np.asarray(features, dtype=np.float32)
        if feat_vec.ndim == 2 and feat_vec.shape == (21, 3):
            norm_pts, _ = normalize_hand_landmarks(feat_vec)
            feat_vec = np.concatenate([np.zeros(63, dtype=np.float32), norm_pts.flatten()])
        elif feat_vec.ndim == 1 and feat_vec.shape[0] == 63:
            feat_vec = np.concatenate([np.zeros(63, dtype=np.float32), feat_vec])

        if feat_vec.ndim != 1 or feat_vec.shape[0] != 126:
            raise ValueError(f"Expected feature vector shape (126,), got {feat_vec.shape}")
        if not np.all(np.isfinite(feat_vec)):
            raise ValueError("Feature vector contains NaN or Inf values")

        if confidence_threshold > 0.0 and float(np.linalg.norm(feat_vec)) < 1e-3:
            return self._empty_prediction()

        mirrored = self._mirror_126d(feat_vec)
        has_mirrored = not np.allclose(mirrored, feat_vec, atol=1e-5)

        if has_mirrored:
            batch = torch.from_numpy(np.stack([feat_vec, mirrored], axis=0))
            logits_b, gate_b, pa_b, pn_b, th_b, vp_b = self.model.forward_with_full_details(batch)
            best_row = 1 if float(logits_b[1].max()) > float(logits_b[0].max()) else 0
        else:
            batch = torch.from_numpy(feat_vec).unsqueeze(0)
            logits_b, gate_b, pa_b, pn_b, th_b, vp_b = self.model.forward_with_full_details(batch)
            best_row = 0

        logits_arr = logits_b[best_row].cpu().numpy()
        gate_probs = gate_b[best_row].cpu().numpy()
        p_alpha = pa_b[best_row].cpu().numpy()
        p_num = pn_b[best_row].cpu().numpy()
        two_hand_active = bool(float(th_b[best_row].item()) > 0.5)
        valid_prob = float(vp_b[best_row].item())
        numerals_locked = self._should_lock_numerals(allow_numerals, two_hands_webcam, p_alpha)

        cal_temp = max(float(getattr(self, "calibration_temperature", 1.0)), 1e-3)
        scaled_logits = (logits_arr - np.max(logits_arr)) / cal_temp
        raw_probs = np.exp(scaled_logits)
        raw_probs = (raw_probs / np.sum(raw_probs)).astype(np.float32)

        raw_probs = self._apply_context_homograph_arbitration(
            probs=raw_probs,
            p_alpha=p_alpha,
            p_num=p_num,
            gate_probs=gate_probs,
            two_hand_active=two_hand_active,
            domain_context=domain_context,
            allow_context_prior=allow_context_prior,
            allow_numerals=allow_numerals,
            two_hands_webcam=two_hands_webcam,
        )

        homo_flip_pair: Optional[Tuple[str, str]] = None
        if apply_smoothing:
            if self._ema_probs is None or self._ema_probs.shape != raw_probs.shape:
                self._ema_probs = raw_probs.copy()
            else:
                prev_best_idx = int(np.argmax(self._ema_probs))
                raw_best_idx = int(np.argmax(raw_probs))
                raw_best_p = float(raw_probs[raw_best_idx])
                prev_lbl = self.class_names[prev_best_idx]
                raw_lbl = self.class_names[raw_best_idx]
                is_homo_twin_flip = bool(
                    prev_best_idx != raw_best_idx
                    and not two_hand_active
                    and not numerals_locked
                    and (
                        raw_lbl in CROSS_DOMAIN_AMBIGUITY_PAIRS.get(prev_lbl, ())
                        or prev_lbl in CROSS_DOMAIN_AMBIGUITY_PAIRS.get(raw_lbl, ())
                    )
                )
                if is_homo_twin_flip:
                    alpha = 0.35
                    homo_flip_pair = (prev_lbl, raw_lbl) if prev_best_idx < 26 else (raw_lbl, prev_lbl)
                else:
                    alpha = 0.85 if (raw_best_idx != prev_best_idx and raw_best_p >= 0.88) else 0.45
                self._ema_probs = (alpha * raw_probs + (1.0 - alpha) * self._ema_probs).astype(np.float32)
            probs = self._ema_probs.copy()
            if numerals_locked:
                probs[26:] = 0.0
                total_a = float(np.sum(probs[:26]))
                if total_a > 1e-7:
                    probs = (probs / total_a).astype(np.float32)
        else:
            probs = raw_probs

        sorted_indices = np.argsort(probs)[::-1]
        best_idx = int(sorted_indices[0])
        best_label = self.class_names[best_idx]
        p_top1 = float(probs[best_idx])
        p_top2 = float(probs[sorted_indices[1]]) if len(sorted_indices) > 1 else 0.0
        margin = p_top1 - p_top2

        effective_min_conf = float(confidence_threshold) if confidence_threshold > 0.0 else 0.0
        effective_min_margin = self.min_margin if confidence_threshold > 0.0 else 0.0
        norm_entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-8, 1.0))) / np.log(max(len(probs), 2)))

        if p_top1 < effective_min_conf or margin < effective_min_margin or (confidence_threshold > 0.0 and norm_entropy > self.max_norm_entropy):
            is_known = False
            final_label = "Awaiting Sign Input"
            final_conf = 0.0
        else:
            is_known = True
            final_label = best_label
            final_conf = p_top1

        # Cross-domain 1-hand ambiguity detection on genuine static handshapes (do not block close letter/digit ties!)
        is_ambiguous = False
        ambiguity_candidates: Optional[Tuple[str, str]] = None
        if confidence_threshold > 0.0 and not two_hand_active and not numerals_locked:
            a_fused_idx = int(np.argmax(probs[:26]))
            n_fused_idx = int(np.argmax(probs[26:]))
            a_cand = self.class_names[a_fused_idx]
            n_cand = self.class_names[26 + n_fused_idx]
            pa_fused = float(probs[a_fused_idx])
            pn_fused = float(probs[26 + n_fused_idx])

            has_foreground = (
                (is_known or max(pa_fused, pn_fused) >= 0.30 or p_top1 >= 0.32)
                and (valid_prob >= 0.45 if (self.model.use_static_gate and self.model.static_validity_head is not None) else True)
                and norm_entropy <= min(0.82, self.max_norm_entropy + 0.10)
            )
            if has_foreground:
                a_exp_lbl = self.class_names[int(np.argmax(p_alpha))]
                n_exp_lbl = self.class_names[26 + int(np.argmax(p_num))]
                a_exp_conf = float(np.max(p_alpha))
                n_exp_conf = float(np.max(p_num))

                pair_match = (
                    (n_cand in CROSS_DOMAIN_AMBIGUITY_PAIRS.get(a_cand, ()))
                    or (n_exp_lbl in CROSS_DOMAIN_AMBIGUITY_PAIRS.get(a_exp_lbl, ()))
                )
                fused_margin = abs(pa_fused - pn_fused)
                router_uncertain = float(np.max(gate_probs)) < 0.88
                probs_compete = (pa_fused >= 0.22 and pn_fused >= 0.22 and fused_margin < 0.24)
                experts_disagree = (
                    min(a_exp_conf, n_exp_conf) >= 0.55
                    and router_uncertain
                    and min(pa_fused, pn_fused) >= 0.14
                    and fused_margin < 0.32
                )
                homograph_compete = pair_match and (
                    (min(pa_fused, pn_fused) >= 0.15 and fused_margin < 0.30)
                    or (router_uncertain and min(a_exp_conf, n_exp_conf) >= 0.50 and min(pa_fused, pn_fused) >= 0.10)
                )
                if homo_flip_pair is not None and min(a_exp_conf, n_exp_conf) >= 0.45:
                    is_ambiguous = True
                    ambiguity_candidates = homo_flip_pair
                elif probs_compete or experts_disagree or homograph_compete:
                    is_ambiguous = True
                    disp_alpha = a_cand if pa_fused >= 0.14 else a_exp_lbl
                    disp_num = n_cand if pn_fused >= 0.14 else n_exp_lbl
                    ambiguity_candidates = (disp_alpha, disp_num)

        top_3 = [(self.class_names[int(i)], float(probs[int(i)])) for i in sorted_indices[:3]]
        probs_dict = {name: float(probs[i]) for i, name in enumerate(self.class_names)}
        logits_dict = {name: float(logits_arr[i]) for i, name in enumerate(self.class_names)}

        return RealSignPrediction(
            letter=final_label,
            confidence=final_conf,
            is_known_sign=is_known,
            probabilities=probs_dict,
            top_3=top_3,
            raw_class_idx=best_idx,
            logits=logits_dict,
            is_ambiguous=is_ambiguous,
            ambiguity_candidates=ambiguity_candidates,
        )

    def predict_landmarks(
        self,
        landmarks_21x3: np.ndarray,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        apply_smoothing: bool = False,
        apply_heuristic_boost: bool = False,
        domain_context: Optional[str] = None,
        allow_context_prior: bool = False,
        allow_numerals: Optional[bool] = None,
    ) -> RealSignPrediction:
        if landmarks_21x3 is None or len(landmarks_21x3) != 21:
            return self._empty_prediction()
        pts = np.asarray(landmarks_21x3, dtype=np.float32)
        norm_pts, _ = normalize_hand_landmarks(pts)
        feat_126 = np.concatenate([np.zeros(63, dtype=np.float32), norm_pts.flatten()])
        return self.predict_vector(
            feat_126,
            confidence_threshold=confidence_threshold,
            apply_smoothing=apply_smoothing,
            domain_context=domain_context,
            allow_context_prior=allow_context_prior,
            allow_numerals=allow_numerals,
        )

    def _empty_prediction(self) -> RealSignPrediction:
        self._ema_probs = None
        probs = {c: 0.0 for c in self.class_names}
        probs["no_sign"] = 1.0
        logits = {c: 0.0 for c in self.class_names}
        return RealSignPrediction(
            letter="Awaiting Sign Input",
            confidence=0.0,
            is_known_sign=False,
            probabilities=probs,
            top_3=[("no_sign", 1.0)],
            raw_class_idx=-1,
            logits=logits,
        )


__all__ = [
    "CLASSES_36",
    "UnifiedStaticMoE",
    "UnifiedStaticMoEClassifier",
    "HOMOGRAPH_LETTER_TO_DIGITS",
    "HOMOGRAPH_DIGIT_TO_LETTERS",
]
