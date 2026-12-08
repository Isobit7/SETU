"""
SETU — Consolidated Unified Master Model (Merged Static A-Z, Numerals 0-9, and Dynamic 287).

Encapsulates duplicated, unmodified refined weights from:
- Alphabet 26-class MLP + Numerals 10-class MLP + Domain Router (UnifiedStaticMoE, 36 classes)
- Dynamic Master 53-class ConvBiLSTM (AmritaTemporalConvBiLSTM)
- Dynamic Vocabulary 263-class LSTM (INCLUDELstmModel)

into a single consolidated nn.Module and checkpoint (`setu_unified_master.pth`), keeping all
separate standalone model checkpoints untouched and independently selectable.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from models.adapters.amrita import AmritaPhraseClassifier, build_amrita_module
from models.adapters.dynamic_unified import UnifiedDynamicAdapter, UnifiedDynamicResult
from models.adapters.include import INCLUDEInferenceService, INCLUDELstmConfig, INCLUDELstmModel
from models.adapters.realsign import RealSignPrediction, load_calibrated_temperature
from models.adapters.unified_static_moe import CLASSES_36, UnifiedStaticMoE, UnifiedStaticMoEClassifier

logger = logging.getLogger("setu.models.unified_master")

DEFAULT_UNIFIED_MASTER_PATH = Path("models/weights/setu_unified_master.pth")


class UnifiedMasterModule(nn.Module):
    """Single nn.Module holding merged static (A-Z, 0-9) and dynamic (Amrita 53 + INCLUDE 263) weights."""

    def __init__(
        self,
        static_arch: Dict[str, Any],
        amrita_arch: Dict[str, Any],
        amrita_classes: List[str],
        amrita_probe_sd: Optional[Dict[str, Any]] = None,
        include_cfg: Optional[Dict[str, Any]] = None,
        n_include_classes: int = 263,
    ) -> None:
        super().__init__()
        self.static_moe = UnifiedStaticMoE(
            alpha_arch=static_arch.get("alpha_arch"),
            num_arch=static_arch.get("num_arch"),
            router_hidden1=int(static_arch.get("router_hidden1", 128)),
            router_hidden2=int(static_arch.get("router_hidden2", 64)),
            dropout=float(static_arch.get("dropout", 0.18)),
            use_joint_head=bool(static_arch.get("use_joint_head", False)),
            joint_hidden1=int(static_arch.get("joint_hidden1", 384)),
            joint_hidden2=int(static_arch.get("joint_hidden2", 192)),
            joint_dropout=float(static_arch.get("joint_dropout", 0.18)),
            use_static_gate=bool(static_arch.get("use_static_gate", False)),
        )
        self.dynamic_amrita = build_amrita_module(
            amrita_arch,
            amrita_probe_sd or {},
            num_classes=len(amrita_classes),
        )
        inc_cfg = include_cfg or {}
        self.dynamic_include = INCLUDELstmModel(
            INCLUDELstmConfig(
                input_size=int(inc_cfg.get("input_size", 134)),
                hidden_size=int(inc_cfg.get("hidden_size", 256)),
                num_layers=int(inc_cfg.get("num_layers", 5)),
                batch_first=True,
                bidirectional=bool(inc_cfg.get("bidirectional", True)),
                dropout=float(inc_cfg.get("dropout", 0.2)),
            ),
            n_classes=int(n_include_classes),
        )

    def forward(
        self,
        x_static_126d: Optional[torch.Tensor] = None,
        x_amrita_316d: Optional[torch.Tensor] = None,
        x_include_134d: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Run selected static and/or dynamic sub-networks inside the unified module."""
        outputs: Dict[str, torch.Tensor] = {}
        if x_static_126d is not None:
            logits_36, gate_probs, _, _, _ = self.static_moe.forward_with_details(x_static_126d)
            outputs["logits_static_36"] = logits_36
            outputs["gate_probs_static"] = gate_probs
        if x_amrita_316d is not None:
            outputs["logits_dynamic_amrita"] = self.dynamic_amrita(x_amrita_316d)
        if x_include_134d is not None:
            outputs["logits_dynamic_include"] = self.dynamic_include(x_include_134d)
        return outputs


class UnifiedMasterClassifier:
    """High-level runtime adapter backed exclusively by the merged `setu_unified_master.pth` checkpoint."""

    def __init__(
        self,
        weights_path: Path | str = DEFAULT_UNIFIED_MASTER_PATH,
        device: Optional[str] = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Unified Master checkpoint not found at {self.weights_path.resolve()}")

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(str(self.weights_path), map_location="cpu", weights_only=False)

        arch = ckpt.get("architecture") or {}
        static_arch = arch.get("static_moe") or {}
        amrita_arch = arch.get("dynamic_amrita") or {}
        include_arch = arch.get("dynamic_include") or {}

        static_classes = [str(c) for c in ckpt.get("static_classes", CLASSES_36)]
        amrita_classes = [str(c) for c in ckpt.get("amrita_classes", [])]
        include_label_map = {str(k): int(v) for k, v in (ckpt.get("include_label_map") or {}).items()}
        state_dict = ckpt["model_state_dict"]
        amrita_probe = {
            k[len("dynamic_amrita."):]: v
            for k, v in state_dict.items()
            if k.startswith("dynamic_amrita.")
        }

        self.model = UnifiedMasterModule(
            static_arch=static_arch,
            amrita_arch=amrita_arch,
            amrita_classes=amrita_classes,
            amrita_probe_sd=amrita_probe,
            include_cfg=include_arch,
            n_include_classes=len(include_label_map) or int(include_arch.get("n_classes", 263)),
        )
        self.model.load_state_dict(state_dict, strict=True, assign=True)
        self.model.eval()

        cal_meta = ckpt.get("calibration") or {}
        metrics = ckpt.get("metrics") or {}
        t_static = float(cal_meta.get("static_moe_36", load_calibrated_temperature("static_moe_36", 1.0)))
        t_amrita = float(cal_meta.get("dynamic_53", load_calibrated_temperature("dynamic_53", 1.0)))

        # Expose cohesive domain views over the merged module without reading standalone files
        self.static_classifier = UnifiedStaticMoEClassifier.from_module(
            model=self.model.static_moe,
            weights_path=self.weights_path,
            classes=static_classes,
            calibration_temperature=t_static,
            test_accuracy=metrics.get("static_test_accuracy"),
            macro_f1=metrics.get("static_macro_f1"),
        )
        amrita_service = AmritaPhraseClassifier.from_module(
            model=self.model.dynamic_amrita,
            class_names=amrita_classes,
            weights_path=self.weights_path,
            calibration_temperature=t_amrita,
            test_accuracy=metrics.get("amrita_test_accuracy"),
            top3_accuracy=metrics.get("amrita_top3_accuracy"),
        )
        include_service = INCLUDEInferenceService.from_module(
            model=self.model.dynamic_include,
            label_map=include_label_map,
            checkpoint_path=self.weights_path,
            checkpoint_score=metrics.get("include_checkpoint_score"),
        )
        self.dynamic_adapter = UnifiedDynamicAdapter.from_loaded(
            amrita_service=amrita_service,
            include_service=include_service,
            device=str(self.device),
        )
        self.class_names = list(self.static_classifier.class_names) + list(self.dynamic_adapter.classes)
        self.num_classes = len(self.class_names)
        self.input_dim = 316

        logger.info(
            "UnifiedMasterClassifier loaded single merged checkpoint %s (Static=%d, Dynamic=%d, Device=%s).",
            self.weights_path,
            self.static_classifier.num_classes,
            self.dynamic_adapter.num_classes,
            self.device,
        )

    def reset_smoothing(self) -> None:
        self.static_classifier.reset_smoothing()

    def predict_static(self, *args: Any, **kwargs: Any) -> RealSignPrediction:
        return self.static_classifier.predict(*args, **kwargs)

    def predict_dynamic(self, *args: Any, **kwargs: Any) -> UnifiedDynamicResult:
        return self.dynamic_adapter.predict(*args, **kwargs)

    def predict(self, *args: Any, **kwargs: Any) -> RealSignPrediction:
        return self.static_classifier.predict(*args, **kwargs)
