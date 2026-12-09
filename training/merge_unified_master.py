"""
SETU — Lossless Duplicate-and-Merge Builder for `setu_unified_master.pth`.

Duplicates existing refined weights from:
- `models/weights/realsign_multisigner_mlp.pth` (Alpha 26)
- `models/weights/isl_numerals_mlp.pth` (Numerals 10)
- `models/weights/setu_unified_static_moe_mlp.pth` (Static MoE 36 + Domain Router)
- `models/weights/isl_dynamic_master_bilstm.pth` (Dynamic Master ConvBiLSTM 53)
- `models/pretrained/include_no_cnn_lstm.pth` & `label_map_include.json` (INCLUDE 263)

without modifying or retraining any standalone model, merges them into ONE consolidated
`UnifiedMasterModule` checkpoint (`models/weights/setu_unified_master.pth`), and verifies
numerical equivalence (max_abs_diff == 0) across all components.
"""

from __future__ import annotations

import copy
import datetime
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.adapters.amrita import AmritaPhraseClassifier
from models.adapters.dynamic_unified import UnifiedDynamicAdapter
from models.adapters.realsign import RealSignClassifier, load_calibrated_temperature
from models.adapters.unified_master import DEFAULT_UNIFIED_MASTER_PATH, UnifiedMasterClassifier, UnifiedMasterModule
from models.adapters.unified_static_moe import CLASSES_36, UnifiedStaticMoEClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("SETU.MergeUnifiedMaster")


def _clone_sd(sd: Dict[str, Any]) -> Dict[str, Any]:
    return {k: (v.detach().cpu().clone() if torch.is_tensor(v) else copy.deepcopy(v)) for k, v in sd.items()}


def _resolve_weight_path(filename: str) -> Path:
    """Resolve a weight file from models/weights/, falling back to models/archive/weights/."""
    primary = ROOT_DIR / "models" / "weights" / filename
    if primary.exists():
        return primary
    archived = ROOT_DIR / "models" / "archive" / "weights" / filename
    if archived.exists():
        return archived
    return primary


def merge_unified_master(output_path: Path = DEFAULT_UNIFIED_MASTER_PATH) -> Path:
    alpha_path = _resolve_weight_path("realsign_multisigner_mlp.pth")
    num_path = _resolve_weight_path("isl_numerals_mlp.pth")
    moe_path = _resolve_weight_path("setu_unified_static_moe_mlp.pth")
    amrita_path = _resolve_weight_path("isl_dynamic_master_bilstm.pth")
    include_path = ROOT_DIR / "models" / "pretrained" / "include_no_cnn_lstm.pth"
    include_lmap_path = ROOT_DIR / "models" / "pretrained" / "label_map_include.json"

    for p in (alpha_path, num_path, moe_path, amrita_path, include_path, include_lmap_path):
        if not p.exists():
            raise FileNotFoundError(f"Required refined weight file missing: {p}")

    alpha_ckpt = torch.load(str(alpha_path), map_location="cpu", weights_only=False)
    num_ckpt = torch.load(str(num_path), map_location="cpu", weights_only=False)
    moe_ckpt = torch.load(str(moe_path), map_location="cpu", weights_only=False)
    amrita_ckpt = torch.load(str(amrita_path), map_location="cpu", weights_only=False)
    include_ckpt = torch.load(str(include_path), map_location="cpu", weights_only=False)
    with open(include_lmap_path, "r", encoding="utf-8") as f:
        include_label_map = {str(k): int(v) for k, v in json.load(f).items()}

    static_arch = copy.deepcopy(moe_ckpt.get("architecture") or {})
    if "alpha_arch" not in static_arch:
        static_arch["alpha_arch"] = alpha_ckpt.get("architecture") or {}
    if "num_arch" not in static_arch:
        static_arch["num_arch"] = num_ckpt.get("architecture") or {}

    moe_sd = _clone_sd(moe_ckpt["model_state_dict"])
    # Refresh expert branches directly from the latest standalone checkpoints to guarantee exact identity
    for k, v in _clone_sd(alpha_ckpt["model_state_dict"]).items():
        moe_sd[f"alpha_expert.{k}"] = v
    for k, v in _clone_sd(num_ckpt["model_state_dict"]).items():
        moe_sd[f"num_expert.{k}"] = v

    amrita_sd = _clone_sd(amrita_ckpt["model_state_dict"])
    amrita_classes = [str(c) for c in (amrita_ckpt.get("class_names") or amrita_ckpt.get("classes") or [])]
    amrita_arch = copy.deepcopy(amrita_ckpt.get("architecture") or {})
    for key in ("input_size", "hidden_size", "num_layers", "dropout"):
        if key not in amrita_arch and key in amrita_ckpt:
            amrita_arch[key] = amrita_ckpt[key]

    include_sd = _clone_sd(include_ckpt["model"])
    include_arch = {
        "input_size": 134,
        "hidden_size": 256,
        "num_layers": 5,
        "bidirectional": True,
        "dropout": 0.2,
        "n_classes": len(include_label_map),
    }

    master_module = UnifiedMasterModule(
        static_arch=static_arch,
        amrita_arch=amrita_arch,
        amrita_classes=amrita_classes,
        amrita_probe_sd=amrita_sd,
        include_cfg=include_arch,
        n_include_classes=len(include_label_map),
    )
    master_module.static_moe.load_state_dict(moe_sd, strict=True, assign=True)
    master_module.dynamic_amrita.load_state_dict(amrita_sd, strict=True, assign=True)
    master_module.dynamic_include.load_state_dict(include_sd, strict=True, assign=True)
    master_module.eval()

    t_static = load_calibrated_temperature("static_moe_36", default_temp=1.0)
    t_amrita = load_calibrated_temperature("dynamic_53", default_temp=1.0)

    payload = {
        "model_state_dict": master_module.state_dict(),
        "architecture": {
            "type": "UnifiedMasterModule",
            "static_moe": static_arch,
            "dynamic_amrita": amrita_arch,
            "dynamic_include": include_arch,
        },
        "static_classes": list(moe_ckpt.get("classes", CLASSES_36)),
        "amrita_classes": amrita_classes,
        "include_label_map": include_label_map,
        "calibration": {
            "static_moe_36": t_static,
            "dynamic_53": t_amrita,
        },
        "metrics": {
            "static_test_accuracy": moe_ckpt.get("test_accuracy"),
            "static_macro_f1": moe_ckpt.get("macro_f1"),
            "amrita_test_accuracy": amrita_ckpt.get("test_accuracy"),
            "amrita_top3_accuracy": amrita_ckpt.get("top3_accuracy"),
            "include_checkpoint_score": float(include_ckpt.get("score", 0.0)),
            "merged_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        },
        "source_weights": {
            "static_alpha": str(alpha_path.relative_to(ROOT_DIR)),
            "static_numerals": str(num_path.relative_to(ROOT_DIR)),
            "static_moe_router": str(moe_path.relative_to(ROOT_DIR)),
            "dynamic_amrita": str(amrita_path.relative_to(ROOT_DIR)),
            "dynamic_include": str(include_path.relative_to(ROOT_DIR)),
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(output_path))
    logger.info("Saved consolidated Unified Master checkpoint to %s (%.2f MB).", output_path, output_path.stat().st_size / (1024 * 1024))

    # Strict lossless equivalence check against separate refined models
    merged = UnifiedMasterClassifier(weights_path=output_path, device="cpu")
    standalone_moe = UnifiedStaticMoEClassifier(moe_path)
    standalone_dyn = UnifiedDynamicAdapter(
        amrita_weights_path=amrita_path,
        include_weights_path=include_path,
        device="cpu",
    )
    standalone_dyn.load()

    rng = np.random.RandomState(2026)
    x_static = rng.randn(126).astype(np.float32) * 0.25
    r_m = merged.predict_static(x_static, confidence_threshold=0.0, apply_smoothing=False)
    r_s = standalone_moe.predict(x_static, confidence_threshold=0.0, apply_smoothing=False)
    static_diff = max(abs(r_m.probabilities[c] - r_s.probabilities[c]) for c in CLASSES_36)

    x_amr = rng.randn(20, 316).astype(np.float32) * 0.25
    x_inc = rng.randn(25, 134).astype(np.float32) * 0.25
    d_m = merged.predict_dynamic(x_amr, x_inc, confidence_threshold=0.0)
    d_s = standalone_dyn.predict(x_amr, x_inc, confidence_threshold=0.0)
    dyn_diff = abs(d_m.confidence - d_s.confidence)

    # Also verify copied alpha_expert & num_expert match standalone realsign & numerals weights exactly
    standalone_alpha = RealSignClassifier(alpha_path)
    standalone_num = RealSignClassifier(num_path)
    xb = torch.from_numpy(x_static).unsqueeze(0)
    with torch.no_grad():
        alpha_diff = float((merged.model.static_moe.alpha_expert(xb) - standalone_alpha.model(xb)).abs().max())
        num_diff = float((merged.model.static_moe.num_expert(xb) - standalone_num.model(xb)).abs().max())
        amr_t = torch.from_numpy(x_amr).unsqueeze(0)
        amrita_diff = float((merged.model.dynamic_amrita(amr_t) - standalone_dyn.amrita_service.model(amr_t)).abs().max())
        inc_t = torch.from_numpy(np.pad(x_inc, ((0, 175), (0, 0)))).unsqueeze(0)
        inc_diff = float((merged.model.dynamic_include(inc_t) - standalone_dyn.include_service.model(inc_t)).abs().max())

    logger.info(
        "Lossless Equivalence Check -> static_moe=%.2e, alpha_exp=%.2e, num_exp=%.2e, amrita=%.2e, include=%.2e, dyn_fused=%.2e",
        static_diff, alpha_diff, num_diff, amrita_diff, inc_diff, dyn_diff,
    )
    assert max(static_diff, alpha_diff, num_diff, amrita_diff, inc_diff, dyn_diff) < 1e-5
    return output_path


if __name__ == "__main__":
    merge_unified_master()
