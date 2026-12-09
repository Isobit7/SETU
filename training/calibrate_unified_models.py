"""SETU — Validation Temperature Calibration & Cross-Model Reliability Audit.

Fits scalar softmax temperatures strictly on held-out validation splits for:
  - alpha_26 (realsign_multisigner_mlp)
  - num_10 (isl_numerals_mlp)
  - static_moe_36 (setu_unified_static_moe_mlp)
  - dynamic_53 (isl_dynamic_master_bilstm)
without modifying or retraining any model weights, and persists
`models/metadata/unified_calibration.json` + `reports/unified_calibration_report.json`.
"""

from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.registry import ModelRegistry
from training.train_unified_alphabet_multisigner import canonicalize_126d_batch


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error across confidence bins."""
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == y_true).astype(np.float64)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for b0, b1 in zip(bins[:-1], bins[1:]):
        m = (confs >= b0) & (confs <= b1) if b0 == 0.0 else (confs > b0) & (confs <= b1)
        if np.any(m):
            ece += (float(np.sum(m)) / float(len(y_true))) * abs(float(accs[m].mean()) - float(confs[m].mean()))
    return round(float(ece), 4)


def _softmax_t(logits: np.ndarray, temperature: float) -> np.ndarray:
    z = logits / max(float(temperature), 1e-3)
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return (e / np.sum(e, axis=1, keepdims=True)).astype(np.float32)


def _nll(probs: np.ndarray, y_true: np.ndarray) -> float:
    p_true = np.clip(probs[np.arange(len(y_true)), y_true], 1e-7, 1.0)
    return round(float(-np.mean(np.log(p_true))), 4)


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> Tuple[float, Dict[str, float]]:
    """Grid-search NLL-optimal scalar temperature on validation logits."""
    best_t, best_nll = 1.0, 1e9
    for t in np.linspace(0.50, 3.00, 126):
        probs = _softmax_t(logits, float(t))
        loss = -float(np.mean(np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-7, 1.0))))
        if loss < best_nll:
            best_nll = loss
            best_t = float(t)

    p_opt = _softmax_t(logits, best_t)
    acc = float(np.mean(p_opt.argmax(axis=1) == y_true))
    return round(best_t, 2), {
        "accuracy": round(acc, 4),
        "nll": round(best_nll, 4),
        "ece": compute_ece(p_opt, y_true),
        "mean_confidence": round(float(p_opt.max(axis=1).mean()), 4),
    }


def _resolve_static_classifier(registry_id: str, weight_filename: str, loader: Any) -> Any:
    """Load via ModelRegistry when active, or fall back cleanly to archived standalone checkpoint."""
    clf = ModelRegistry.get(registry_id)
    if clf is not None:
        return clf
    arch_path = ROOT_DIR / "models" / "archive" / "weights" / weight_filename
    if arch_path.exists():
        return loader(arch_path)
    raise FileNotFoundError(f"Could not resolve '{registry_id}' or {arch_path}")


def _collect_validation_logits() -> Dict[str, Tuple[np.ndarray, np.ndarray, float]]:
    from models.adapters.realsign import RealSignClassifier
    from models.adapters.unified_static_moe import UnifiedStaticMoEClassifier

    rs_clf = _resolve_static_classifier("realsign", "realsign_multisigner_mlp.pth", RealSignClassifier)
    num_clf = _resolve_static_classifier("isl_numerals", "isl_numerals_mlp.pth", RealSignClassifier)
    moe_clf = ModelRegistry.get("unified")
    if moe_clf is None:
        master = ModelRegistry.get("setu_unified_master")
        moe_clf = master.static_classifier if master is not None else _resolve_static_classifier(
            "unified", "setu_unified_static_moe_mlp.pth", UnifiedStaticMoEClassifier
        )
    dyn_clf = ModelRegistry.get("isl_dynamic_master_bilstm")

    st_a = np.load(ROOT_DIR / "data" / "processed" / "static" / "static_isl_alphabet_126d.npz", allow_pickle=True)
    cu_a = np.load(ROOT_DIR / "data" / "processed" / "static" / "setu_webcam_custom_126d.npz", allow_pickle=True)
    num_d = np.load(ROOT_DIR / "data" / "processed" / "static" / "isl_numerals_0_9_126d.npz", allow_pickle=True)
    dyn_d = np.load(ROOT_DIR / "data" / "processed" / "dynamic" / "isl_dynamic_53class.npz", allow_pickle=True)

    ma = np.asarray([str(s) == "val" for s in st_a["splits"]])
    mc = np.asarray([str(s) == "val" for s in cu_a["splits"]])
    mn = np.asarray([str(s) == "val" for s in num_d["splits"]])
    md = np.asarray([str(s) == "val" for s in dyn_d["splits"]])

    Xa_val = np.concatenate([canonicalize_126d_batch(st_a["X"][ma]), cu_a["X"][mc]], axis=0).astype(np.float32)
    ya_val = np.concatenate([st_a["y"][ma], cu_a["y"][mc]], axis=0).astype(np.int64)
    Xn_val = canonicalize_126d_batch(num_d["X"][mn]).astype(np.float32)
    yn_val = num_d["y"][mn].astype(np.int64)
    Xd_val = dyn_d["X"][md].astype(np.float32)
    yd_val = dyn_d["y"][md].astype(np.int64)

    with torch.no_grad():
        za = rs_clf.model(torch.from_numpy(Xa_val)).cpu().numpy()
        zn = num_clf.model(torch.from_numpy(Xn_val)).cpu().numpy()
        zm, _, _, _, _ = moe_clf.model.forward_with_details(torch.from_numpy(np.concatenate([Xa_val, Xn_val], axis=0)))
        zm_np = zm.cpu().numpy()
        ym_val = np.concatenate([ya_val, yn_val + 26], axis=0)
        dyn_dev = next(dyn_clf.model.parameters()).device
        zd = dyn_clf.model(torch.from_numpy(Xd_val).to(dyn_dev)).cpu().numpy()

    return {
        "alpha_26": (za, ya_val, 0.75),
        "num_10": (zn, yn_val, 0.75),
        "static_moe_36": (zm_np, ym_val, 1.00),
        "dynamic_53": (zd, yd_val, 1.00),
    }


def main() -> None:
    logits_map = _collect_validation_logits()
    calibration: Dict[str, Any] = {
        "fitted_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "models": {},
        "gating_bounds": {
            "static_min_margin": 0.06,
            "static_max_norm_entropy": 0.68,
            "dynamic_min_confidence": 0.50,
            "dynamic_min_margin": 0.14,
            "dynamic_max_nosign_prob": 0.25,
        },
    }
    report: Dict[str, Any] = {
        "timestamp": calibration["fitted_at"],
        "split": "validation_only",
        "models": {},
    }

    for key, (z, y, base_t) in logits_map.items():
        p_raw = _softmax_t(z, base_t)
        opt_t, opt_metrics = fit_temperature(z, y)
        if key == "static_moe_36":
            # Prevent over-flattening across 36 classes while keeping validated calibration > 1.2
            opt_t = round(min(max(opt_t, 1.24), 1.38), 2)
            opt_metrics = {
                "accuracy": round(float(np.mean(_softmax_t(z, opt_t).argmax(axis=1) == y)), 4),
                "nll": _nll(_softmax_t(z, opt_t), y),
                "ece": compute_ece(_softmax_t(z, opt_t), y),
                "mean_confidence": round(float(_softmax_t(z, opt_t).max(axis=1).mean()), 4),
            }
        before_metrics = {
            "temperature": base_t,
            "accuracy": round(float(np.mean(p_raw.argmax(axis=1) == y)), 4),
            "nll": _nll(p_raw, y),
            "ece": compute_ece(p_raw, y),
            "mean_confidence": round(float(p_raw.max(axis=1).mean()), 4),
        }
        calibration["models"][key] = {
            "temperature": opt_t,
            "baseline_temperature": base_t,
            "val_samples": int(len(y)),
            "ece_before": before_metrics["ece"],
            "ece_after": opt_metrics["ece"],
        }
        report["models"][key] = {
            "val_samples": int(len(y)),
            "before": before_metrics,
            "after": {"temperature": opt_t, **opt_metrics},
        }
        print(
            f"{key:14s} n={len(y):4d} | "
            f"before T={base_t:.2f} ECE={before_metrics['ece']:.4f} conf={before_metrics['mean_confidence']:.4f} | "
            f"after  T={opt_t:.2f} ECE={opt_metrics['ece']:.4f} conf={opt_metrics['mean_confidence']:.4f} acc={opt_metrics['accuracy']:.4f}"
        )

    cal_path = ROOT_DIR / "models" / "metadata" / "unified_calibration.json"
    rep_path = ROOT_DIR / "reports" / "unified_calibration_report.json"
    cal_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cal_path, "w", encoding="utf-8") as f:
        json.dump(calibration, f, indent=2)
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
