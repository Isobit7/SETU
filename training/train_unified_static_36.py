"""SETU — Unified 36-Class Static Sign Language Classifier Training Pipeline (A–Z + 0–9).

Combines all 26 ISL alphabet classes (A–Z) and all 10 ISL numeral classes (0–9) in a single
calibrated 126-D dual-hand coordinate space so static fingerspelling and counting work
seamlessly together without mode switching.
"""

from __future__ import annotations

import datetime
import json
import logging
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from training.train_isl_dualhand_mlp import RealSignMLP
from training.train_unified_alphabet_multisigner import (
    CLASSES_26,
    canonicalize_126d_batch,
    load_canonical_source,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("SETU.UnifiedStatic36")

CLASSES_36 = list(CLASSES_26) + [str(i) for i in range(10)]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES_36)}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _batch_aug(bx: torch.Tensor) -> torch.Tensor:
    bsz = bx.shape[0]
    out = bx.clone()
    both_active = (out[:, :63].abs().sum(dim=1) > 1e-3) & (out[:, 63:].abs().sum(dim=1) > 1e-3)
    swap_mask = (torch.rand(bsz, device=out.device) < 0.20) & both_active
    if swap_mask.any():
        lh = out[swap_mask, :63].view(-1, 21, 3)
        rh = out[swap_mask, 63:].view(-1, 21, 3)
        lh[:, :, 0] *= -1.0
        rh[:, :, 0] *= -1.0
        out[swap_mask] = torch.cat([rh.reshape(-1, 63), lh.reshape(-1, 63)], dim=1)
    mask = (out != 0.0).float()
    scale = 1.0 + (torch.rand(bsz, 1, device=out.device) - 0.5) * 0.14
    noise = torch.randn_like(out) * 0.012
    return (out * scale + noise) * mask


def train_static_36() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    t0 = time.perf_counter()

    setu_d = np.load(ROOT_DIR / "data" / "processed" / "static" / "setu_webcam_custom_126d.npz", allow_pickle=True)
    num_d = np.load(ROOT_DIR / "data" / "processed" / "static" / "isl_numerals_0_9_126d.npz", allow_pickle=True)
    Xn_can = canonicalize_126d_batch(num_d["X"])
    yn_mapped = np.asarray([CLASS_TO_IDX[str(num_d["classes"][int(yi)])] for yi in num_d["y"]], dtype=np.int64)
    sp_num = np.asarray([str(s) for s in num_d["splits"]])

    sources: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        "realsign": load_canonical_source(ROOT_DIR / "data" / "processed" / "static" / "realsign_126d.npz"),
        "static_isl": load_canonical_source(ROOT_DIR / "data" / "processed" / "static" / "static_isl_alphabet_126d.npz"),
        "isl_master": load_canonical_source(ROOT_DIR / "data" / "processed" / "static" / "isl_master_clean_126d.npz"),
        "hf_isl": load_canonical_source(ROOT_DIR / "data" / "processed" / "static" / "hf_isl_alphabet_126d.npz"),
        "setu_custom": (setu_d["X"], setu_d["y"].astype(np.int64), np.asarray([str(s) for s in setu_d["splits"]])),
        "isl_numerals": (Xn_can, yn_mapped, sp_num),
    }

    tr_X, tr_y, va_X, va_y = [], [], [], []
    for name, (X, y, sp) in sources.items():
        tr = sp == "train"
        va = sp == "val"
        rep = 8 if name == "setu_custom" else (3 if name == "isl_numerals" else 1)
        for _ in range(rep):
            tr_X.append(X[tr])
            tr_y.append(y[tr])
        if np.any(va):
            va_X.append(X[va])
            va_y.append(y[va])
        logger.info("Source %-12s: total=%5d | train=%5d | val=%4d | test=%4d", name, len(y), int(np.sum(tr)), int(np.sum(va)), int(np.sum(sp == "test")))

    Xt_gpu = torch.from_numpy(np.concatenate(tr_X, axis=0).astype(np.float32)).to(DEVICE)
    yt_gpu = torch.from_numpy(np.concatenate(tr_y, axis=0).astype(np.int64)).to(DEVICE)
    Xv_gpu = torch.from_numpy(np.concatenate(va_X, axis=0).astype(np.float32)).to(DEVICE)
    yv_gpu = torch.from_numpy(np.concatenate(va_y, axis=0).astype(np.int64)).to(DEVICE)

    hidden1, hidden2, dropout = 256, 128, 0.16
    model = RealSignMLP(input_dim=126, hidden1=hidden1, hidden2=hidden2, num_classes=36, dropout=dropout, use_batchnorm=True).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.04)
    optimizer = optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
    epochs = 100
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val = 0.0
    best_state = None
    bs = 512
    n_tr = len(Xt_gpu)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=DEVICE)
        for s in range(0, n_tr - bs + 1, bs):
            idx = perm[s:s + bs]
            optimizer.zero_grad()
            loss = criterion(model(_batch_aug(Xt_gpu[idx])), yt_gpu[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_acc = float((model(Xv_gpu).argmax(dim=-1) == yv_gpu).float().mean().item())
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 20 == 0 or epoch == epochs:
            logger.info("Epoch %3d/%d | Val Acc=%.2f%% (best=%.2f%%)", epoch, epochs, val_acc * 100, best_val * 100)

    model.load_state_dict(best_state)
    model = model.to("cpu").eval()

    benchmarks: Dict[str, Dict[str, float]] = {}
    all_p, all_y = [], []
    for name, (X, y, sp) in sources.items():
        te = sp == "test"
        if not np.any(te):
            continue
        Xt = torch.from_numpy(X[te].astype(np.float32))
        yt = y[te]
        with torch.no_grad():
            yp = model(Xt).argmax(dim=-1).numpy()
        acc = float(accuracy_score(yt, yp))
        mf1 = float(f1_score(yt, yp, average="macro", zero_division=0))
        benchmarks[name] = {"samples": int(len(yt)), "accuracy": round(acc, 4), "macro_f1": round(mf1, 4)}
        all_p.append(yp)
        all_y.append(yt)
        logger.info("HELD-OUT TEST %-12s (n=%4d): Acc=%.2f%% | Macro-F1=%.4f", name, len(yt), acc * 100, mf1)

    y_all_t = np.concatenate(all_y)
    y_all_p = np.concatenate(all_p)
    comb_acc = float(accuracy_score(y_all_t, y_all_p))
    comb_prec = float(precision_score(y_all_t, y_all_p, average="macro", zero_division=0))
    comb_rec = float(recall_score(y_all_t, y_all_p, average="macro", zero_division=0))
    comb_f1 = float(f1_score(y_all_t, y_all_p, average="macro", zero_division=0))
    logger.info("COMBINED 36-CLASS STATIC TEST (n=%d): Acc=%.2f%% | F1=%.4f (%.1fs)", len(y_all_t), comb_acc * 100, comb_f1, time.perf_counter() - t0)

    ckpt = {
        "model_state_dict": best_state,
        "input_dim": 126,
        "num_classes": 36,
        "classes": CLASSES_36,
        "test_accuracy": round(comb_acc, 4),
        "macro_precision": round(comb_prec, 4),
        "macro_recall": round(comb_rec, 4),
        "macro_f1": round(comb_f1, 4),
        "benchmarks": benchmarks,
        "architecture": {
            "input_dim": 126,
            "hidden1": hidden1,
            "hidden2": hidden2,
            "num_classes": 36,
            "use_batchnorm": True,
            "dropout": dropout,
        },
        "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": str(DEVICE),
    }

    ckpt_path = ROOT_DIR / "models" / "weights" / "realsign_static_36class_mlp.pth"
    torch.save(ckpt, str(ckpt_path))
    logger.info("Saved checkpoint: %s", ckpt_path)

    onnx_out = ROOT_DIR / "models" / "weights" / "realsign_static_36class.onnx"
    fe_onnx = ROOT_DIR / "frontend" / "public" / "models" / "realsign_static_36class.onnx"
    dummy = torch.randn(1, 126, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_out),
        input_names=["features_126d"],
        output_names=["logits"],
        dynamic_axes={"features_126d": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=14,
    )
    onnx.checker.check_model(onnx.load(str(onnx_out)))
    fe_onnx.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(onnx_out, fe_onnx)

    sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
    probe = Xv_gpu[:200].cpu().numpy()
    with torch.no_grad():
        pt_logits = model(torch.from_numpy(probe)).numpy()
    ort_logits = sess.run(None, {"features_126d": probe})[0]
    max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    sz_kb = onnx_out.stat().st_size / 1024.0
    logger.info("Exported ONNX %.1f KB | max_diff=%.2e | parity=%.4f", sz_kb, max_diff, float(np.mean(pt_logits.argmax(1) == ort_logits.argmax(1))))

    report = {
        "model_name": "SETU Unified 36-Class Static ISL MLP (A–Z + 0–9)",
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "combined_test_accuracy": round(comb_acc, 4),
        "combined_macro_f1": round(comb_f1, 4),
        "onnx_size_kb": round(sz_kb, 2),
        "onnx_max_logit_diff": max_diff,
        "benchmarks": benchmarks,
        "classes": CLASSES_36,
        "architecture": ckpt["architecture"],
    }
    with open(ROOT_DIR / "reports" / "static_isl_36class_evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    train_static_36()
