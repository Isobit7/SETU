"""SETU — Unified Multi-Signer 26-Class Static Alphabet Training Pipeline

Combines canonical 126-D features from all verified real sources while strictly
preserving existing train/val/test split boundaries and video-level holdout for
user webcam recordings (`data/raw/static/setu_webcam_az/`):
1. `realsign_dualhand_126d.npz`
2. `static_isl_alphabet_126d.npz`
3. `isl_master_clean_126d.npz` (re-canonicalized single-hand LH -> mirrored RH)
4. `hf_isl_dualhand_26class.npz` (re-canonicalized single-hand LH -> mirrored RH)
5. `data/raw/static/setu_webcam_az/` (extracted via dedicated HandLandmarker, video-level split)
"""

from __future__ import annotations

import datetime
import json
import logging
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.services.vision.landmarks import HandLandmarkerWrapper
from backend.app.websocket.ws_frame import serialize_landmarks
from training.features.geometry import extract_dual_hand_126d
from training.train_isl_dualhand_mlp import RealSignMLP

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("SETU.UnifiedAlphabet")

CLASSES_26 = [chr(ord("A") + i) for i in range(26)]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES_26)}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def canonicalize_126d_batch(X: np.ndarray) -> np.ndarray:
    """Move any pure left-hand sample [0:63] with empty RH [63:126] into sagittal-mirrored [63:126]."""
    out = np.array(X, dtype=np.float32, copy=True)
    lh_norm = np.linalg.norm(out[:, :63], axis=1)
    rh_norm = np.linalg.norm(out[:, 63:], axis=1)
    lh_only = (lh_norm > 1e-3) & (rh_norm <= 1e-3)
    if np.any(lh_only):
        pts = out[lh_only, :63].reshape(-1, 21, 3)
        pts[:, :, 0] *= -1.0
        out[lh_only, 63:] = pts.reshape(-1, 63)
        out[lh_only, :63] = 0.0
    return out


def _extract_hands_from_detection(res) -> Tuple[List[Dict[str, float]], List[Dict[str, float]]]:
    left_hand: List[Dict[str, float]] = []
    right_hand: List[Dict[str, float]] = []
    if res is None or not getattr(res, "hand_landmarks", None):
        return left_hand, right_hand
    detected: List[Tuple[str, List[Dict[str, float]]]] = []
    for i, h_lm in enumerate(res.hand_landmarks[:2]):
        lbl = "right"
        if hasattr(res, "handedness") and i < len(res.handedness) and res.handedness[i]:
            lbl = getattr(res.handedness[i][0], "category_name", "right").lower()
        s_lm = serialize_landmarks(h_lm)
        if s_lm:
            detected.append((lbl, s_lm))
    if len(detected) == 2 and detected[0][0] == detected[1][0]:
        detected.sort(key=lambda item: float(item[1][0].get("x", 0.5)))
        return detected[1][1], detected[0][1]
    for lbl, s_lm in detected:
        if lbl == "left" and not left_hand:
            left_hand = s_lm
        elif not right_hand:
            right_hand = s_lm
        elif not left_hand:
            left_hand = s_lm
    return left_hand, right_hand


def extract_or_load_setu_custom(cache_npz: Path, force_refresh: bool = False) -> Dict[str, np.ndarray]:
    if cache_npz.exists() and not force_refresh:
        d = np.load(cache_npz, allow_pickle=True)
        return {k: d[k] for k in d.files}

    custom_root = ROOT_DIR / "data" / "raw" / "static" / "setu_webcam_az"
    hl = HandLandmarkerWrapper(smooth_landmarks=False, min_detection_confidence=0.30)
    hl.initialize()

    Xs, ys, splits = [], [], []
    rng = np.random.RandomState(42)

    for ldir in sorted(custom_root.iterdir()):
        if not ldir.is_dir():
            continue
        lbl = ldir.name.upper()
        if lbl not in CLASS_TO_IDX:
            continue
        c_idx = CLASS_TO_IDX[lbl]
        media_files = sorted(
            p for p in ldir.iterdir()
            if p.is_file() and p.suffix.lower() in (".mp4", ".avi", ".mov", ".jpg", ".jpeg", ".png")
        )
        if not media_files:
            continue
        perm = rng.permutation(len(media_files))
        media_files = [media_files[i] for i in perm]
        n = len(media_files)
        # Strict clip/image-level split: >=1 test, >=1 val if n>=4
        n_test = max(1, int(round(0.16 * n))) if n >= 3 else 0
        n_val = max(1, int(round(0.16 * n))) if n >= 4 else 0
        split_tags = ["test"] * n_test + ["val"] * n_val + ["train"] * max(0, n - n_test - n_val)

        for media_p, sp in zip(media_files, split_tags):
            frames_to_eval: List[np.ndarray] = []
            if media_p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                img = cv2.imread(str(media_p))
                if img is not None:
                    frames_to_eval.append(img)
            else:
                cap = cv2.VideoCapture(str(media_p))
                nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if nf > 2:
                    sample_frames = np.linspace(max(0, int(nf * 0.15)), min(nf - 1, int(nf * 0.88)), 10, dtype=int)
                    for fi in sample_frames:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
                        ok, frame = cap.read()
                        if ok and frame is not None:
                            frames_to_eval.append(frame)
                cap.release()

            for frame in frames_to_eval:
                for img_var in (frame, cv2.flip(frame, 1)) if sp == "train" else (frame,):
                    res = hl.detect(img_var)
                    lh, rh = _extract_hands_from_detection(res)
                    if not lh and not rh:
                        continue
                    vec = extract_dual_hand_126d(lh or None, rh or None)
                    if float(np.linalg.norm(vec)) > 1e-3 and np.all(np.isfinite(vec)):
                        Xs.append(vec)
                        ys.append(c_idx)
                        splits.append(sp)

    hl.close()
    payload = {
        "X": np.asarray(Xs, dtype=np.float32),
        "y": np.asarray(ys, dtype=np.int64),
        "splits": np.asarray(splits),
        "classes": np.asarray(CLASSES_26),
    }
    cache_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_npz, **payload)
    logger.info("Extracted setu_custom file-split corpus: %s splits=%s", payload["X"].shape, dict(zip(*np.unique(splits, return_counts=True))))
    return payload


class AlphabetAugDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, augment: bool = False) -> None:
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))
        self.augment = augment

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.X[idx].clone()
        if self.augment:
            r = torch.rand(1).item()
            if r < 0.20:
                # Mirror whole-frame left<->right hands and negate X for mirror/webcam parity
                lh = x[:63].clone()
                rh = x[63:].clone()
                if lh.abs().sum() > 1e-3 and rh.abs().sum() > 1e-3:
                    pts_l = lh.view(21, 3)
                    pts_r = rh.view(21, 3)
                    pts_l[:, 0] *= -1.0
                    pts_r[:, 0] *= -1.0
                    x = torch.cat([pts_r.flatten(), pts_l.flatten()], dim=0)
            # Small scale/noise perturbation on non-zero hand slots
            mask = (x != 0.0).float()
            scale = 1.0 + (torch.rand(1).item() - 0.5) * 0.14
            noise = torch.randn_like(x) * 0.012
            x = (x * scale + noise) * mask
        return x, self.y[idx]


def load_canonical_source(npz_path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(npz_path, allow_pickle=True)
    X = canonicalize_126d_batch(d["X"])
    cls = [str(c).upper() for c in d["classes"]]
    y_raw = d["y"]
    if cls != CLASSES_26:
        y = np.asarray([CLASS_TO_IDX[cls[int(yi)]] for yi in y_raw], dtype=np.int64)
    else:
        y = np.asarray(y_raw, dtype=np.int64)
    splits = np.asarray([str(s) for s in d["splits"]]) if "splits" in d else np.asarray(["train"] * len(y))
    return X, y, splits


def train_unified() -> None:
    setu_cache = ROOT_DIR / "data" / "processed" / "static" / "setu_webcam_custom_126d.npz"
    setu_data = extract_or_load_setu_custom(setu_cache, force_refresh=True)

    sources = {
        "realsign": load_canonical_source(ROOT_DIR / "data" / "processed" / "static" / "realsign_126d.npz"),
        "static_isl": load_canonical_source(ROOT_DIR / "data" / "processed" / "static" / "static_isl_alphabet_126d.npz"),
        "isl_master": load_canonical_source(ROOT_DIR / "data" / "processed" / "static" / "isl_master_clean_126d.npz"),
        "hf_isl": load_canonical_source(ROOT_DIR / "data" / "processed" / "static" / "hf_isl_alphabet_126d.npz"),
        "setu_custom": (setu_data["X"], setu_data["y"], np.asarray([str(s) for s in setu_data["splits"]])),
    }

    # Upsample real user webcam samples (`setu_custom` train split) 10x so laptop webcam geometry is well-represented
    train_X_list, train_y_list, val_X_list, val_y_list = [], [], [], []
    for name, (X, y, sp) in sources.items():
        tr = sp == "train"
        va = sp == "val"
        rep = 10 if name == "setu_custom" else 1
        for _ in range(rep):
            train_X_list.append(X[tr])
            train_y_list.append(y[tr])
        if np.any(va):
            val_X_list.append(X[va])
            val_y_list.append(y[va])
        logger.info("Source %-12s: total=%5d | train=%5d | val=%4d | test=%4d", name, len(y), int(np.sum(tr)), int(np.sum(va)), int(np.sum(sp == "test")))

    X_train = np.concatenate(train_X_list, axis=0)
    y_train = np.concatenate(train_y_list, axis=0)
    X_val = np.concatenate(val_X_list, axis=0)
    y_val = np.concatenate(val_y_list, axis=0)

    train_loader = DataLoader(AlphabetAugDataset(X_train, y_train, augment=True), batch_size=256, shuffle=True, drop_last=True)
    val_loader = DataLoader(AlphabetAugDataset(X_val, y_val, augment=False), batch_size=512, shuffle=False)

    hidden1, hidden2, dropout = 256, 128, 0.16
    model = RealSignMLP(input_dim=126, hidden1=hidden1, hidden2=hidden2, num_classes=26, dropout=dropout, use_batchnorm=True).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.04)
    optimizer = optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)
    epochs = 90
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_acc = 0.0
    best_state = None
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            optimizer.step()
        scheduler.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                preds = model(bx).argmax(dim=1)
                correct += (preds == by).sum().item()
                total += len(by)
        val_acc = correct / max(1, total)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 15 == 0 or epoch == epochs:
            logger.info("Epoch %2d/%d | Val Acc=%.2f%% (best=%.2f%%)", epoch, epochs, val_acc * 100, best_val_acc * 100)

    model.load_state_dict(best_state)
    model = model.to("cpu").eval()

    # Evaluate across ALL held-out test splits!
    benchmarks: Dict[str, Dict[str, float]] = {}
    all_preds, all_targs = [], []
    for name, (X, y, sp) in sources.items():
        te = sp == "test"
        if not np.any(te):
            continue
        Xt = torch.from_numpy(X[te].astype(np.float32))
        yt = y[te]
        with torch.no_grad():
            yp = model(Xt).argmax(dim=1).numpy()
        acc = float(accuracy_score(yt, yp))
        mf1 = float(f1_score(yt, yp, average="macro", zero_division=0))
        benchmarks[name] = {"samples": int(len(yt)), "accuracy": round(acc, 4), "macro_f1": round(mf1, 4)}
        all_preds.append(yp)
        all_targs.append(yt)
        logger.info("HELD-OUT TEST %-12s (n=%4d): Acc=%.2f%% | Macro-F1=%.4f", name, len(yt), acc * 100, mf1)

    y_all_t = np.concatenate(all_targs)
    y_all_p = np.concatenate(all_preds)
    comb_acc = float(accuracy_score(y_all_t, y_all_p))
    comb_prec = float(precision_score(y_all_t, y_all_p, average="macro", zero_division=0))
    comb_rec = float(recall_score(y_all_t, y_all_p, average="macro", zero_division=0))
    comb_f1 = float(f1_score(y_all_t, y_all_p, average="macro", zero_division=0))
    logger.info("COMBINED UNIFIED HELD-OUT TEST (n=%d): Acc=%.2f%% | F1=%.4f (%.1fs)", len(y_all_t), comb_acc * 100, comb_f1, time.perf_counter() - t0)

    ckpt = {
        "model_state_dict": best_state,
        "input_dim": 126,
        "num_classes": 26,
        "classes": CLASSES_26,
        "test_accuracy": round(comb_acc, 4),
        "macro_precision": round(comb_prec, 4),
        "macro_recall": round(comb_rec, 4),
        "macro_f1": round(comb_f1, 4),
        "benchmarks": benchmarks,
        "architecture": {
            "input_dim": 126,
            "hidden1": hidden1,
            "hidden2": hidden2,
            "num_classes": 26,
            "use_batchnorm": True,
            "dropout": dropout,
        },
        "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": str(DEVICE),
    }

    for pth in [
        ROOT_DIR / "models" / "weights" / "realsign_multisigner_mlp.pth",
        ROOT_DIR / "models" / "weights" / "realsign_26class_mlp.pth",
    ]:
        torch.save(ckpt, str(pth))
        logger.info("Saved checkpoint: %s", pth)

    onnx_out = ROOT_DIR / "models" / "weights" / "realsign_multisigner.onnx"
    fe_onnx = ROOT_DIR / "frontend" / "public" / "models" / "realsign_multisigner.onnx"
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
    shutil.copy2(onnx_out, fe_onnx)

    # Verify ONNX numerical parity & file size < 200KB
    sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
    probe = X_val[:200].astype(np.float32)
    with torch.no_grad():
        pt_logits = model(torch.from_numpy(probe)).numpy()
    ort_logits = sess.run(None, {"features_126d": probe})[0]
    max_diff = float(np.max(np.abs(pt_logits - ort_logits)))
    sz_kb = onnx_out.stat().st_size / 1024.0
    logger.info("Exported ONNX %.1f KB | max_diff=%.2e | parity=%.4f", sz_kb, max_diff, float(np.mean(pt_logits.argmax(1) == ort_logits.argmax(1))))

    report = {
        "model_name": "SETU Unified Multi-Signer 26-Class ISL Alphabet MLP",
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "combined_test_accuracy": round(comb_acc, 4),
        "combined_macro_f1": round(comb_f1, 4),
        "onnx_size_kb": round(sz_kb, 2),
        "onnx_max_logit_diff": max_diff,
        "benchmarks": benchmarks,
        "architecture": ckpt["architecture"],
    }
    with open(ROOT_DIR / "reports" / "static_isl_alphabet_evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    train_unified()
