"""SETU — Retrain Dynamic ConvBiLSTM with Static A–Z & 0–9 Hard-Negative No-Sign Rejection.

Augments `isl_dynamic_master_53class.npz` strictly within train/val/test boundaries using
real stationary and micro-tremor holds from all 26 ISL alphabet signs (A–Z) and all 10
numerals (0–9) labeled as `no_sign`, so held static letters/numbers never falsely fire dynamic signs.
"""

from __future__ import annotations

import datetime
import json
import logging
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.adapters.amrita import AmritaHybridDynamicNet
from training.build_unified_dynamic_dataset import resample_to_20x316
from training.features.extractor import FeatureExtractor158
from training.train_unified_dynamic_bilstm import (
    AMRITA_COMPAT_PATH,
    MASTER_MODEL_PATH,
    PROCESSED_NPZ,
    REPORT_SAVE_PATH,
    SequenceAugmenter,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("SETU.RetrainDecollidedDynamic")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _vec126_to_158(vec126: np.ndarray) -> np.ndarray:
    lh_mir = vec126[0:63].reshape(21, 3).copy()
    rh = vec126[63:126].reshape(21, 3).copy()
    has_lh = float(np.linalg.norm(lh_mir)) > 1e-3
    has_rh = float(np.linalg.norm(rh)) > 1e-3
    if has_lh:
        lh_unmir = lh_mir.copy()
        lh_unmir[:, 0] = -lh_unmir[:, 0]
    else:
        lh_unmir = None
    return FeatureExtractor158.extract_from_hands(
        right_hand=rh if has_rh else None,
        left_hand=lh_unmir,
    )


def _load_split_pose_pool(split_name: str, samples_per_class: int, rng: np.random.Generator) -> List[np.ndarray]:
    """Load real 158-D A-Z and 0-9 static poses strictly from the requested split."""
    rs_d = np.load(ROOT_DIR / "data" / "processed" / "static" / "realsign_126d.npz", allow_pickle=True)
    num_d = np.load(ROOT_DIR / "data" / "processed" / "static" / "isl_numerals_0_9_126d.npz", allow_pickle=True)
    poses_158: List[np.ndarray] = []

    def _sample_from_npz(X: np.ndarray, y: np.ndarray, sp: np.ndarray, target_sp: str, per_cls: int) -> None:
        mask = np.asarray([str(s) == target_sp for s in sp])
        if not np.any(mask):
            return
        Xs, ys = X[mask], y[mask]
        for c_id in np.unique(ys):
            c_idx = np.where(ys == c_id)[0]
            picks = rng.choice(c_idx, size=min(per_cls, len(c_idx)), replace=False)
            for p_i in picks:
                poses_158.append(_vec126_to_158(Xs[p_i]))

    # realsign has no 'val' split; sample val negatives from static_isl_alphabet val split cleanly
    if split_name == "val":
        st_d = np.load(ROOT_DIR / "data" / "processed" / "static" / "static_isl_alphabet_126d.npz", allow_pickle=True)
        _sample_from_npz(st_d["X"], st_d["y"], st_d["splits"], "val", samples_per_class)
    else:
        _sample_from_npz(rs_d["X"], rs_d["y"], rs_d["splits"], split_name, samples_per_class)

    _sample_from_npz(num_d["X"], num_d["y"], num_d["splits"], split_name, samples_per_class)
    return poses_158


def _build_static_hard_negatives(split_name: str, samples_per_class: int, seed: int) -> np.ndarray:
    """Builds stationary & slight-tremor 20x316 sequences from real A–Z and 0–9 samples."""
    rng = np.random.default_rng(seed)
    poses_158 = _load_split_pose_pool(split_name, samples_per_class, rng)
    seqs: List[np.ndarray] = []
    for v158 in poses_158:
        jitter_std = float(rng.choice([0.0004, 0.0010, 0.0020]))
        jit = rng.normal(0.0, jitter_std, size=(20, 158)).astype(np.float32)
        jit[:, 146:158] = 0.0
        seq_raw = np.repeat(v158[None, :], 20, axis=0) + jit
        seqs.append(resample_to_20x316(seq_raw))
    return np.asarray(seqs, dtype=np.float32)


def _rotate_pose_xy(v158: np.ndarray, theta: float) -> np.ndarray:
    """Rotate wrist-centered 3D hand coordinates in the XY plane while preserving hand presence."""
    out = v158.copy()
    c_th, s_th = float(np.cos(theta)), float(np.sin(theta))
    for base in (0, 73):
        coords = out[base : base + 63].reshape(21, 3)
        x_old = coords[:, 0].copy()
        y_old = coords[:, 1].copy()
        coords[:, 0] = x_old * c_th - y_old * s_th
        coords[:, 1] = x_old * s_th + y_old * c_th
        out[base : base + 63] = coords.reshape(63)
    return out


def _build_lift_to_hold_negatives(split_name: str, samples_per_class: int, seed: int) -> np.ndarray:
    """Build 20x316 hand-lift-to-hold static hard negatives labeled as no_sign.

    Simulates raising/aligning a hand from rest orientation into a steady A–Z or 0–9 hold
    without morphing between unrelated signs, preserving dynamic finger-motion accuracy.
    """
    rng = np.random.default_rng(seed)
    poses_158 = _load_split_pose_pool(split_name, samples_per_class, rng)
    seqs: List[np.ndarray] = []

    for v_target in poses_158:
        lift_len = int(rng.integers(5, 10))
        seq_raw = np.repeat(v_target[None, :], 20, axis=0)

        start_theta = float(rng.uniform(-0.42, 0.42))
        start_scale = float(rng.uniform(0.72, 0.88))
        v_start = _rotate_pose_xy(v_target * start_scale, start_theta)
        v_start[146:148] = v_target[146:148]
        v_start[148:158] = v_target[148:158] * start_scale

        for t in range(lift_len):
            alpha = float(t + 1) / float(lift_len)
            seq_raw[t] = (1.0 - alpha) * v_start + alpha * v_target
            seq_raw[t, 146:148] = v_target[146:148]

        tremor = rng.normal(0.0, 0.0011, size=(20, 158)).astype(np.float32)
        tremor[:, 146:158] = 0.0
        seq_raw += tremor
        seqs.append(resample_to_20x316(seq_raw))

    return np.asarray(seqs, dtype=np.float32)


def _trim_to_active(seq: np.ndarray, start_frac: float = 0.0, end_frac: float = 1.0) -> np.ndarray:
    """Extract active-hand frames (matching live ws_frame stream) and resample to 20x316."""
    act = np.where((seq[:, 146] > 0.5) | (seq[:, 147] > 0.5))[0]
    if len(act) < 4:
        return seq.astype(np.float32)
    a0, a1 = int(act[0]), int(act[-1]) + 1
    span = a1 - a0
    sub_s = a0 + int(round(span * start_frac))
    sub_e = max(sub_s + 4, a0 + int(round(span * end_frac)))
    sub_e = min(a1, sub_e)
    return resample_to_20x316(seq[sub_s:sub_e, :158])


def _clean_augment(seq: np.ndarray, jitter_std: float = 0.0045) -> np.ndarray:
    """Fast vectorized temporal, spatial, rotation & frame-drop augmentation preserving binary presence."""
    out = seq.copy()
    T = out.shape[0]
    pos = out[:, :158].copy()

    # 1. Scale spatial coordinates & inter-hand vectors cleanly (do not distort angles or presence)
    scale = float(np.random.uniform(0.90, 1.10))
    for sl in (slice(0, 68), slice(73, 141), slice(148, 157)):
        nz = (pos[:, sl] != 0.0).astype(np.float32)
        pos[:, sl] = pos[:, sl] * scale + np.random.normal(0.0, jitter_std, size=pos[:, sl].shape).astype(np.float32) * nz

    # Sagittal mirror swap for 1-handed clips so left-hand & mirrored webcams match right-hand training clips
    rh_on = bool(np.sum(pos[:, 146] > 0.5) >= 3)
    lh_on = bool(np.sum(pos[:, 147] > 0.5) >= 3)
    if (rh_on != lh_on) and np.random.rand() < 0.30:
        rh_blk = pos[:, 0:73].copy()
        lh_blk = pos[:, 73:146].copy()
        if rh_on:
            c_m = rh_blk[:, 0:63].reshape(T, 21, 3)
            c_m[:, :, 0] *= -1.0
            rh_blk[:, 0:63] = c_m.reshape(T, 63)
            pos[:, 73:146] = rh_blk
            pos[:, 0:73] = 0.0
            pos[:, 147] = pos[:, 146]
            pos[:, 146] = 0.0
        else:
            c_m = lh_blk[:, 0:63].reshape(T, 21, 3)
            c_m[:, :, 0] *= -1.0
            lh_blk[:, 0:63] = c_m.reshape(T, 63)
            pos[:, 0:73] = lh_blk
            pos[:, 73:146] = 0.0
            pos[:, 146] = pos[:, 147]
            pos[:, 147] = 0.0

    # Small XY-plane wrist tilt rotation (+/- 7 deg) on normalized coordinates (0:63, 73:136)
    theta = float(np.random.uniform(-0.12, 0.12))
    c_th, s_th = np.cos(theta), np.sin(theta)
    for base in (0, 73):
        coords = pos[:, base : base + 63].reshape(T, 21, 3)
        x_old = coords[:, :, 0].copy()
        y_old = coords[:, :, 1].copy()
        coords[:, :, 0] = x_old * c_th - y_old * s_th
        coords[:, :, 1] = x_old * s_th + y_old * c_th
        pos[:, base : base + 63] = coords.reshape(T, 63)

    # Light jitter on joint angles + clamp contact score
    for sl in (slice(68, 73), slice(141, 146)):
        nz = (pos[:, sl] != 0.0).astype(np.float32)
        pos[:, sl] = np.clip(pos[:, sl] + np.random.normal(0.0, 0.004, size=pos[:, sl].shape).astype(np.float32) * nz, -1.0, 1.5)

    # 2. Simulate occasional webcam landmark drop by linearly bridging 1 random middle frame
    if T >= 8 and np.random.rand() < 0.35:
        drop_i = int(np.random.randint(2, T - 2))
        pos[drop_i, :146] = 0.5 * (pos[drop_i - 1, :146] + pos[drop_i + 1, :146])

    # 3. Vectorized non-linear temporal speed curve (0.74x..1.30x) in one NumPy pass
    gamma = float(np.random.uniform(0.74, 1.30))
    idx = (np.linspace(0.0, 1.0, T, dtype=np.float32) ** gamma) * (T - 1)
    lo = np.floor(idx).astype(np.int64)
    hi = np.minimum(lo + 1, T - 1)
    w = (idx - lo)[:, None]
    resampled_pos = ((1.0 - w) * pos[lo] + w * pos[hi]).astype(np.float32)

    resampled_pos[:, 146] = (resampled_pos[:, 146] > 0.5).astype(np.float32)
    resampled_pos[:, 147] = (resampled_pos[:, 147] > 0.5).astype(np.float32)
    resampled_pos[:, 157] = np.clip(resampled_pos[:, 157], 0.0, 1.0)
    resampled_pos[resampled_pos[:, 146] < 0.5, 0:73] = 0.0
    resampled_pos[resampled_pos[:, 147] < 0.5, 73:146] = 0.0
    both_mask = (resampled_pos[:, 146] < 0.5) | (resampled_pos[:, 147] < 0.5)
    resampled_pos[both_mask, 148:158] = 0.0

    # 4. Recompute temporal velocities consistently
    dt = 1.0 / 30.0
    vel = np.zeros_like(resampled_pos)
    if T > 1:
        vel[1:] = (resampled_pos[1:] - resampled_pos[:-1]) / dt
        vel[0] = vel[1]
    vel[:, 146:148] = 0.0

    out[:, :158] = resampled_pos
    out[:, 158:] = vel
    return out.astype(np.float32)


def _build_frozen_dynamic_negatives(
    X_dyn: np.ndarray,
    y_dyn: np.ndarray,
    no_sign_idx: int,
    max_samples: int,
    seed: int,
) -> np.ndarray:
    """Create zero/micro-tremor freeze-frame sequences from dynamic poses labeled no_sign."""
    rng = np.random.default_rng(seed)
    act_indices = np.where(y_dyn != no_sign_idx)[0]
    if len(act_indices) == 0:
        return np.zeros((0, 20, 316), dtype=np.float32)

    seqs: List[np.ndarray] = []
    picks = rng.choice(act_indices, size=min(max_samples, len(act_indices) * 2), replace=True)
    for idx in picks:
        seq = X_dyn[int(idx)]
        valid_t = np.where((seq[:, 146] > 0.5) | (seq[:, 147] > 0.5))[0]
        if len(valid_t) == 0:
            continue
        t_sel = int(rng.choice(valid_t))
        v158 = seq[t_sel, :158].copy()
        if rng.random() < 0.5:
            seq_raw = np.repeat(v158[None, :], 20, axis=0)
            out = np.concatenate([seq_raw, np.zeros_like(seq_raw)], axis=-1).astype(np.float32)
        else:
            jit = rng.normal(0.0, 0.0004, size=(20, 158)).astype(np.float32)
            jit[:, 146:158] = 0.0
            seq_raw = np.repeat(v158[None, :], 20, axis=0) + jit
            out = resample_to_20x316(seq_raw)
        seqs.append(out)
    return np.asarray(seqs, dtype=np.float32)


class DecollidedDynamicDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, no_sign_idx: int, is_train: bool = True) -> None:
        self.is_train = is_train
        self.no_sign_idx = no_sign_idx
        self.samples: List[Tuple[np.ndarray, int]] = []
        if not is_train:
            for i in range(len(y)):
                self.samples.append((X[i], int(y[i])))
            return

        by_class = {}
        for i in range(len(y)):
            by_class.setdefault(int(y[i]), []).append(X[i])

        for c_idx, items in by_class.items():
            if c_idx == no_sign_idx:
                for it in items:
                    self.samples.append((it, c_idx))
                target_neg = 420
                for i in range(max(0, target_neg - len(items))):
                    base = items[i % len(items)].copy()
                    # Add light pose tremor variation across hard-negative static poses
                    nz = (base[:, :146] != 0.0).astype(np.float32)
                    base[:, :146] += np.random.normal(0.0, 0.0012, size=base[:, :146].shape).astype(np.float32) * nz
                    self.samples.append((resample_to_20x316(base[:, :158]), c_idx))
            else:
                # Build both full-clip AND active-hand-trimmed + partial-stroke live views per sample
                expanded: List[np.ndarray] = []
                for it in items:
                    expanded.append(it)
                    act_trim = _trim_to_active(it, 0.0, 1.0)
                    expanded.append(act_trim)
                    expanded.append(_trim_to_active(it, 0.08, 0.96))
                    expanded.append(_trim_to_active(it, 0.0, 0.85))
                    expanded.append(_trim_to_active(it, 0.12, 0.88))
                for ex in expanded:
                    self.samples.append((ex, c_idx))
                target = max(len(expanded), 96)
                for i in range(target - len(expanded)):
                    self.samples.append((_clean_augment(expanded[i % len(expanded)]), c_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        feat, label = self.samples[idx]
        if self.is_train and label != self.no_sign_idx and np.random.rand() > 0.30:
            feat = _clean_augment(feat)
        return torch.tensor(feat, dtype=torch.float32), torch.tensor(label, dtype=torch.long)


@torch.no_grad()
def _gpu_batch_augment(bx: torch.Tensor, by: torch.Tensor, no_sign_idx: int) -> torch.Tensor:
    """Vectorized GPU spatio-temporal augmentation matching 1H mirroring, XY tilt, speed warp, and frame drop."""
    B, T, _ = bx.shape
    pos = bx[:, :, :158].clone()
    aug_m = (by != no_sign_idx) & (torch.rand(B, device=bx.device) < 0.80)
    if not aug_m.any():
        return bx

    p = pos[aug_m]
    n = p.shape[0]
    scale = torch.empty((n, 1, 1), device=bx.device).uniform_(0.88, 1.12)
    nz = (p[:, :, :146] != 0.0).float()
    p[:, :, :146] = p[:, :, :146] * scale + torch.randn_like(p[:, :, :146]) * 0.0045 * nz
    nzi = (p[:, :, 148:157] != 0.0).float()
    p[:, :, 148:157] = p[:, :, 148:157] * scale + torch.randn_like(p[:, :, 148:157]) * 0.0045 * nzi

    rh_on = (p[:, :, 146] > 0.5).sum(dim=1) >= 3
    lh_on = (p[:, :, 147] > 0.5).sum(dim=1) >= 3
    swap = (rh_on ^ lh_on) & (torch.rand(n, device=bx.device) < 0.30)
    if swap.any():
        ps = p[swap]
        r_blk = ps[:, :, 0:73].clone()
        l_blk = ps[:, :, 73:146].clone()
        r_flag = ps[:, :, 146].clone()
        l_flag = ps[:, :, 147].clone()
        r_blk[:, :, :63] = r_blk[:, :, :63].view(-1, T, 21, 3).mul(
            torch.tensor([-1.0, 1.0, 1.0], device=bx.device)
        ).view(-1, T, 63)
        l_blk[:, :, :63] = l_blk[:, :, :63].view(-1, T, 21, 3).mul(
            torch.tensor([-1.0, 1.0, 1.0], device=bx.device)
        ).view(-1, T, 63)
        ps[:, :, 0:73] = l_blk
        ps[:, :, 73:146] = r_blk
        ps[:, :, 146] = l_flag
        ps[:, :, 147] = r_flag
        p[swap] = ps

    theta = torch.empty(n, 1, 1, device=bx.device).uniform_(-0.14, 0.14)
    c_t, s_t = torch.cos(theta), torch.sin(theta)
    for base in (0, 73):
        c = p[:, :, base : base + 63].view(n, T, 21, 3)
        xo, yo = c[:, :, :, 0].clone(), c[:, :, :, 1].clone()
        c[:, :, :, 0] = xo * c_t - yo * s_t
        c[:, :, :, 1] = xo * s_t + yo * c_t
        p[:, :, base : base + 63] = c.view(n, T, 63)

    gamma = torch.empty(n, 1, device=bx.device).uniform_(0.68, 1.42)
    idx = (torch.linspace(0.0, 1.0, T, device=bx.device).unsqueeze(0) ** gamma) * (T - 1)
    lo = torch.floor(idx).long()
    hi = torch.clamp(lo + 1, max=T - 1)
    w = (idx - lo.float()).unsqueeze(-1)
    b_ix = torch.arange(n, device=bx.device).unsqueeze(1)
    p = (1.0 - w) * p[b_ix, lo] + w * p[b_ix, hi]

    if torch.rand(1, device=bx.device).item() < 0.35 and T >= 8:
        t_drop = int(torch.randint(2, T - 2, (1,), device=bx.device).item())
        p[:, t_drop, :146] = 0.5 * (p[:, t_drop - 1, :146] + p[:, t_drop + 1, :146])

    rh_mask = (p[:, :, 146:147] > 0.5).float()
    lh_mask = (p[:, :, 147:148] > 0.5).float()
    p[:, :, 146:147] = rh_mask
    p[:, :, 147:148] = lh_mask
    p[:, :, 0:73] *= rh_mask
    p[:, :, 73:146] *= lh_mask
    p[:, :, 148:158] *= (rh_mask * lh_mask)

    vel = torch.zeros_like(p)
    if T > 1:
        vel[:, 1:] = (p[:, 1:] - p[:, :-1]) * 30.0
        vel[:, 0] = vel[:, 1]
    vel[:, :, 146:148] = 0.0

    out = bx.clone()
    out[aug_m] = torch.cat([p, vel], dim=-1)
    return out


def main() -> None:
    torch.set_num_threads(min(4, max(1, torch.get_num_threads() // 2)))
    torch.manual_seed(42)
    np.random.seed(42)
    t0 = time.perf_counter()

    data = np.load(PROCESSED_NPZ, allow_pickle=True)
    X, y, splits = data["X"], data["y"], data["splits"]
    if not np.isfinite(X).all():
        raise ValueError(f"Non-finite values detected in {PROCESSED_NPZ}; rebuild dataset cleanly first.")
    class_names = [str(c) for c in data["classes"]]
    num_classes = len(class_names)
    no_sign_idx = class_names.index("no_sign")

    # Drop corrupt/all-zero non-no_sign clips from train/val so zero frames never pollute active classes
    active_counts = np.sum((X[:, :, 146] > 0.5) | (X[:, :, 147] > 0.5), axis=1)
    valid_dyn = (y == no_sign_idx) | (active_counts >= 3)

    train_mask = (splits == "train") & valid_dyn
    val_mask = (splits == "val") & valid_dyn
    test_mask = splits == "test"

    X_train_dyn, y_train_dyn = X[train_mask], y[train_mask]
    X_val_dyn, y_val_dyn = X[val_mask], y[val_mask]
    X_test_dyn, y_test_dyn = X[test_mask], y[test_mask]

    # Build stationary AND lift-to-hold A–Z + 0–9 hard negatives strictly per split
    neg_train = _build_static_hard_negatives("train", samples_per_class=6, seed=101)
    neg_val = _build_static_hard_negatives("val", samples_per_class=3, seed=202)
    neg_test = _build_static_hard_negatives("test", samples_per_class=3, seed=303)
    lift_train = _build_lift_to_hold_negatives("train", samples_per_class=3, seed=1010)
    lift_val = _build_lift_to_hold_negatives("val", samples_per_class=2, seed=2020)
    lift_test = _build_lift_to_hold_negatives("test", samples_per_class=3, seed=3030)
    frz_train = _build_frozen_dynamic_negatives(X_train_dyn, y_train_dyn, no_sign_idx, max_samples=260, seed=4040)
    frz_val = _build_frozen_dynamic_negatives(X_val_dyn, y_val_dyn, no_sign_idx, max_samples=60, seed=5050)
    frz_test = _build_frozen_dynamic_negatives(X_test_dyn, y_test_dyn, no_sign_idx, max_samples=60, seed=6060)

    neg_train_all = np.concatenate([neg_train, lift_train, frz_train], axis=0)
    neg_val_all = np.concatenate([neg_val, lift_val, frz_val], axis=0)
    logger.info(
        "Static+Lift+FrozenHardNeg no_sign: train=%d (+lift %d, +frz %d), val=%d (+lift %d, +frz %d), test=%d (+lift %d, +frz %d)",
        len(neg_train),
        len(lift_train),
        len(frz_train),
        len(neg_val),
        len(lift_val),
        len(frz_val),
        len(neg_test),
        len(lift_test),
        len(frz_test),
    )

    # Pre-build balanced multi-view pool onto GPU (raw + active-trimmed + partial slices)
    tr_list_X, tr_list_y = [], []
    by_c = {}
    for xi, yi in zip(X_train_dyn, y_train_dyn):
        by_c.setdefault(int(yi), []).append(xi)
    for c_idx, items in by_c.items():
        if c_idx == no_sign_idx:
            for it in items:
                tr_list_X.append(it)
                tr_list_y.append(c_idx)
        else:
            exp = []
            for it in items:
                exp.extend([
                    it,
                    _trim_to_active(it, 0.0, 1.0),
                    _trim_to_active(it, 0.06, 0.94),
                    _trim_to_active(it, 0.0, 0.85),
                ])
            target = max(len(exp), 56)
            for j in range(target):
                tr_list_X.append(exp[j % len(exp)])
                tr_list_y.append(c_idx)
    for it in neg_train_all:
        tr_list_X.append(it)
        tr_list_y.append(no_sign_idx)

    X_train_t = torch.from_numpy(np.stack(tr_list_X, axis=0).astype(np.float32)).to(DEVICE)
    y_train_t = torch.tensor(tr_list_y, dtype=torch.long, device=DEVICE)

    # Preserve baseline normalization stats over dynamic + active-trimmed + stationary holds
    X_train_trimmed = np.stack([_trim_to_active(s) for s in X_train_dyn], axis=0)
    stat_pool = np.concatenate([X_train_dyn, neg_train, X_train_trimmed], axis=0)
    flat_tr = stat_pool.reshape(-1, stat_pool.shape[-1]).astype(np.float32)
    mean_tr = np.mean(flat_tr, axis=0)
    std_tr = np.maximum(np.std(flat_tr, axis=0), 1e-4)
    inv_std_tr = (1.0 / std_tr).astype(np.float32)

    X_val_t = torch.from_numpy(np.concatenate([X_val_dyn, neg_val_all], axis=0).astype(np.float32)).to(DEVICE)
    y_val_t = torch.from_numpy(
        np.concatenate([y_val_dyn, np.full(len(neg_val_all), no_sign_idx, dtype=y_val_dyn.dtype)], axis=0)
    ).to(DEVICE)
    val_active_X = np.stack([_trim_to_active(s) for s in X_val_dyn], axis=0)

    hidden_size = 160
    dropout = 0.35
    model = AmritaHybridDynamicNet(
        input_size=X.shape[-1],
        hidden_size=hidden_size,
        num_layers=2,
        num_classes=num_classes,
        dropout=dropout,
    ).to(DEVICE)
    model.x_mean.copy_(torch.from_numpy(mean_tr).to(DEVICE))
    model.x_inv_std.copy_(torch.from_numpy(inv_std_tr).to(DEVICE))
    ema_sd = {k: v.clone() for k, v in model.state_dict().items()}
    live_sd = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    ema_fp_tgt = [ema_sd[k] for k, v in live_sd.items() if v.is_floating_point()]
    ema_fp_src = [v for v in live_sd.values() if v.is_floating_point()]

    epochs = 100
    bs = 64
    criterion = nn.CrossEntropyLoss(label_smoothing=0.07)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.6e-3, weight_decay=4e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_score = 0.0
    best_state = None
    val_active_tensor = torch.from_numpy(val_active_X.astype(np.float32)).to(DEVICE)
    val_active_labels = torch.from_numpy(y_val_dyn).to(DEVICE)
    n_samples = len(X_train_t)

    for epoch in range(1, epochs + 1):
        model.train()
        perm_all = torch.randperm(n_samples, device=DEVICE)
        for s_i in range(0, n_samples - bs + 1, bs):
            bi = perm_all[s_i : s_i + bs]
            bx = _gpu_batch_augment(X_train_t[bi], y_train_t[bi], no_sign_idx)
            by = y_train_t[bi]

            act_m = by != no_sign_idx
            if np.random.rand() < 0.45 and int(act_m.sum()) >= 4:
                ai = torch.where(act_m)[0]
                perm = ai[torch.randperm(len(ai), device=DEVICE)]
                lam = float(np.random.beta(0.35, 0.35))
                lam = max(lam, 1.0 - lam)
                bx_mix = bx.clone()
                bx_mix[ai] = lam * bx[ai] + (1.0 - lam) * bx[perm]
                bx_mix[ai, :, 146:148] = torch.maximum(bx[ai, :, 146:148], bx[perm, :, 146:148])
                zf, zg, zt = model.forward_with_branches(bx_mix)
                y_soft = F.one_hot(by, num_classes).float() * 0.93 + 0.07 / num_classes
                y_perm = F.one_hot(by[perm], num_classes).float() * 0.93 + 0.07 / num_classes
                y_tgt = y_soft.clone()
                y_tgt[ai] = lam * y_soft[ai] + (1.0 - lam) * y_perm
                loss = (
                    0.65 * (-(y_tgt * F.log_softmax(zf, dim=-1)).sum(dim=-1).mean())
                    + 0.20 * (-(y_tgt * F.log_softmax(zg, dim=-1)).sum(dim=-1).mean())
                    + 0.15 * (-(y_tgt * F.log_softmax(zt, dim=-1)).sum(dim=-1).mean())
                )
            else:
                zf, zg, zt = model.forward_with_branches(bx)
                loss = 0.65 * criterion(zf, by) + 0.20 * criterion(zg, by) + 0.15 * criterion(zt, by)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                torch._foreach_mul_(ema_fp_tgt, 0.985)
                torch._foreach_add_(ema_fp_tgt, ema_fp_src, alpha=0.015)
        scheduler.step()

        orig_sd = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema_sd)
        model.eval()
        with torch.no_grad():
            val_raw_logits = model(X_val_t)
            preds = val_raw_logits.argmax(-1)
            neg_m = y_val_t == no_sign_idx
            dyn_val = float((preds[~neg_m] == y_val_t[~neg_m]).float().mean().item())
            neg_val_rec = float((preds[neg_m] == y_val_t[neg_m]).float().mean().item())
            act_logits = model(val_active_tensor)
            active_val = float((act_logits.argmax(-1) == val_active_labels).float().mean().item())
            n_val_dyn = len(val_active_labels)
            ens_val = float(((0.5 * val_raw_logits[:n_val_dyn] + 0.5 * act_logits).argmax(-1) == val_active_labels).float().mean().item())
        combo = 0.35 * active_val + 0.25 * dyn_val + 0.20 * ens_val + 0.20 * neg_val_rec
        if combo > best_score:
            best_score = combo
            best_state = {k: v.cpu().clone() for k, v in ema_sd.items()}
        model.load_state_dict(orig_sd)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            logger.info(
                "Epoch %3d/%d | ActVal=%.2f%% | FullVal=%.2f%% | EnsVal=%.2f%% | StaticRej=%.2f%% | Best=%.2f%%",
                epoch, epochs, active_val * 100, dyn_val * 100, ens_val * 100, neg_val_rec * 100, best_score * 100,
            )

    model.load_state_dict(best_state)
    model = model.to("cpu").eval()

    # Evaluate cleanly excluding any all-zero corrupted dynamic test entry from active metric
    valid_test_mask = (y_test_dyn == no_sign_idx) | (active_counts[test_mask] >= 3)
    X_test_eval = X_test_dyn[valid_test_mask]
    y_test_eval = y_test_dyn[valid_test_mask]
    X_test_active = np.stack([_trim_to_active(s) for s in X_test_eval], axis=0)

    with torch.no_grad():
        logits_dyn = model(torch.from_numpy(X_test_eval.astype(np.float32)))
        logits_act = model(torch.from_numpy(X_test_active.astype(np.float32)))
        logits_ens = 0.5 * logits_dyn + 0.5 * logits_act
        y_pred_dyn = logits_ens.argmax(dim=-1).numpy()
        top3 = logits_ens.topk(3, dim=-1).indices.numpy()
        top5 = logits_ens.topk(5, dim=-1).indices.numpy()

        raw_test_acc = float(np.mean(logits_dyn.argmax(dim=-1).numpy() == y_test_eval))
        active_test_acc = float(np.mean(logits_act.argmax(dim=-1).numpy() == y_test_eval))

        logits_neg = model(torch.from_numpy(neg_test.astype(np.float32)))
        neg_preds = logits_neg.argmax(dim=-1).numpy()
        static_nosign_acc = float(np.mean(neg_preds == no_sign_idx))

        logits_lift = model(torch.from_numpy(lift_test.astype(np.float32)))
        lift_preds = logits_lift.argmax(dim=-1).numpy()
        lift_nosign_acc = float(np.mean(lift_preds == no_sign_idx))

        logits_frz = model(torch.from_numpy(frz_test.astype(np.float32))) if len(frz_test) > 0 else None
        frz_nosign_acc = float(np.mean(logits_frz.argmax(dim=-1).numpy() == no_sign_idx)) if logits_frz is not None else 1.0

    test_acc = float(np.mean(y_pred_dyn == y_test_eval))
    top3_acc = float(np.mean([y_test_eval[i] in top3[i] for i in range(len(y_test_eval))]))
    top5_acc = float(np.mean([y_test_eval[i] in top5[i] for i in range(len(y_test_eval))]))
    macro_f1 = float(f1_score(y_test_eval, y_pred_dyn, average="macro", zero_division=0))
    macro_prec = float(precision_score(y_test_eval, y_pred_dyn, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_test_eval, y_pred_dyn, average="macro", zero_division=0))

    logger.info(
        "FINAL TEST (%.1fs): EnsAcc=%.2f%% | RawAcc=%.2f%% | ActiveTrimAcc=%.2f%% | Top3=%.2f%% | StaticNoSignRej=%.2f%% | LiftNoSignRej=%.2f%% | FrozenDynRej=%.2f%%",
        time.perf_counter() - t0,
        test_acc * 100,
        raw_test_acc * 100,
        active_test_acc * 100,
        top3_acc * 100,
        static_nosign_acc * 100,
        lift_nosign_acc * 100,
        frz_nosign_acc * 100,
    )

    ckpt = {
        "model_state_dict": best_state,
        "architecture": {
            "type": "AmritaHybridDynamicNet",
            "input_size": int(X.shape[-1]),
            "hidden_size": hidden_size,
            "num_layers": 2,
            "num_classes": num_classes,
            "dropout": dropout,
        },
        "class_names": class_names,
        "classes": class_names,
        "num_classes": num_classes,
        "test_accuracy": round(test_acc, 4),
        "active_trimmed_test_accuracy": round(active_test_acc, 4),
        "static_nosign_rejection": round(static_nosign_acc, 4),
        "lift_nosign_rejection": round(lift_nosign_acc, 4),
        "frozen_dynamic_nosign_rejection": round(frz_nosign_acc, 4),
        "val_accuracy": round(best_score, 4),
        "top3_accuracy": round(top3_acc, 4),
        "top5_accuracy": round(top5_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": str(DEVICE),
    }
    torch.save(ckpt, MASTER_MODEL_PATH)
    torch.save(ckpt, AMRITA_COMPAT_PATH)
    report = {
        "model_name": "SETU De-Collided Dynamic Master Conv1D+BiLSTM+Attention",
        "timestamp": ckpt["trained_at"],
        "num_classes": num_classes,
        "test_samples": int(len(y_test_eval)),
        "static_hard_negative_test_samples": int(len(neg_test)),
        "lift_hard_negative_test_samples": int(len(lift_test)),
        "frozen_dynamic_negative_test_samples": int(len(frz_test)),
        "test_accuracy": round(test_acc, 4),
        "active_trimmed_test_accuracy": round(active_test_acc, 4),
        "static_nosign_rejection": round(static_nosign_acc, 4),
        "lift_nosign_rejection": round(lift_nosign_acc, 4),
        "frozen_dynamic_nosign_rejection": round(frz_nosign_acc, 4),
        "top3_accuracy": round(top3_acc, 4),
        "top5_accuracy": round(top5_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "architecture": ckpt["architecture"],
    }
    with open(REPORT_SAVE_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info("Saved updated ConvBiLSTM weights to %s and %s", MASTER_MODEL_PATH, AMRITA_COMPAT_PATH)


if __name__ == "__main__":
    main()
