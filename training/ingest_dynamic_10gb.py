"""
SETU – Ingest 'dynamic 10gb' dataset into the dynamic master NPZ.

Source  : data/raw/dynamic/dynamic 10gb/
Classes : Hello → hello (48), Good Morning → good_morning (46),
          Thank you → thank_you (31), What_is_your_name → name (18),
          Wrong → wrong (53)
Skipped : Bear, Elephant, Monkey, Sparrow, Tiger, Hug (not in vocabulary)

File filter : only files matching the pattern  s<N>_base_<NN>.mp4
              (excludes _fast, _slow, _mirror, _ang_*, _lit_*, _zoom*)

Signer split (applied to NEW sequences only, then merged):
    s1–s4  → train
    s5–s6  → val
    s7–s8  → test

Output : data/processed/dynamic/isl_dynamic_53class.npz  (same path, 54 classes)

Usage:
    python -m training.ingest_dynamic_10gb
    python -m training.ingest_dynamic_10gb --dry-run
    python -m training.ingest_dynamic_10gb --limit 10
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.services.vision import HolisticLandmarkerWrapper
from training.feature_extractor import FeatureExtractor158  # used via static method

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("SETU.Ingest10GB")

# ── Paths ──────────────────────────────────────────────────────────────────
SOURCE_DIR   = ROOT_DIR / "data" / "raw" / "dynamic" / "dynamic 10gb"
EXISTING_NPZ = ROOT_DIR / "data" / "processed" / "dynamic" / "isl_dynamic_53class.npz"
BACKUP_NPZ   = ROOT_DIR / "data" / "processed" / "dynamic" / "isl_dynamic_53class_pre_10gb.npz.bak"
LABEL_MAP    = ROOT_DIR / "models" / "metadata" / "dynamic_master_label_map.json"
TASK_PATH    = ROOT_DIR / "models" / "tasks" / "holistic_landmarker.task"

# ── Folder → canonical label ───────────────────────────────────────────────
FOLDER_TO_LABEL: Dict[str, str] = {
    "Hello":             "hello",
    "Good Morning":      "good_morning",
    "Thank you":         "thank_you",
    "What_is_your_name": "name",
    "Wrong":             "wrong",
}

# Folders that exist in the dataset but are NOT in our vocabulary — skip them.
SKIP_FOLDERS = {"Bear", "Elephant", "Monkey", "Sparrow", "Tiger", "Hug"}

# ── Signer-aware split ─────────────────────────────────────────────────────
# Extracted from filename: s1_base_01.mp4 → signer_id = "s1"
SIGNER_SPLIT: Dict[str, str] = {
    "s1": "train", "s2": "train", "s3": "train", "s4": "train",
    "s5": "val",   "s6": "val",
    "s7": "test",  "s8": "test",
}

# ── Feature constants ──────────────────────────────────────────────────────
SEQ_LEN      = 20
FEATURE_DIM  = 316


# ──────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────

def load_label_map(path: Path) -> Tuple[Dict[str, int], Dict[int, str]]:
    with open(path) as f:
        raw = json.load(f)
    label_to_idx: Dict[str, int] = raw["label_to_idx"]
    idx_to_label: Dict[int, str] = {int(k): v for k, v in raw["idx_to_label"].items()}
    return label_to_idx, idx_to_label


def collect_videos(source_dir: Path) -> List[Tuple[Path, str, str]]:
    """
    Returns list of (video_path, label, signer_id).
    Only base recordings: s<N>_base_<NN>.mp4 (no suffix after the clip number).
    """
    # Pattern: exactly  s<digits>_base_<digits>.mp4  — nothing after the number
    base_pattern = re.compile(r"^s(\d+)_base_(\d+)\.mp4$", re.IGNORECASE)

    entries: List[Tuple[Path, str, str]] = []
    for folder in sorted(source_dir.iterdir()):
        if not folder.is_dir():
            continue
        if folder.name in SKIP_FOLDERS:
            logger.info(f"  skip folder (not in vocabulary): {folder.name}")
            continue
        label = FOLDER_TO_LABEL.get(folder.name)
        if label is None:
            logger.warning(f"  unknown folder '{folder.name}' — skipping")
            continue
        for mp4 in sorted(folder.glob("*.mp4")):
            m = base_pattern.match(mp4.name)
            if not m:
                continue            # augmented variation — skip
            signer_num = int(m.group(1))
            signer_id  = f"s{signer_num}"
            if signer_id not in SIGNER_SPLIT:
                logger.warning(f"  unknown signer '{signer_id}' in {mp4.name} — defaulting to train")
                signer_id = "s1"
            entries.append((mp4, label, signer_id))
    return entries


def extract_sequence(
    video_path: Path,
    landmarker: HolisticLandmarkerWrapper,
    min_hand_ratio: float = 0.25,
) -> Optional[np.ndarray]:
    """
    Read every frame of `video_path`, extract 158-d position features per frame,
    resample to SEQ_LEN=20, compute velocity, concat → (20, 316) float32.
    Returns None if video cannot be opened or has insufficient hand detections.

    Mirrors the logic in ingest_sign_project_videos.py exactly.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.warning(f"    cannot open: {video_path.name}")
        return None

    raw_frames: List[np.ndarray] = []
    hand_frames = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            result = landmarker.detect(frame)                              # BGR frame, as-is
            vec = FeatureExtractor158.extract_from_mediapipe_result(result)  # (158,)
            # Presence flags: index 146 = right hand, 147 = left hand
            if vec[146] == 1.0 or vec[147] == 1.0:
                hand_frames += 1
            raw_frames.append(vec)
    finally:
        cap.release()

    total = len(raw_frames)
    if total == 0:
        logger.warning(f"    zero frames: {video_path.name}")
        return None

    hand_ratio = hand_frames / total
    if hand_ratio < min_hand_ratio:
        logger.warning(
            f"    low hand ratio {hand_ratio:.2f} ({hand_frames}/{total}): {video_path.name}"
        )
        return None

    raw_arr = np.array(raw_frames, dtype=np.float32)   # (T, 158)

    # Resample to exactly SEQ_LEN frames
    if total == SEQ_LEN:
        pos = raw_arr
    elif total > SEQ_LEN:
        indices = np.linspace(0, total - 1, SEQ_LEN, dtype=int)
        pos = raw_arr[indices]
    else:
        pad = np.repeat(raw_arr[-1:], SEQ_LEN - total, axis=0)
        pos = np.vstack([raw_arr, pad])                # (SEQ_LEN, 158)

    # Velocity (dt = 1/30 s → multiply by 30)
    vel = np.zeros_like(pos)
    vel[1:] = (pos[1:] - pos[:-1]) * 30.0
    vel[0]  = vel[1]
    vel[:, 146:148] = 0.0   # zero presence flag deltas

    sequence = np.concatenate([pos, vel], axis=1)      # (SEQ_LEN, 316)
    return sequence.astype(np.float32)


def load_existing_npz(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray,
                                            np.ndarray, np.ndarray, np.ndarray]:
    """Load X_train/val/test, y_train/val/test from an NPZ.  Returns empty arrays if missing."""
    empty_x = np.zeros((0, SEQ_LEN, FEATURE_DIM), dtype=np.float32)
    empty_y = np.zeros((0,), dtype=np.int64)

    if not path.exists():
        logger.info("  no existing NPZ found — starting fresh")
        return empty_x, empty_y, empty_x.copy(), empty_y.copy(), empty_x.copy(), empty_y.copy()

    data = np.load(path)
    def get(key: str, default: np.ndarray) -> np.ndarray:
        return data[key] if key in data else default

    X_tr = get("X_train", empty_x).astype(np.float32)
    y_tr = get("y_train", empty_y).astype(np.int64)
    X_va = get("X_val",   empty_x).astype(np.float32)
    y_va = get("y_val",   empty_y).astype(np.int64)
    X_te = get("X_test",  empty_x).astype(np.float32)
    y_te = get("y_test",  empty_y).astype(np.int64)

    logger.info(
        f"  existing NPZ: train={len(X_tr)}, val={len(X_va)}, test={len(X_te)} "
        f"(total {len(X_tr)+len(X_va)+len(X_te)})"
    )
    return X_tr, y_tr, X_va, y_va, X_te, y_te


def remove_nan_sequences(
    X: np.ndarray, y: np.ndarray, split_name: str
) -> Tuple[np.ndarray, np.ndarray]:
    mask = ~np.isnan(X).any(axis=(1, 2))
    removed = (~mask).sum()
    if removed:
        logger.warning(f"  {split_name}: removed {removed} NaN sequences")
    return X[mask], y[mask]


# ──────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest dynamic 10gb dataset into NPZ")
    parser.add_argument("--dry-run",         action="store_true", help="Scan only, no extraction")
    parser.add_argument("--limit",           type=int, default=0, help="Process at most N videos (debug)")
    parser.add_argument("--min-hand-ratio",  type=float, default=0.25, help="Min fraction of frames with hands (default 0.25)")
    parser.add_argument("--no-backup",       action="store_true", help="Skip backup of existing NPZ")
    args = parser.parse_args()

    # ── Load label map ────────────────────────────────────────────────────
    label_to_idx, idx_to_label = load_label_map(LABEL_MAP)
    num_classes = len(idx_to_label)
    logger.info(f"Label map loaded: {num_classes} classes")
    for lbl in FOLDER_TO_LABEL.values():
        assert lbl in label_to_idx, f"Label '{lbl}' missing from label map!"
        logger.info(f"  {lbl} → class {label_to_idx[lbl]}")

    # ── Collect video paths ───────────────────────────────────────────────
    logger.info(f"\nScanning: {SOURCE_DIR}")
    videos = collect_videos(SOURCE_DIR)
    logger.info(f"Found {len(videos)} base recordings across {len(FOLDER_TO_LABEL)} classes")

    # Print per-class / per-split counts
    from collections import Counter
    split_counter: Counter = Counter()
    class_counter: Counter = Counter()
    for _, label, signer_id in videos:
        split_counter[SIGNER_SPLIT[signer_id]] += 1
        class_counter[label] += 1
    logger.info("  Per-class: " + ", ".join(f"{k}={v}" for k, v in sorted(class_counter.items())))
    logger.info("  Per-split: " + ", ".join(f"{k}={v}" for k, v in sorted(split_counter.items())))

    if args.dry_run:
        logger.info("\nDry run — exiting without extraction.")
        return

    if args.limit:
        videos = videos[: args.limit]
        logger.info(f"Debug limit: processing {len(videos)} videos")

    # ── Backup existing NPZ ───────────────────────────────────────────────
    if EXISTING_NPZ.exists() and not args.no_backup:
        shutil.copy2(EXISTING_NPZ, BACKUP_NPZ)
        logger.info(f"Backed up existing NPZ to {BACKUP_NPZ.name}")

    # ── Load existing data ────────────────────────────────────────────────
    X_tr, y_tr, X_va, y_va, X_te, y_te = load_existing_npz(EXISTING_NPZ)

    # ── Initialise MediaPipe ──────────────────────────────────────────────
    logger.info(f"\nLoading MediaPipe Holistic task from: {TASK_PATH}")
    landmarker = HolisticLandmarkerWrapper(task_model_path=TASK_PATH)
    landmarker.initialize()
    logger.info("Landmarker ready.\n")

    # ── Extract sequences ─────────────────────────────────────────────────
    new_train_X, new_train_y = [], []
    new_val_X,   new_val_y   = [], []
    new_test_X,  new_test_y  = [], []

    ok = skipped = 0
    t0 = time.time()

    for i, (video_path, label, signer_id) in enumerate(videos, 1):
        class_idx = label_to_idx[label]
        split     = SIGNER_SPLIT[signer_id]
        eta_str   = ""
        if i > 1:
            elapsed = time.time() - t0
            eta     = elapsed / (i - 1) * (len(videos) - i + 1)
            eta_str = f"  ETA {eta/60:.1f} min"

        logger.info(
            f"[{i:3d}/{len(videos)}] {video_path.parent.name}/{video_path.name}"
            f"  label={label}({class_idx})  signer={signer_id}  split={split}{eta_str}"
        )

        seq = extract_sequence(video_path, landmarker, args.min_hand_ratio)
        if seq is None:
            skipped += 1
            continue

        ok += 1
        if split == "train":
            new_train_X.append(seq);  new_train_y.append(class_idx)
        elif split == "val":
            new_val_X.append(seq);    new_val_y.append(class_idx)
        else:
            new_test_X.append(seq);   new_test_y.append(class_idx)

    elapsed_total = time.time() - t0
    logger.info(
        f"\nExtraction done: {ok} ok, {skipped} skipped, "
        f"total time {elapsed_total/60:.1f} min"
    )

    landmarker.close()
    logger.info("Landmarker closed.")

    if ok == 0:
        logger.error("No sequences extracted — aborting without saving.")
        sys.exit(1)

    # ── Merge with existing data ──────────────────────────────────────────
    def merge(existing: np.ndarray, new_list: List[np.ndarray]) -> np.ndarray:
        if not new_list:
            return existing
        new_arr = np.stack(new_list, axis=0).astype(np.float32)
        if len(existing) == 0:
            return new_arr
        return np.concatenate([existing, new_arr], axis=0)

    def merge_y(existing: np.ndarray, new_list: List[int]) -> np.ndarray:
        if not new_list:
            return existing
        new_arr = np.array(new_list, dtype=np.int64)
        if len(existing) == 0:
            return new_arr
        return np.concatenate([existing, new_arr], axis=0)

    X_tr = merge(X_tr, new_train_X);  y_tr = merge_y(y_tr, new_train_y)
    X_va = merge(X_va, new_val_X);    y_va = merge_y(y_va, new_val_y)
    X_te = merge(X_te, new_test_X);   y_te = merge_y(y_te, new_test_y)

    # ── Sanitise NaNs ─────────────────────────────────────────────────────
    X_tr, y_tr = remove_nan_sequences(X_tr, y_tr, "train")
    X_va, y_va = remove_nan_sequences(X_va, y_va, "val")
    X_te, y_te = remove_nan_sequences(X_te, y_te, "test")

    # ── Print final split summary ─────────────────────────────────────────
    total = len(X_tr) + len(X_va) + len(X_te)
    logger.info(f"\nFinal dataset  ({num_classes} classes)")
    logger.info(f"  train : {len(X_tr):5d} sequences")
    logger.info(f"  val   : {len(X_va):5d} sequences")
    logger.info(f"  test  : {len(X_te):5d} sequences")
    logger.info(f"  total : {total:5d} sequences")

    # ── Save NPZ ──────────────────────────────────────────────────────────
    EXISTING_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        EXISTING_NPZ,
        X_train=X_tr, y_train=y_tr,
        X_val=X_va,   y_val=y_va,
        X_test=X_te,  y_test=y_te,
    )
    size_mb = EXISTING_NPZ.stat().st_size / 1_048_576
    logger.info(f"\nSaved: {EXISTING_NPZ}  ({size_mb:.1f} MB)")

    # ── Per-class counts in final dataset ─────────────────────────────────
    all_y = np.concatenate([y_tr, y_va, y_te])
    unique, counts = np.unique(all_y, return_counts=True)
    logger.info("\nPer-class sequence counts (all splits combined):")
    for idx, cnt in zip(unique, counts):
        lbl = idx_to_label.get(int(idx), f"class_{idx}")
        logger.info(f"  [{idx:2d}] {lbl:<25s} {cnt:4d}")

    logger.info("\nDone. Next step:")
    logger.info("  .venv\\Scripts\\python.exe -m training.train_unified_dynamic_bilstm --epochs 120")


if __name__ == "__main__":
    main()
