"""
SETU – Ingest 'NOT YET' extracted videos for 14 classes that already
exist in the 54-class label map.

No new classes are added.  Each matched sign gets additional sequences
from the NOT YET dataset, improving model accuracy for those classes.

Matched classes (14):
  today, tomorrow, yesterday, afternoon, evening, night,
  mother, father, brother, boy, girl, friend, i, you

Source  : data/raw/dynamic/NOT YET/extracted/
Target  : data/processed/dynamic/isl_dynamic_53class.npz
Format  : new split format  (X_train/y_train/X_val/y_val/X_test/y_test)

Folder naming convention: "NN. SignName"  (e.g. "73. Today", "40. I")
The numeric prefix is stripped before matching.

Usage:
    python -m training.ingest_not_yet_videos
    python -m training.ingest_not_yet_videos --dry-run
"""
from __future__ import annotations

import argparse
import json
import logging
import os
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
logger = logging.getLogger("SETU.IngestNotYet")

# ── Paths ──────────────────────────────────────────────────────────────────
TASK_PATH      = ROOT_DIR / "models" / "tasks" / "holistic_landmarker.task"
NPZ_PATH       = ROOT_DIR / "data" / "processed" / "dynamic" / "isl_dynamic_53class.npz"
NPZ_BAK        = ROOT_DIR / "data" / "processed" / "dynamic" / "isl_dynamic_53class_pre_not_yet.npz.bak"
LABEL_MAP_PATH = ROOT_DIR / "models" / "metadata" / "dynamic_master_label_map.json"
EXTRACTED_ROOT = ROOT_DIR / "data" / "raw" / "dynamic" / "NOT YET" / "extracted"

# ── Feature constants ──────────────────────────────────────────────────────
SEQ_LEN     = 20
FEATURE_DIM = 158
TOTAL_DIM   = 316   # 158 position + 158 velocity

# ── Sign folder name → canonical label ────────────────────────────────────
# Keys are matched case-insensitively against the stripped folder name
# (after removing the "NN. " numeric prefix).
SIGN_TO_LABEL: Dict[str, str] = {
    "Today":     "today",
    "Tomorrow":  "tomorrow",
    "Yesterday": "yesterday",
    "Afternoon": "afternoon",
    "Evening":   "evening",
    "Night":     "night",
    "Mother":    "mother",
    "Father":    "father",
    "Brother":   "brother",
    "Boy":       "boy",
    "Girl":      "girl",
    "Friend":    "friend",
    "I":         "i",
    "you":       "you",
}

# Build a lowercase lookup for case-insensitive matching
_SIGN_LOWER: Dict[str, str] = {k.lower(): v for k, v in SIGN_TO_LABEL.items()}


def strip_numeric_prefix(folder_name: str) -> str:
    """Strip leading 'NN. ' prefix from a folder name.

    '73. Today' → 'Today'
    '40. I'     → 'I'
    'Today'     → 'Today'  (no prefix, returned unchanged)
    """
    if ". " in folder_name:
        parts = folder_name.split(". ", maxsplit=1)
        if parts[0].isdigit():
            return parts[1]
    return folder_name


def folder_to_label(folder_name: str) -> Optional[str]:
    """Return canonical label for a folder, or None if not in the map."""
    sign_name = strip_numeric_prefix(folder_name)
    return _SIGN_LOWER.get(sign_name.lower())


# ──────────────────────────────────────────────────────────────────────────
# Load / save NPZ  (supports both old and new split formats)
# ──────────────────────────────────────────────────────────────────────────

def load_npz(
    path: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    empty_x = np.zeros((0, SEQ_LEN, TOTAL_DIM), dtype=np.float32)
    empty_y = np.zeros((0,),                     dtype=np.int64)

    if not path.exists():
        logger.info("No existing NPZ — starting fresh")
        return empty_x, empty_y, empty_x.copy(), empty_y.copy(), empty_x.copy(), empty_y.copy()

    data = np.load(path, allow_pickle=True)

    if "X_train" in data:
        # New split format
        X_tr = data["X_train"].astype(np.float32)
        y_tr = data["y_train"].astype(np.int64)
        X_va = data["X_val"].astype(np.float32)
        y_va = data["y_val"].astype(np.int64)
        X_te = data["X_test"].astype(np.float32)
        y_te = data["y_test"].astype(np.int64)
    elif "X" in data:
        # Old flat format — convert
        X_all  = data["X"].astype(np.float32)
        y_all  = data["y"].astype(np.int64)
        splits = data["splits"]
        X_tr = X_all[splits == "train"]; y_tr = y_all[splits == "train"]
        X_va = X_all[splits == "val"];   y_va = y_all[splits == "val"]
        X_te = X_all[splits == "test"];  y_te = y_all[splits == "test"]
        logger.info("Converted old-format NPZ (X/y/splits → X_train/...)")
    else:
        logger.error("Unknown NPZ format, keys: %s", list(data.keys()))
        sys.exit(1)

    logger.info(
        "Loaded existing NPZ: train=%d val=%d test=%d (total=%d)",
        len(X_tr), len(X_va), len(X_te), len(X_tr) + len(X_va) + len(X_te),
    )
    return X_tr, y_tr, X_va, y_va, X_te, y_te


def remove_nan_sequences(
    X: np.ndarray, y: np.ndarray, split_name: str
) -> Tuple[np.ndarray, np.ndarray]:
    mask    = ~np.isnan(X).any(axis=(1, 2))
    removed = int((~mask).sum())
    if removed:
        logger.warning("%s: removed %d NaN sequences", split_name, removed)
    return X[mask], y[mask]


# ──────────────────────────────────────────────────────────────────────────
# Video scanning
# ──────────────────────────────────────────────────────────────────────────

def collect_videos(extracted_root: Path) -> Dict[str, List[Path]]:
    """Walk EXTRACTED_ROOT and return {canonical_label: [video_path, ...]}."""
    result: Dict[str, List[Path]] = {}

    for dirpath, dirnames, filenames in os.walk(str(extracted_root)):
        dir_name = os.path.basename(dirpath)
        label    = folder_to_label(dir_name)
        if label is None:
            continue

        # Only direct children of this matched directory
        video_files: List[Path] = []
        for fname in filenames:
            if fname.lower().endswith(".mov") or fname.lower().endswith(".mp4"):
                video_files.append(Path(dirpath) / fname)

        if video_files:
            result.setdefault(label, []).extend(sorted(video_files))

    return result


# ──────────────────────────────────────────────────────────────────────────
# Feature extraction  (mirrors ingest_dynamic_10gb.py exactly)
# ──────────────────────────────────────────────────────────────────────────

def extract_sequence(
    video_path: Path,
    landmarker: HolisticLandmarkerWrapper,
    min_hand_ratio: float = 0.25,
) -> Optional[np.ndarray]:
    """
    Read every frame of `video_path`, extract 158-d position features per frame,
    resample to SEQ_LEN=20, compute velocity, concat → (20, 316) float32.
    Returns None if video cannot be opened or has insufficient hand detections.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.warning("    cannot open: %s", video_path.name)
        return None

    raw_frames: List[np.ndarray] = []
    hand_frames = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            result = landmarker.detect(frame)                               # BGR frame, as-is
            vec    = FeatureExtractor158.extract_from_mediapipe_result(result)  # (158,)
            # Presence flags: index 146 = right hand, 147 = left hand
            if vec[146] == 1.0 or vec[147] == 1.0:
                hand_frames += 1
            raw_frames.append(vec)
    finally:
        cap.release()

    total = len(raw_frames)
    if total == 0:
        logger.warning("    zero frames: %s", video_path.name)
        return None

    hand_ratio = hand_frames / total
    if hand_ratio < min_hand_ratio:
        logger.warning(
            "    low hand ratio %.2f (%d/%d): %s",
            hand_ratio, hand_frames, total, video_path.name,
        )
        return None

    raw_arr = np.array(raw_frames, dtype=np.float32)   # (T, 158)

    # Resample to exactly SEQ_LEN frames
    if total == SEQ_LEN:
        pos = raw_arr
    elif total > SEQ_LEN:
        indices = np.linspace(0, total - 1, SEQ_LEN, dtype=int)
        pos     = raw_arr[indices]
    else:
        pad = np.repeat(raw_arr[-1:], SEQ_LEN - total, axis=0)
        pos = np.vstack([raw_arr, pad])                # (SEQ_LEN, 158)

    # Velocity (dt = 1/30 s → multiply by 30)
    vel         = np.zeros_like(pos)
    vel[1:]     = (pos[1:] - pos[:-1]) * 30.0
    vel[0]      = vel[1]
    vel[:, 146:148] = 0.0   # zero presence flag deltas

    sequence = np.concatenate([pos, vel], axis=1)      # (SEQ_LEN, 316)
    return sequence.astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest NOT YET extracted videos into the dynamic master NPZ"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Scan folders and report video counts only; do not extract or modify NPZ",
    )
    args = parser.parse_args()

    # ── Load label map ────────────────────────────────────────────────────
    with open(LABEL_MAP_PATH) as f:
        lm = json.load(f)
    label_to_idx: Dict[str, int] = lm["label_to_idx"]
    idx_to_label: Dict[int, str] = {int(k): v for k, v in lm["idx_to_label"].items()}
    num_classes = len(idx_to_label)
    logger.info("Label map loaded: %d classes", num_classes)

    # ── Validate all 14 canonical labels exist in the label map ──────────
    for sign_name, canonical in sorted(SIGN_TO_LABEL.items()):
        assert canonical in label_to_idx, (
            f"Label '{canonical}' (from sign '{sign_name}') is missing from "
            f"dynamic_master_label_map.json — cannot proceed."
        )
    logger.info("All 14 canonical labels validated in label map.")

    # ── Scan EXTRACTED_ROOT ───────────────────────────────────────────────
    logger.info("Scanning: %s", EXTRACTED_ROOT)
    label_to_videos = collect_videos(EXTRACTED_ROOT)

    total_videos = sum(len(v) for v in label_to_videos.values())
    logger.info("Matched %d classes, %d video files:", len(label_to_videos), total_videos)
    for label in sorted(label_to_videos):
        logger.info(
            "  %-22s  %d videos  (class %d)",
            label, len(label_to_videos[label]), label_to_idx[label],
        )

    if args.dry_run:
        logger.info("\nDry run — exiting without extraction.")
        return

    if total_videos == 0:
        logger.error("No video files found under %s — aborting.", EXTRACTED_ROOT)
        sys.exit(1)

    # ── Backup existing NPZ ───────────────────────────────────────────────
    if NPZ_PATH.exists():
        shutil.copy2(NPZ_PATH, NPZ_BAK)
        logger.info("Backed up existing NPZ to %s", NPZ_BAK.name)

    # ── Load existing data ────────────────────────────────────────────────
    X_tr, y_tr, X_va, y_va, X_te, y_te = load_npz(NPZ_PATH)

    # ── Initialise MediaPipe ──────────────────────────────────────────────
    logger.info("\nLoading MediaPipe Holistic task from: %s", TASK_PATH)
    landmarker = HolisticLandmarkerWrapper(task_model_path=str(TASK_PATH))
    landmarker.initialize()
    logger.info("Landmarker ready.\n")

    # ── Extract sequences, grouped by class ──────────────────────────────
    all_new_X: List[np.ndarray] = []
    all_new_y: List[int]        = []

    t0 = time.time()

    for label in sorted(label_to_videos):
        class_idx = label_to_idx[label]
        videos    = label_to_videos[label]
        ok        = 0
        skip      = 0

        for video_path in videos:
            seq = extract_sequence(video_path, landmarker)
            if seq is None:
                skip += 1
                continue
            all_new_X.append(seq)
            all_new_y.append(class_idx)
            ok += 1

        logger.info(
            "  %-22s  found=%d  extracted=%d  skipped=%d",
            label, len(videos), ok, skip,
        )

    landmarker.close()
    logger.info("Landmarker closed.")

    total_extracted = len(all_new_X)
    total_skipped   = sum(len(v) for v in label_to_videos.values()) - total_extracted
    logger.info(
        "\nExtraction done: %d extracted, %d skipped, %.1f min",
        total_extracted, total_skipped, (time.time() - t0) / 60,
    )

    if total_extracted == 0:
        logger.error("No sequences extracted — aborting without saving.")
        sys.exit(1)

    # ── Split new sequences 80 / 10 / 10 (stratified) ────────────────────
    from sklearn.model_selection import train_test_split

    new_X_arr = np.array(all_new_X, dtype=np.float32)
    new_y_arr = np.array(all_new_y, dtype=np.int64)

    idx_all = np.arange(len(new_X_arr))
    idx_tr, idx_rest = train_test_split(
        idx_all, test_size=0.20, stratify=new_y_arr, random_state=42
    )
    idx_va, idx_te = train_test_split(
        idx_rest, test_size=0.50, stratify=new_y_arr[idx_rest], random_state=42
    )

    logger.info(
        "New sequences split: train=%d val=%d test=%d",
        len(idx_tr), len(idx_va), len(idx_te),
    )

    # ── Merge with existing splits ────────────────────────────────────────
    X_tr = np.concatenate([X_tr, new_X_arr[idx_tr]], axis=0)
    y_tr = np.concatenate([y_tr, new_y_arr[idx_tr]], axis=0)
    X_va = np.concatenate([X_va, new_X_arr[idx_va]], axis=0)
    y_va = np.concatenate([y_va, new_y_arr[idx_va]], axis=0)
    X_te = np.concatenate([X_te, new_X_arr[idx_te]], axis=0)
    y_te = np.concatenate([y_te, new_y_arr[idx_te]], axis=0)

    # ── Sanitise NaNs ─────────────────────────────────────────────────────
    X_tr, y_tr = remove_nan_sequences(X_tr, y_tr, "train")
    X_va, y_va = remove_nan_sequences(X_va, y_va, "val")
    X_te, y_te = remove_nan_sequences(X_te, y_te, "test")

    total = len(X_tr) + len(X_va) + len(X_te)
    logger.info(
        "\nFinal dataset (%d classes): train=%d val=%d test=%d total=%d",
        num_classes, len(X_tr), len(X_va), len(X_te), total,
    )

    # ── Save NPZ ──────────────────────────────────────────────────────────
    NPZ_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        NPZ_PATH,
        X_train=X_tr, y_train=y_tr,
        X_val=X_va,   y_val=y_va,
        X_test=X_te,  y_test=y_te,
    )
    size_mb = NPZ_PATH.stat().st_size / 1_048_576
    logger.info("Saved: %s  (%.1f MB)", NPZ_PATH.name, size_mb)

    logger.info("\nNext step:")
    logger.info("  .venv\\Scripts\\python.exe -m training.train_unified_dynamic_bilstm --epochs 120")


if __name__ == "__main__":
    main()
