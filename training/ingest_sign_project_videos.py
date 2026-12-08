"""
SETU — Step 1: Ingest sign project MP4 videos into the dynamic master dataset.

Scans data/raw/dynamic/amrita_50word_videos/ for all 49 class folders,
extracts (20, 316) feature sequences from each MP4 using MediaPipe Holistic,
merges with existing isl_dynamic_master_53class.npz, and saves the expanded dataset.

Usage:
    python training/ingest_sign_project_videos.py
    python training/ingest_sign_project_videos.py --dry-run
    python training/ingest_sign_project_videos.py --min-hand-ratio 0.3
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.services.vision import HolisticLandmarkerWrapper
from training.feature_extractor import FeatureExtractor158

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("SETU.IngestSignProject")

# ── Paths ─────────────────────────────────────────────────────────────────────
SIGN_PROJECT_DIR = ROOT_DIR / "data" / "raw" / "dynamic" / "amrita_50word_videos"
EXISTING_NPZ     = ROOT_DIR / "data" / "processed" / "dynamic" / "isl_dynamic_53class.npz"
BACKUP_NPZ       = ROOT_DIR / "data" / "processed" / "isl_dynamic_master_53class_pre_step1.npz.bak"
LABEL_MAP_PATH   = ROOT_DIR / "models" / "metadata" / "dynamic_master_label_map.json"
TASK_PATH        = ROOT_DIR / "models" / "tasks" / "holistic_landmarker.task"

# ── Constants ─────────────────────────────────────────────────────────────────
NUM_FRAMES  = 20    # sequence length expected by train_unified_dynamic_bilstm.py
FEATURE_DIM = 158   # per-frame holistic features
TOTAL_DIM   = 316   # 158 position + 158 velocity

# ── Folder name → canonical label ─────────────────────────────────────────────
# Strip leading "NN." from folder name to get the key below
FOLDER_TO_LABEL: Dict[str, str] = {
    "bird":          "bird",
    "black":         "black",
    "cat":           "cat",
    "cow":           "cow",
    "dog":           "dog",
    "fish":          "fish",
    "goodmorning":   "good_morning",
    "grey":          "grey",
    "hello":         "hello",
    "youareperfect": "you_are_perfect",
    "monsoon":       "monsoon",
    "afternoon":     "afternoon",
    "angry":         "angry",
    "bad":           "bad",
    "boy":           "boy",
    "eat":           "eat",
    "friend":        "friend",
    "drinking":      "drinking",
    "girl":          "girl",
    "brother":       "brother",
    "good":          "good",
    "father":        "father",
    "evening":       "evening",
    "help":          "help",
    "mother":        "mother",
    "name":          "name",
    "night":         "night",
    "music":         "music",
    "nose":          "nose",
    "sleep":         "sleep",
    "sit":           "sit",
    "sorry":         "sorry",
    "stand":         "stand",
    "stop":          "stop",
    "student":       "student",
    "study":         "study",
    "teacher":       "teacher",
    "thankyou":      "thank_you",
    "today":         "today",
    "tommorow":      "tomorrow",
    "welcome":       "welcome",
    "work":          "work",
    "yesterday":     "yesterday",
    "teeth":         "teeth",
    "hand":          "hand",
    "write":         "write",
    "umberlla":      "umbrella",
    "ring":          "ring",
    "power":         "power",
}


def load_label_map() -> Tuple[List[str], Dict[str, int]]:
    """Load canonical class list and label→index mapping."""
    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        lm = json.load(f)
    return lm["classes"], lm["label_to_idx"]


def folder_name_to_label(folder_name: str) -> Optional[str]:
    """Convert '7.goodmorning' → 'good_morning'. Strip leading digits+dot first."""
    parts = folder_name.split(".", 1)
    raw_key = parts[1].strip().lower() if len(parts) == 2 else folder_name.lower()
    return FOLDER_TO_LABEL.get(raw_key)


def extract_sequence_from_video(
    video_path: Path,
    landmarker: HolisticLandmarkerWrapper,
    min_hand_ratio: float = 0.25,
) -> Optional[np.ndarray]:
    """
    Extract a (20, 316) feature sequence from an MP4.

    1. Read all frames with cv2
    2. Run each frame through HolisticLandmarkerWrapper → FeatureExtractor158 → 158-D
    3. Resample to exactly 20 frames
    4. Compute velocity: vel[t] = (pos[t] - pos[t-1]) * 30.0
    5. Concatenate position + velocity → (20, 316)

    Returns None if fewer than min_hand_ratio frames have hands detected.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logger.warning("Could not open: %s", video_path.name)
        return None

    raw_frames: List[np.ndarray] = []
    frames_with_hands = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            result = landmarker.detect(frame)
            vec = FeatureExtractor158.extract_from_mediapipe_result(result)
            # Presence flags: index 146 = right hand, 147 = left hand
            if vec[146] == 1.0 or vec[147] == 1.0:
                frames_with_hands += 1
            raw_frames.append(vec)
    finally:
        cap.release()

    total = len(raw_frames)
    if total == 0:
        return None

    hand_ratio = frames_with_hands / total
    if hand_ratio < min_hand_ratio:
        logger.debug(
            "Skip %s — hand ratio %.2f < %.2f",
            video_path.name, hand_ratio, min_hand_ratio,
        )
        return None

    # Resample to exactly NUM_FRAMES=20
    raw_arr = np.array(raw_frames, dtype=np.float32)  # (T, 158)
    if total == NUM_FRAMES:
        pos = raw_arr
    elif total > NUM_FRAMES:
        indices = np.linspace(0, total - 1, NUM_FRAMES, dtype=int)
        pos = raw_arr[indices]
    else:
        pad = np.repeat(raw_arr[-1:], NUM_FRAMES - total, axis=0)
        pos = np.vstack([raw_arr, pad])  # (20, 158)

    # Velocity (dt = 1/30 s → multiply by 30)
    vel = np.zeros_like(pos)
    vel[1:] = (pos[1:] - pos[:-1]) * 30.0
    vel[0]  = vel[1]
    vel[:, 146:148] = 0.0   # zero presence flag deltas

    sequence = np.concatenate([pos, vel], axis=1)  # (20, 316)
    return sequence.astype(np.float32)


def scan_sign_project(dry_run: bool = False) -> Dict[str, List[Path]]:
    """Scan sign project directory. Returns {canonical_label: [mp4_path, ...]}."""
    result: Dict[str, List[Path]] = {}
    if not SIGN_PROJECT_DIR.exists():
        logger.error("Sign project directory not found: %s", SIGN_PROJECT_DIR)
        return result

    unknown = []
    for class_dir in sorted(SIGN_PROJECT_DIR.iterdir()):
        if not class_dir.is_dir():
            continue
        label = folder_name_to_label(class_dir.name)
        if label is None:
            unknown.append(class_dir.name)
            continue
        mp4s = sorted(class_dir.glob("*.mp4")) + sorted(class_dir.glob("*.MP4")) + sorted(class_dir.glob("*.mov")) + sorted(class_dir.glob("*.MOV"))
        if mp4s:
            result[label] = mp4s
            if dry_run:
                logger.info("  %-30s → '%-20s'  %d videos",
                            class_dir.name, label, len(mp4s))

    if unknown:
        logger.warning("Unknown folders (no label mapping): %s", unknown)

    return result


def ingest_sign_project(
    min_hand_ratio: float = 0.25,
    dry_run: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract sequences from all sign project MP4s. Returns (X_new, y_new)."""
    classes, label_to_idx = load_label_map()

    logger.info("Scanning: %s", SIGN_PROJECT_DIR)
    label_to_videos = scan_sign_project(dry_run=dry_run)
    total_videos = sum(len(v) for v in label_to_videos.values())
    logger.info("Found %d videos across %d classes", total_videos, len(label_to_videos))

    if dry_run:
        logger.info("[DRY RUN] Would process %d videos. Exiting.", total_videos)
        sys.exit(0)

    logger.info("Initializing MediaPipe Holistic from %s ...", TASK_PATH)
    landmarker = HolisticLandmarkerWrapper(task_model_path=TASK_PATH)
    landmarker.initialize()
    logger.info("Landmarker ready.")

    X_new: List[np.ndarray] = []
    y_new: List[int] = []
    skipped = 0
    t0 = time.time()

    for label, mp4_paths in sorted(label_to_videos.items()):
        if label not in label_to_idx:
            logger.warning("Label '%s' not in label map — skipping %d videos",
                           label, len(mp4_paths))
            skipped += len(mp4_paths)
            continue

        class_idx = label_to_idx[label]
        class_ok  = 0

        for mp4_path in mp4_paths:
            seq = extract_sequence_from_video(mp4_path, landmarker, min_hand_ratio)
            if seq is None:
                skipped += 1
                continue
            X_new.append(seq)
            y_new.append(class_idx)
            class_ok += 1

        logger.info("  %-22s — %d/%d extracted", label, class_ok, len(mp4_paths))

    landmarker.close()
    elapsed = time.time() - t0
    logger.info(
        "Extraction complete: %d sequences, %d skipped, %.1fs elapsed",
        len(X_new), skipped, elapsed,
    )

    if not X_new:
        raise RuntimeError(
            "No sequences extracted. Check MediaPipe task path and video quality."
        )

    return np.array(X_new, dtype=np.float32), np.array(y_new, dtype=np.int64)


def merge_and_save(
    X_new: np.ndarray,
    y_new: np.ndarray,
    seed: int = 42,
) -> None:
    """Back up existing NPZ, merge new sequences, regenerate splits, save."""
    classes, label_to_idx = load_label_map()
    classes_arr = np.array(classes, dtype=str)

    # Backup + load existing
    if EXISTING_NPZ.exists():
        shutil.copy2(EXISTING_NPZ, BACKUP_NPZ)
        logger.info("Backed up original to %s", BACKUP_NPZ.name)
        existing  = np.load(EXISTING_NPZ, allow_pickle=True)
        X_base    = existing["X"]   # (N_old, 20, 316)
        y_base    = existing["y"]   # (N_old,)
        logger.info("Existing dataset: %d sequences", len(X_base))
    else:
        X_base = np.empty((0, NUM_FRAMES, TOTAL_DIM), dtype=np.float32)
        y_base = np.empty((0,), dtype=np.int64)
        logger.info("No existing dataset — creating from scratch")

    # Merge
    X_merged = np.concatenate([X_base, X_new], axis=0)
    y_merged  = np.concatenate([y_base,  y_new],  axis=0)
    logger.info("Merged total: %d sequences", len(X_merged))

    # Per-class distribution
    logger.info("Per-class counts after merge:")
    unique, counts = np.unique(y_merged, return_counts=True)
    for idx, cnt in zip(unique, counts):
        logger.info("  %2d  %-22s  %d", int(idx), classes[int(idx)], cnt)

    # Stratified 80/10/10 split
    n = len(X_merged)
    indices = np.arange(n)
    idx_train, idx_rest = train_test_split(
        indices, test_size=0.20, stratify=y_merged, random_state=seed
    )
    idx_val, idx_test = train_test_split(
        idx_rest, test_size=0.50, stratify=y_merged[idx_rest], random_state=seed
    )
    splits = np.empty(n, dtype="<U10")
    splits[idx_train] = "train"
    splits[idx_val]   = "val"
    splits[idx_test]  = "test"
    logger.info(
        "Split — train: %d  val: %d  test: %d",
        len(idx_train), len(idx_val), len(idx_test),
    )

    # Save
    EXISTING_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        EXISTING_NPZ,
        X=X_merged,
        y=y_merged,
        splits=splits,
        classes=classes_arr,
    )
    size_mb = EXISTING_NPZ.stat().st_size / 1_048_576
    logger.info("Saved: %s  (%.1f MB)", EXISTING_NPZ.name, size_mb)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest sign project MP4s into the dynamic master dataset"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Count videos per class without extracting features",
    )
    parser.add_argument(
        "--min-hand-ratio", type=float, default=0.25,
        help="Minimum fraction of frames with hands detected (default: 0.25)",
    )
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("SETU — Step 1: Ingest Sign Project Videos")
    logger.info("=" * 60)
    logger.info("Source : %s", SIGN_PROJECT_DIR)
    logger.info("Target : %s", EXISTING_NPZ)
    logger.info("=" * 60)

    X_new, y_new = ingest_sign_project(
        min_hand_ratio=args.min_hand_ratio,
        dry_run=args.dry_run,
    )

    merge_and_save(X_new, y_new)

    logger.info("")
    logger.info("Step 1 complete. Retrain the dynamic model with:")
    logger.info("  python training/train_unified_dynamic_bilstm.py")


if __name__ == "__main__":
    main()
