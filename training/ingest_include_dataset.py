"""
SETU — Step 2: Download and ingest AI4Bharat INCLUDE dataset.

Downloads the INCLUDE-50 sign language dataset from Zenodo (1.5 GB),
extracts (20, 316) sequences from videos matching our 53-class label map,
and merges them into isl_dynamic_master_53class.npz.

Usage:
    # Download INCLUDE-50 (~1.5 GB, 50 classes) and ingest:
    python training/ingest_include_dataset.py

    # Download full 263-class INCLUDE (~15 GB):
    python training/ingest_include_dataset.py --full

    # Use an already-extracted local directory (skip download):
    python training/ingest_include_dataset.py --local path/to/INCLUDE/

    # Dry-run — show matched classes without extracting:
    python training/ingest_include_dataset.py --dry-run

    # Limit samples per class (useful for quick test):
    python training/ingest_include_dataset.py --max-per-class 50

INCLUDE dataset citation:
    Sridhar, A. et al. "INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition"
    ACM MM 2020. https://zenodo.org/record/4010759
    License: CC BY 4.0
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
import urllib.request
import zipfile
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
logger = logging.getLogger("SETU.IngestINCLUDE")

# ── Paths ─────────────────────────────────────────────────────────────────────
INCLUDE_RAW_DIR = ROOT_DIR / "data" / "raw" / "INCLUDE"
EXISTING_NPZ    = ROOT_DIR / "data" / "processed" / "dynamic" / "isl_dynamic_53class.npz"
BACKUP_NPZ      = ROOT_DIR / "data" / "processed" / "isl_dynamic_master_53class_pre_include.npz.bak"
LABEL_MAP_PATH  = ROOT_DIR / "models" / "metadata" / "dynamic_master_label_map.json"
TASK_PATH       = ROOT_DIR / "models" / "tasks" / "holistic_landmarker.task"

# ── Constants ─────────────────────────────────────────────────────────────────
NUM_FRAMES  = 20
FEATURE_DIM = 158
TOTAL_DIM   = 316

# ── Zenodo download URLs ───────────────────────────────────────────────────────
INCLUDE50_URL    = "https://zenodo.org/record/4010759/files/include50.zip"
INCLUDE_FULL_URL = "https://zenodo.org/record/4010759/files/INCLUDE.zip"

# ── INCLUDE folder name → SETU canonical label ────────────────────────────────
# INCLUDE uses English word labels; map to our exact class names.
INCLUDE_TO_SETU: Dict[str, str] = {
    "bird":           "bird",
    "black":          "black",
    "cat":            "cat",
    "cow":            "cow",
    "dog":            "dog",
    "fish":           "fish",
    "good morning":   "good_morning",
    "good_morning":   "good_morning",
    "goodmorning":    "good_morning",
    "grey":           "grey",
    "hello":          "hello",
    "you are perfect":"you_are_perfect",
    "you_are_perfect":"you_are_perfect",
    "youareperfect":  "you_are_perfect",
    "monsoon":        "monsoon",
    "afternoon":      "afternoon",
    "angry":          "angry",
    "bad":            "bad",
    "boy":            "boy",
    "eat":            "eat",
    "friend":         "friend",
    "drinking":       "drinking",
    "drink":          "drinking",
    "girl":           "girl",
    "brother":        "brother",
    "good":           "good",
    "father":         "father",
    "evening":        "evening",
    "help":           "help",
    "mother":         "mother",
    "name":           "name",
    "night":          "night",
    "music":          "music",
    "nose":           "nose",
    "sleep":          "sleep",
    "sit":            "sit",
    "sorry":          "sorry",
    "stand":          "stand",
    "stop":           "stop",
    "student":        "student",
    "study":          "study",
    "teacher":        "teacher",
    "thank you":      "thank_you",
    "thank_you":      "thank_you",
    "thankyou":       "thank_you",
    "today":          "today",
    "tomorrow":       "tomorrow",
    "tommorow":       "tomorrow",
    "welcome":        "welcome",
    "work":           "work",
    "yesterday":      "yesterday",
    "teeth":          "teeth",
    "hand":           "hand",
    "write":          "write",
    "umbrella":       "umbrella",
    "umberlla":       "umbrella",
    "ring":           "ring",
    "power":          "power",
    "namaste":        "namaste",
    "i":              "i",
    "you":            "you",
}


def load_label_map() -> Tuple[List[str], Dict[str, int]]:
    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        lm = json.load(f)
    return lm["classes"], lm["label_to_idx"]


def download_with_progress(url: str, dest: Path) -> None:
    """Download a file showing MB progress."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading: %s", url)
    logger.info("Saving to  : %s", dest)

    _last_pct: List[int] = [-1]

    def reporthook(block_num: int, block_size: int, total_size: int) -> None:
        downloaded = block_num * block_size
        if total_size > 0:
            pct = min(100, int(downloaded / total_size * 100))
            if pct != _last_pct[0] and pct % 5 == 0:
                _last_pct[0] = pct
                mb_done  = downloaded / 1_048_576
                mb_total = total_size / 1_048_576
                logger.info("  %3d%%  %.1f / %.1f MB", pct, mb_done, mb_total)
        else:
            mb = downloaded / 1_048_576
            if int(mb) % 50 == 0 and mb > 0:
                logger.info("  %.0f MB downloaded...", mb)

    urllib.request.urlretrieve(url, str(dest), reporthook)
    mb = dest.stat().st_size / 1_048_576
    logger.info("Download complete: %.1f MB saved to %s", mb, dest.name)


def find_include_videos(include_root: Path) -> Dict[str, List[Path]]:
    """
    Scan extracted INCLUDE directory for videos.
    INCLUDE structure: include_root/CLASS_NAME/signer_id/video.avi
    or:                include_root/CLASS_NAME/video.avi
    Returns {setu_label: [video_path, ...]}
    """
    label_to_videos: Dict[str, List[Path]] = {}
    video_exts = {".mp4", ".avi", ".mov", ".webm", ".mkv"}

    for class_dir in sorted(include_root.iterdir()):
        if not class_dir.is_dir():
            continue

        raw_name = class_dir.name.strip().lower()
        setu_label = INCLUDE_TO_SETU.get(raw_name)

        if setu_label is None:
            # Try replacing underscores with spaces
            setu_label = INCLUDE_TO_SETU.get(raw_name.replace("_", " "))

        if setu_label is None:
            continue  # Not in our vocabulary

        videos: List[Path] = []
        for ext in video_exts:
            videos.extend(class_dir.rglob(f"*{ext}"))
            videos.extend(class_dir.rglob(f"*{ext.upper()}"))

        if videos:
            if setu_label not in label_to_videos:
                label_to_videos[setu_label] = []
            label_to_videos[setu_label].extend(sorted(set(videos)))

    return label_to_videos


def extract_sequence_from_video(
    video_path: Path,
    landmarker: HolisticLandmarkerWrapper,
    min_hand_ratio: float = 0.20,
) -> Optional[np.ndarray]:
    """Extract (20, 316) sequence from a video. Returns None if quality too low."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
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
            if vec[146] == 1.0 or vec[147] == 1.0:
                frames_with_hands += 1
            raw_frames.append(vec)
    finally:
        cap.release()

    total = len(raw_frames)
    if total == 0:
        return None
    if frames_with_hands / total < min_hand_ratio:
        return None

    # Resample to 20 frames
    raw_arr = np.array(raw_frames, dtype=np.float32)
    if total == NUM_FRAMES:
        pos = raw_arr
    elif total > NUM_FRAMES:
        idx = np.linspace(0, total - 1, NUM_FRAMES, dtype=int)
        pos = raw_arr[idx]
    else:
        pad = np.repeat(raw_arr[-1:], NUM_FRAMES - total, axis=0)
        pos = np.vstack([raw_arr, pad])

    # Velocity (dt = 1/30 s)
    vel = np.zeros_like(pos)
    vel[1:] = (pos[1:] - pos[:-1]) * 30.0
    vel[0]  = vel[1]
    vel[:, 146:148] = 0.0

    return np.concatenate([pos, vel], axis=1).astype(np.float32)


def ingest_include(
    include_root: Path,
    min_hand_ratio: float = 0.20,
    dry_run: bool = False,
    max_per_class: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract sequences from matched INCLUDE videos. Returns (X_new, y_new)."""
    classes, label_to_idx = load_label_map()

    logger.info("Scanning INCLUDE directory: %s", include_root)
    label_to_videos = find_include_videos(include_root)

    matched = len(label_to_videos)
    total   = sum(len(v) for v in label_to_videos.values())
    logger.info("Matched %d / 53 classes, %d total videos", matched, total)

    logger.info("Class breakdown:")
    for label, vids in sorted(label_to_videos.items()):
        logger.info("  %-22s  %d videos", label, len(vids))

    if dry_run:
        logger.info("[DRY RUN] Would process %d videos. Exiting.", total)
        sys.exit(0)

    logger.info("Initializing MediaPipe Holistic landmarker...")
    landmarker = HolisticLandmarkerWrapper(task_model_path=TASK_PATH)
    landmarker.initialize()
    logger.info("Landmarker ready.")

    X_new: List[np.ndarray] = []
    y_new: List[int] = []
    skipped = 0
    t0 = time.time()

    for label, mp4_paths in sorted(label_to_videos.items()):
        if label not in label_to_idx:
            logger.warning("'%s' not in label map — skipping", label)
            skipped += len(mp4_paths)
            continue

        class_idx  = label_to_idx[label]
        to_process = mp4_paths[:max_per_class] if max_per_class else mp4_paths
        ok = 0

        for vp in to_process:
            seq = extract_sequence_from_video(vp, landmarker, min_hand_ratio)
            if seq is None:
                skipped += 1
                continue
            X_new.append(seq)
            y_new.append(class_idx)
            ok += 1

        logger.info("  %-22s — %d/%d extracted", label, ok, len(to_process))

    landmarker.close()
    logger.info(
        "Done: %d extracted, %d skipped, %.1fs elapsed",
        len(X_new), skipped, time.time() - t0,
    )

    if not X_new:
        raise RuntimeError(
            "No sequences extracted. Check INCLUDE directory structure and video quality."
        )

    return np.array(X_new, dtype=np.float32), np.array(y_new, dtype=np.int64)


def merge_and_save(X_new: np.ndarray, y_new: np.ndarray, seed: int = 42) -> None:
    """Merge new sequences with existing NPZ and save."""
    classes, label_to_idx = load_label_map()
    classes_arr = np.array(classes, dtype=str)

    if EXISTING_NPZ.exists():
        shutil.copy2(EXISTING_NPZ, BACKUP_NPZ)
        logger.info("Backed up existing NPZ to %s", BACKUP_NPZ.name)
        existing = np.load(EXISTING_NPZ, allow_pickle=True)
        X_base   = existing["X"]
        y_base   = existing["y"]
        logger.info("Existing: %d sequences", len(X_base))
    else:
        X_base = np.empty((0, NUM_FRAMES, TOTAL_DIM), dtype=np.float32)
        y_base = np.empty((0,), dtype=np.int64)
        logger.info("No existing dataset — creating from scratch")

    X_merged = np.concatenate([X_base, X_new], axis=0)
    y_merged  = np.concatenate([y_base,  y_new],  axis=0)
    logger.info("Merged total: %d sequences", len(X_merged))

    # Per-class counts
    logger.info("Per-class distribution after merge:")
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

    EXISTING_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        EXISTING_NPZ,
        X=X_merged,
        y=y_merged,
        splits=splits,
        classes=classes_arr,
    )
    mb = EXISTING_NPZ.stat().st_size / 1_048_576
    logger.info("Saved: %s  (%.1f MB)", EXISTING_NPZ.name, mb)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and ingest AI4Bharat INCLUDE dataset"
    )
    parser.add_argument(
        "--full", action="store_true",
        help="Download full 263-class INCLUDE (~15 GB) instead of INCLUDE-50 (~1.5 GB)",
    )
    parser.add_argument(
        "--local", type=str, default=None,
        help="Path to already-extracted INCLUDE directory (skips download)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Show matched classes without extracting any features",
    )
    parser.add_argument(
        "--min-hand-ratio", type=float, default=0.20,
        help="Min fraction of frames with hands detected (default: 0.20)",
    )
    parser.add_argument(
        "--max-per-class", type=int, default=None,
        help="Max videos to process per class — useful for quick test runs",
    )
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("SETU — Step 2: Ingest INCLUDE Dataset")
    logger.info("=" * 60)

    if args.local:
        include_root = Path(args.local)
        if not include_root.exists():
            logger.error("Local path does not exist: %s", include_root)
            sys.exit(1)
        logger.info("Using local directory: %s", include_root)
    else:
        url      = INCLUDE_FULL_URL if args.full else INCLUDE50_URL
        zip_name = "INCLUDE.zip" if args.full else "include50.zip"
        zip_path = INCLUDE_RAW_DIR / zip_name
        extract_dir = INCLUDE_RAW_DIR / "extracted"

        if not zip_path.exists():
            download_with_progress(url, zip_path)
        else:
            logger.info("Zip already present: %s — skipping download", zip_path.name)

        if not extract_dir.exists() or not any(extract_dir.iterdir()):
            logger.info("Extracting %s ...", zip_path.name)
            extract_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_dir)
            logger.info("Extraction complete: %s", extract_dir)
        else:
            logger.info("Already extracted: %s", extract_dir)

        # Unwrap single top-level folder if present
        include_root = extract_dir
        subdirs = [d for d in extract_dir.iterdir() if d.is_dir()]
        if len(subdirs) == 1:
            include_root = subdirs[0]
            logger.info("Unwrapped top-level folder: %s", include_root.name)

    X_new, y_new = ingest_include(
        include_root=include_root,
        min_hand_ratio=args.min_hand_ratio,
        dry_run=args.dry_run,
        max_per_class=args.max_per_class,
    )

    merge_and_save(X_new, y_new)

    logger.info("")
    logger.info("Step 2 complete. Retrain the dynamic model with:")
    logger.info("  python training/train_unified_dynamic_bilstm.py")


if __name__ == "__main__":
    main()
