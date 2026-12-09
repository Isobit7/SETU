"""
SETU — Ingest INCLUDE Holistic Landmarks (Parquet format).

Reads pre-extracted MediaPipe landmarks from the Kaggle ISL Holistic Landmarks
dataset (parquet files) and converts them into (20, 316) feature sequences
matching the exact format used by train_unified_dynamic_bilstm.py.

Only processes the 49 classes already present in dynamic_master_label_map.json.
Does NOT add new classes.

Usage:
    python training/ingest_include_landmarks.py
    python training/ingest_include_landmarks.py --dry-run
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

import numpy as np
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("SETU.IngestINCLUDELandmarks")

# ── Paths ──────────────────────────────────────────────────────────────────────
KP_ROOT       = ROOT_DIR / "data" / "raw" / "INCLUDE" / "landmarks" / "extracted" / "keypoints"
EXISTING_NPZ  = ROOT_DIR / "data" / "processed" / "dynamic" / "isl_dynamic_53class.npz"
BACKUP_NPZ    = ROOT_DIR / "data" / "processed" / "dynamic" / "isl_dynamic_53class_pre_include.npz.bak"
LABEL_MAP     = ROOT_DIR / "models" / "metadata" / "dynamic_master_label_map.json"

# ── Constants ──────────────────────────────────────────────────────────────────
NUM_FRAMES  = 20
FEATURE_DIM = 158
TOTAL_DIM   = 316   # 158 position + 158 velocity

# ── Exact folder name → canonical label map (from the scan above) ─────────────
# Only includes folders that EXACTLY match our 49 classes
FOLDER_TO_LABEL: Dict[str, str] = {
    "afternoon":    "afternoon",
    "bad":          "bad",
    "bird":         "bird",
    "black":        "black",
    "boy":          "boy",
    "brother":      "brother",
    "cat":          "cat",
    "cow":          "cow",
    "dog":          "dog",
    "evening":      "evening",
    "father":       "father",
    "fish":         "fish",
    "friend":       "friend",
    "girl":         "girl",
    "good":         "good",
    "goodmorning":  "good_morning",
    "grey":         "grey",
    "hello":        "hello",
    "i":            "i",
    "mother":       "mother",
    "night":        "night",
    "ring":         "ring",
    "student":      "student",
    "teacher":      "teacher",
    "thankyou":     "thank_you",
    "today":        "today",
    "tomorrow":     "tomorrow",
    "yesterday":    "yesterday",
    "you":          "you",
}


def load_label_map() -> Tuple[List[str], Dict[str, int]]:
    with open(LABEL_MAP, "r", encoding="utf-8") as f:
        lm = json.load(f)
    return lm["classes"], lm["label_to_idx"]


def parquet_to_sequence(parquet_path: Path) -> Optional[np.ndarray]:
    """
    Convert one parquet file → (20, 316) feature sequence.

    Parquet schema: frame | row_id | type | landmark_index | x | y | z
    Types: face, left_hand, right_hand, pose

    Strategy:
    1. For each frame, extract right_hand (21 pts) and left_hand (21 pts)
    2. Build 158-D feature vector matching FeatureExtractor158 layout:
       - [0:63]   right hand coords (21×3, wrist-centered)
       - [73:136] left hand coords  (21×3, wrist-centered)
       - [146]    right presence flag
       - [147]    left presence flag
       - [148:158] inter-hand features (simplified)
    3. Resample to 20 frames
    4. Compute velocity → concatenate → (20, 316)
    """
    try:
        import pandas as pd
        df = pd.read_parquet(parquet_path)
    except Exception as e:
        logger.debug("Failed to read %s: %s", parquet_path.name, e)
        return None

    frames = sorted(df["frame"].unique())
    if len(frames) == 0:
        return None

    raw: List[np.ndarray] = []

    for frame_id in frames:
        vec = np.zeros(FEATURE_DIM, dtype=np.float32)
        frame_df = df[df["frame"] == frame_id]

        # Extract right hand (skip frames where Kaggle parquet holds NaN coordinates)
        rh_df = frame_df[frame_df["type"] == "right_hand"].sort_values("landmark_index")
        rh_coords_raw = rh_df[["x", "y", "z"]].values.astype(np.float32) if len(rh_df) == 21 else None
        if rh_coords_raw is not None and np.isfinite(rh_coords_raw).all():
            coords = rh_coords_raw.copy()
            wrist = coords[0].copy()
            coords -= wrist
            scale = float(np.linalg.norm(coords[9])) + 1e-8
            if scale > 1e-5:
                coords /= scale
                vec[0:63] = coords.flatten()
                vec[146] = 1.0  # right presence

        # Extract left hand (skip frames where Kaggle parquet holds NaN coordinates)
        lh_df = frame_df[frame_df["type"] == "left_hand"].sort_values("landmark_index")
        lh_coords_raw = lh_df[["x", "y", "z"]].values.astype(np.float32) if len(lh_df) == 21 else None
        if lh_coords_raw is not None and np.isfinite(lh_coords_raw).all():
            coords = lh_coords_raw.copy()
            wrist = coords[0].copy()
            coords -= wrist
            scale = float(np.linalg.norm(coords[9])) + 1e-8
            if scale > 1e-5:
                coords /= scale
                vec[73:136] = coords.flatten()
                vec[147] = 1.0  # left presence

        # Inter-hand: wrist distance (simplified — full extractor not needed)
        if vec[146] == 1.0 and vec[147] == 1.0:
            rw = rh_coords_raw[0]
            lw = lh_coords_raw[0]
            diff = rw - lw
            dist = float(np.linalg.norm(diff))
            if np.isfinite(dist):
                vec[148:151] = diff.astype(np.float32)
                vec[151] = dist

        raw.append(vec)

    if len(raw) == 0:
        return None

    # Skip videos with no hands detected in any frame
    has_hands = sum(1 for v in raw if v[146] == 1.0 or v[147] == 1.0)
    if has_hands / len(raw) < 0.3:
        return None

    pos = np.array(raw, dtype=np.float32)  # (T, 158)
    T = len(pos)

    # Resample to NUM_FRAMES=20
    if T == NUM_FRAMES:
        resampled = pos
    elif T > NUM_FRAMES:
        idx = np.linspace(0, T - 1, NUM_FRAMES, dtype=int)
        resampled = pos[idx]
    else:
        pad = np.repeat(pos[-1:], NUM_FRAMES - T, axis=0)
        resampled = np.vstack([pos, pad])

    # Velocity
    vel = np.zeros_like(resampled)
    vel[1:] = (resampled[1:] - resampled[:-1]) * 30.0
    vel[0] = vel[1]
    vel[:, 146:148] = 0.0  # zero presence flag deltas

    return np.concatenate([resampled, vel], axis=1).astype(np.float32)  # (20, 316)


def scan_keypoints(dry_run: bool = False) -> Dict[str, List[Path]]:
    """Scan keypoints directory and return {canonical_label: [parquet_paths]}."""
    result: Dict[str, List[Path]] = {}

    if not KP_ROOT.exists():
        logger.error("Keypoints directory not found: %s", KP_ROOT)
        return result

    for cat_dir in sorted(KP_ROOT.iterdir()):
        if not cat_dir.is_dir():
            continue
        for sign_dir in sorted(cat_dir.iterdir()):
            if not sign_dir.is_dir():
                continue
            folder_key = sign_dir.name.lower().replace(" ", "").replace("_", "")
            # Try exact match from our map
            label = None
            for k, v in FOLDER_TO_LABEL.items():
                if k.replace("_", "") == folder_key:
                    label = v
                    break
            if label is None:
                continue
            parquets = sorted(sign_dir.glob("*.parquet"))
            if parquets:
                if label not in result:
                    result[label] = []
                result[label].extend(parquets)

    if dry_run:
        logger.info("Dry-run — classes found in INCLUDE landmarks:")
        for label in sorted(result):
            logger.info("  %-22s  %d parquet files", label, len(result[label]))

    return result


def ingest(dry_run: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Extract sequences from INCLUDE parquet files for our existing classes."""
    classes, label_to_idx = load_label_map()
    label_to_files = scan_keypoints(dry_run=dry_run)

    total = sum(len(v) for v in label_to_files.values())
    logger.info("Found %d parquet files across %d classes", total, len(label_to_files))

    if dry_run:
        logger.info("[DRY RUN] Exiting.")
        sys.exit(0)

    X_new: List[np.ndarray] = []
    y_new: List[int] = []
    skipped = 0
    t0 = time.time()

    for label in sorted(label_to_files):
        if label not in label_to_idx:
            logger.warning("'%s' not in label map — skipping", label)
            continue
        class_idx = label_to_idx[label]
        ok = 0
        for pq in label_to_files[label]:
            seq = parquet_to_sequence(pq)
            if seq is None:
                skipped += 1
                continue
            X_new.append(seq)
            y_new.append(class_idx)
            ok += 1
        logger.info("  %-22s — %d/%d extracted", label, ok, len(label_to_files[label]))

    logger.info(
        "Done: %d extracted, %d skipped, %.1fs",
        len(X_new), skipped, time.time() - t0,
    )

    if not X_new:
        raise RuntimeError("No sequences extracted. Check keypoints directory structure.")

    return np.array(X_new, dtype=np.float32), np.array(y_new, dtype=np.int64)


def merge_and_save(X_new: np.ndarray, y_new: np.ndarray, seed: int = 42) -> None:
    classes, _ = load_label_map()
    classes_arr = np.array(classes, dtype=str)

    if EXISTING_NPZ.exists():
        shutil.copy2(EXISTING_NPZ, BACKUP_NPZ)
        logger.info("Backed up to %s", BACKUP_NPZ.name)
        existing = np.load(EXISTING_NPZ, allow_pickle=True)
        X_base = existing["X"]
        y_base = existing["y"]
        logger.info("Existing: %d sequences", len(X_base))
    else:
        X_base = np.empty((0, NUM_FRAMES, TOTAL_DIM), dtype=np.float32)
        y_base = np.empty((0,), dtype=np.int64)
        logger.info("No existing dataset — creating from scratch")

    X_merged = np.concatenate([X_base, X_new], axis=0)
    y_merged  = np.concatenate([y_base,  y_new], axis=0)
    logger.info("Merged total: %d sequences", len(X_merged))

    # Per-class summary
    import collections
    counts = collections.Counter(y_merged.tolist())
    logger.info("Per-class counts after merge:")
    for i, c in enumerate(classes):
        n = counts.get(i, 0)
        marker = " <-- ZERO" if n == 0 else ""
        logger.info("  %2d  %-22s  %d%s", i, c, n, marker)

    # Stratified 80/10/10
    n = len(X_merged)
    idx = np.arange(n)
    idx_train, idx_rest = train_test_split(idx, test_size=0.20, stratify=y_merged, random_state=seed)
    idx_val, idx_test   = train_test_split(idx_rest, test_size=0.50, stratify=y_merged[idx_rest], random_state=seed)
    splits = np.empty(n, dtype="<U10")
    splits[idx_train] = "train"
    splits[idx_val]   = "val"
    splits[idx_test]  = "test"
    logger.info("Split — train:%d  val:%d  test:%d", len(idx_train), len(idx_val), len(idx_test))

    EXISTING_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(EXISTING_NPZ, X=X_merged, y=y_merged, splits=splits, classes=classes_arr)
    mb = EXISTING_NPZ.stat().st_size / 1_048_576
    logger.info("Saved: %s  (%.1f MB)", EXISTING_NPZ.name, mb)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest INCLUDE holistic landmarks")
    parser.add_argument("--dry-run", action="store_true", help="Show matched classes without extracting")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("SETU — Ingest INCLUDE Holistic Landmarks")
    logger.info("=" * 60)
    logger.info("Source: %s", KP_ROOT)
    logger.info("Target: %s", EXISTING_NPZ)

    X_new, y_new = ingest(dry_run=args.dry_run)
    merge_and_save(X_new, y_new)

    logger.info("")
    logger.info("INCLUDE ingestion complete. Now train with:")
    logger.info("  python training/train_unified_dynamic_bilstm.py")


if __name__ == "__main__":
    main()
