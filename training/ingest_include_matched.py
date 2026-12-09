"""
SETU – Ingest INCLUDE holistic landmark parquets for the 30 classes
that already exist in our 54-class label map.

No new classes are added. Each matched sign gets 14–25 more sequences
from different signers, improving cross-signer accuracy.

Matched classes (30):
  afternoon, bad, bird, black, boy, brother, cat, cow, dog, evening,
  father, fish, friend, girl, good, good_morning, grey, hello, i,
  mother, night, ring, sister, student, teacher, thank_you, today,
  tomorrow, yesterday, you

Source  : data/raw/INCLUDE/landmarks/extracted/keypoints/
Target  : data/processed/dynamic/isl_dynamic_53class.npz
Format  : new split format  (X_train/y_train/X_val/y_val/X_test/y_test)

Signer split: INCLUDE videos are numbered MVI_XXXX; we can't reliably
identify signers from filename alone, so we use stratified 80/10/10
(only new sequences are split this way; existing sequences keep their
current split assignment).

Usage:
    python -m training.ingest_include_matched
    python -m training.ingest_include_matched --dry-run
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("SETU.IngestINCLUDEMatched")

# ── Paths ──────────────────────────────────────────────────────────────────
KP_ROOT      = ROOT_DIR / "data" / "raw" / "INCLUDE" / "landmarks" / "extracted" / "keypoints"
EXISTING_NPZ = ROOT_DIR / "data" / "processed" / "dynamic" / "isl_dynamic_53class.npz"
BACKUP_NPZ   = ROOT_DIR / "data" / "processed" / "dynamic" / "isl_dynamic_53class_pre_include2.npz.bak"
LABEL_MAP    = ROOT_DIR / "models" / "metadata" / "dynamic_master_label_map.json"

# ── Constants ──────────────────────────────────────────────────────────────
NUM_FRAMES  = 20
FEATURE_DIM = 158
TOTAL_DIM   = 316   # 158 position + 158 velocity

# ── INCLUDE folder name → our canonical label ──────────────────────────────
# Key   = exact subfolder name inside keypoints/<category>/
# Value = label string in our dynamic_master_label_map.json
FOLDER_TO_LABEL: Dict[str, str] = {
    "afternoon":   "afternoon",
    "bad":         "bad",
    "bird":        "bird",
    "black":       "black",
    "boy":         "boy",
    "brother":     "brother",
    "cat":         "cat",
    "cow":         "cow",
    "dog":         "dog",
    "evening":     "evening",
    "father":      "father",
    "fish":        "fish",
    "friend":      "friend",
    "girl":        "girl",
    "good":        "good",
    "goodmorning": "good_morning",
    "grey":        "grey",
    "hello":       "hello",
    "i":           "i",
    "mother":      "mother",
    "night":       "night",
    "ring":        "ring",
    "student":     "student",
    "teacher":     "teacher",
    "thankyou":    "thank_you",
    "today":       "today",
    "tomorrow":    "tomorrow",
    "yesterday":   "yesterday",
    "you":         "you",
}


# ──────────────────────────────────────────────────────────────────────────
# Parquet → (20, 316) sequence
# ──────────────────────────────────────────────────────────────────────────

def parquet_to_sequence(parquet_path: Path) -> Optional[np.ndarray]:
    """
    Convert one INCLUDE parquet file to a (20, 316) feature sequence.

    Parquet schema: frame | row_id | type | landmark_index | x | y | z
    Types: face, left_hand, right_hand, pose

    Feature layout mirrors FeatureExtractor158:
      [0:63]    right hand coords (21×3, wrist-centered + scale-normalised)
      [63:73]   right hand reserved (zeros for unused dims)
      [73:136]  left hand coords  (21×3, wrist-centered + scale-normalised)
      [136:146] left hand reserved
      [146]     right presence flag
      [147]     left presence flag
      [148:152] inter-hand wrist diff (x,y,z) + distance
      [152:158] zeros (unused)
    """
    try:
        import pandas as pd
        df = pd.read_parquet(parquet_path)
    except Exception as e:
        logger.debug("Cannot read %s: %s", parquet_path.name, e)
        return None

    frames = sorted(df["frame"].unique())
    if len(frames) == 0:
        return None

    raw: List[np.ndarray] = []
    for frame_id in frames:
        vec = np.zeros(FEATURE_DIM, dtype=np.float32)
        fd  = df[df["frame"] == frame_id]

        # Right hand
        rh = fd[fd["type"] == "right_hand"].sort_values("landmark_index")
        rh_raw = rh[["x", "y", "z"]].values.astype(np.float32) if len(rh) == 21 else None
        if rh_raw is not None and np.isfinite(rh_raw).all():
            coords = rh_raw.copy()
            coords -= coords[0]                        # wrist-center
            scale = float(np.linalg.norm(coords[9])) + 1e-8
            if scale > 1e-5:
                coords /= scale
                vec[0:63]  = coords.flatten()
                vec[146]   = 1.0

        # Left hand
        lh = fd[fd["type"] == "left_hand"].sort_values("landmark_index")
        lh_raw = lh[["x", "y", "z"]].values.astype(np.float32) if len(lh) == 21 else None
        if lh_raw is not None and np.isfinite(lh_raw).all():
            coords = lh_raw.copy()
            coords -= coords[0]
            scale = float(np.linalg.norm(coords[9])) + 1e-8
            if scale > 1e-5:
                coords /= scale
                vec[73:136] = coords.flatten()
                vec[147]    = 1.0

        # Inter-hand wrist distance
        if vec[146] == 1.0 and vec[147] == 1.0:
            diff = rh_raw[0] - lh_raw[0]
            dist = float(np.linalg.norm(diff))
            if np.isfinite(dist):
                vec[148:151] = diff
                vec[151]     = dist

        raw.append(vec)

    if len(raw) == 0:
        return None

    # Reject sequences with too few hand frames
    hand_frames = sum(1 for v in raw if v[146] == 1.0 or v[147] == 1.0)
    if hand_frames / len(raw) < 0.3:
        return None

    pos = np.array(raw, dtype=np.float32)   # (T, 158)
    T   = len(pos)

    # Resample to NUM_FRAMES
    if T == NUM_FRAMES:
        resampled = pos
    elif T > NUM_FRAMES:
        idx       = np.linspace(0, T - 1, NUM_FRAMES, dtype=int)
        resampled = pos[idx]
    else:
        pad       = np.repeat(pos[-1:], NUM_FRAMES - T, axis=0)
        resampled = np.vstack([pos, pad])

    # Velocity (dt = 1/30 s)
    vel         = np.zeros_like(resampled)
    vel[1:]     = (resampled[1:] - resampled[:-1]) * 30.0
    vel[0]      = vel[1]
    vel[:, 146:148] = 0.0   # zero presence flag deltas

    return np.concatenate([resampled, vel], axis=1).astype(np.float32)   # (20, 316)


# ──────────────────────────────────────────────────────────────────────────
# Scan keypoints directory
# ──────────────────────────────────────────────────────────────────────────

def collect_parquets() -> Dict[str, List[Path]]:
    """Return {canonical_label: [parquet_path, ...]} for matched classes only."""
    result: Dict[str, List[Path]] = {}

    for cat_dir in sorted(KP_ROOT.iterdir()):
        if not cat_dir.is_dir():
            continue
        for sign_dir in sorted(cat_dir.iterdir()):
            if not sign_dir.is_dir():
                continue
            label = FOLDER_TO_LABEL.get(sign_dir.name)
            if label is None:
                continue
            parquets = sorted(sign_dir.glob("*.parquet"))
            if parquets:
                result.setdefault(label, []).extend(parquets)

    return result


# ──────────────────────────────────────────────────────────────────────────
# Load / save NPZ (new split format)
# ──────────────────────────────────────────────────────────────────────────

def load_npz(path: Path) -> Tuple[np.ndarray, np.ndarray,
                                   np.ndarray, np.ndarray,
                                   np.ndarray, np.ndarray]:
    empty_x = np.zeros((0, NUM_FRAMES, TOTAL_DIM), dtype=np.float32)
    empty_y = np.zeros((0,),                        dtype=np.int64)

    if not path.exists():
        logger.info("No existing NPZ — starting fresh")
        return (empty_x, empty_y) * 3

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
        X_all = data["X"].astype(np.float32)
        y_all = data["y"].astype(np.int64)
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


def remove_nans(X: np.ndarray, y: np.ndarray, name: str) -> Tuple[np.ndarray, np.ndarray]:
    mask = ~np.isnan(X).any(axis=(1, 2))
    n = int((~mask).sum())
    if n:
        logger.warning("%s: removed %d NaN sequences", name, n)
    return X[mask], y[mask]


# ──────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    # Load label map
    with open(LABEL_MAP) as f:
        lm = json.load(f)
    label_to_idx: Dict[str, int] = lm["label_to_idx"]
    idx_to_label: Dict[int, str] = {int(k): v for k, v in lm["idx_to_label"].items()}
    num_classes = len(idx_to_label)
    logger.info("Label map: %d classes", num_classes)

    # Verify all mapped labels exist in label map
    for folder, label in sorted(FOLDER_TO_LABEL.items()):
        assert label in label_to_idx, f"'{label}' missing from label map (folder: {folder})"

    # Collect parquet files
    label_to_files = collect_parquets()
    total_files = sum(len(v) for v in label_to_files.values())
    logger.info("\nMatched %d classes, %d parquet files:", len(label_to_files), total_files)
    for label in sorted(label_to_files):
        logger.info("  %-22s  %d files  (class %d)", label, len(label_to_files[label]), label_to_idx[label])

    if args.dry_run:
        logger.info("\nDry run — exiting.")
        return

    # Backup
    if EXISTING_NPZ.exists():
        shutil.copy2(EXISTING_NPZ, BACKUP_NPZ)
        logger.info("\nBacked up to %s", BACKUP_NPZ.name)

    # Load existing NPZ
    X_tr, y_tr, X_va, y_va, X_te, y_te = load_npz(EXISTING_NPZ)

    # Extract new sequences
    new_X: List[np.ndarray] = []
    new_y: List[int]        = []
    skipped = 0
    t0 = time.time()

    for label in sorted(label_to_files):
        class_idx = label_to_idx[label]
        files     = label_to_files[label]
        ok        = 0
        for pq in files:
            seq = parquet_to_sequence(pq)
            if seq is None:
                skipped += 1
                continue
            new_X.append(seq)
            new_y.append(class_idx)
            ok += 1
        logger.info("  %-22s  %d/%d extracted", label, ok, len(files))

    logger.info(
        "\nExtraction done: %d ok, %d skipped, %.1fs",
        len(new_X), skipped, time.time() - t0,
    )

    if not new_X:
        logger.error("No sequences extracted — aborting.")
        sys.exit(1)

    # Split new sequences 80/10/10 (stratified by class)
    from sklearn.model_selection import train_test_split

    new_X_arr = np.array(new_X, dtype=np.float32)
    new_y_arr = np.array(new_y, dtype=np.int64)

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

    # Merge with existing
    X_tr = np.concatenate([X_tr, new_X_arr[idx_tr]], axis=0)
    y_tr = np.concatenate([y_tr, new_y_arr[idx_tr]], axis=0)
    X_va = np.concatenate([X_va, new_X_arr[idx_va]], axis=0)
    y_va = np.concatenate([y_va, new_y_arr[idx_va]], axis=0)
    X_te = np.concatenate([X_te, new_X_arr[idx_te]], axis=0)
    y_te = np.concatenate([y_te, new_y_arr[idx_te]], axis=0)

    # Remove NaNs
    X_tr, y_tr = remove_nans(X_tr, y_tr, "train")
    X_va, y_va = remove_nans(X_va, y_va, "val")
    X_te, y_te = remove_nans(X_te, y_te, "test")

    total = len(X_tr) + len(X_va) + len(X_te)
    logger.info(
        "\nFinal dataset (%d classes): train=%d val=%d test=%d total=%d",
        num_classes, len(X_tr), len(X_va), len(X_te), total,
    )

    # Per-class summary
    all_y = np.concatenate([y_tr, y_va, y_te])
    counts = Counter(all_y.tolist())
    logger.info("\nPer-class sequence counts (all splits):")
    for idx in sorted(counts):
        lbl = idx_to_label.get(idx, f"class_{idx}")
        logger.info("  [%2d] %-25s  %4d", idx, lbl, counts[idx])
    zero_classes = [idx_to_label[i] for i in range(num_classes) if counts.get(i, 0) == 0]
    if zero_classes:
        logger.warning("\nClasses with ZERO sequences: %s", ", ".join(zero_classes))

    # Save
    EXISTING_NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        EXISTING_NPZ,
        X_train=X_tr, y_train=y_tr,
        X_val=X_va,   y_val=y_va,
        X_test=X_te,  y_test=y_te,
    )
    size_mb = EXISTING_NPZ.stat().st_size / 1_048_576
    logger.info("\nSaved: %s  (%.1f MB)", EXISTING_NPZ.name, size_mb)
    logger.info("\nNext step:")
    logger.info("  .venv\\Scripts\\python.exe -m training.train_unified_dynamic_bilstm --epochs 120")


if __name__ == "__main__":
    main()
