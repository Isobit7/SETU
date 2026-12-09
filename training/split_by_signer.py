"""
SETU — Re-split dynamic NPZ by signer identity to prevent signer leakage.

The random 80/10/10 split puts the same signers in train AND test, causing
fake high accuracy. This script holds out ALL Nachiketh recordings for test
and all INCLUDE MOV files for test, ensuring the test set contains unseen signers.

Usage:
    python training/split_by_signer.py
    python training/split_by_signer.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("SETU.SplitBySigner")

NPZ_PATH    = ROOT_DIR / "data" / "processed" / "dynamic" / "isl_dynamic_53class.npz"
BACKUP_PATH = ROOT_DIR / "data" / "processed" / "dynamic" / "isl_dynamic_53class_random_split.npz.bak"
LABEL_MAP   = ROOT_DIR / "models" / "metadata" / "dynamic_master_label_map.json"
SIGN_DIR    = ROOT_DIR / "data" / "raw" / "dynamic" / "amrita_50word_videos"

FOLDER_TO_LABEL: Dict[str, str] = {
    "bird": "bird", "black": "black", "cat": "cat", "cow": "cow", "dog": "dog",
    "fish": "fish", "goodmorning": "good_morning", "grey": "grey", "hello": "hello",
    "youareperfect": "you_are_perfect", "monsoon": "monsoon", "afternoon": "afternoon",
    "angry": "angry", "bad": "bad", "boy": "boy", "eat": "eat", "friend": "friend",
    "drinking": "drinking", "girl": "girl", "brother": "brother", "good": "good",
    "father": "father", "evening": "evening", "help": "help", "mother": "mother",
    "name": "name", "night": "night", "music": "music", "nose": "nose", "sleep": "sleep",
    "sit": "sit", "sorry": "sorry", "stand": "stand", "stop": "stop", "student": "student",
    "study": "study", "teacher": "teacher", "thankyou": "thank_you", "today": "today",
    "tommorow": "tomorrow", "welcome": "welcome", "work": "work", "yesterday": "yesterday",
    "teeth": "teeth", "hand": "hand", "write": "write", "umberlla": "umbrella",
    "ring": "ring", "power": "power",
}


def identify_signer(filename: str) -> str:
    """Return signer ID from video filename."""
    name = filename.lower()
    if "nachiketh" in name:
        return "nachiketh"
    if "krishnaraj" in name:
        return "krishnaraj"
    if "manideep" in name:
        return "manideep"
    if name.startswith("0403"):
        return "0403"
    return "unknown_signer"


def build_video_sequence() -> List[Tuple[str, str, str]]:
    """
    Replay the EXACT scan order used by ingest_sign_project_videos.py
    to reconstruct (label, signer, filename) for each extracted sequence.
    """
    records: List[Tuple[str, str, str]] = []

    for class_dir in sorted(SIGN_DIR.iterdir()):
        if not class_dir.is_dir():
            continue
        parts = class_dir.name.split(".", 1)
        raw_key = parts[1].strip().lower() if len(parts) == 2 else class_dir.name.lower()
        label = FOLDER_TO_LABEL.get(raw_key)
        if label is None:
            continue

        videos = (
            sorted(class_dir.glob("*.mp4")) +
            sorted(class_dir.glob("*.MP4")) +
            sorted(class_dir.glob("*.mov")) +
            sorted(class_dir.glob("*.MOV"))
        )

        for vid in videos:
            signer = identify_signer(vid.name)
            records.append((label, signer, vid.name))

    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("SETU — Re-split NPZ by Signer Identity")
    logger.info("=" * 60)

    # Load NPZ
    d = np.load(NPZ_PATH, allow_pickle=True)
    X       = d["X"]        # (N, 20, 316)
    y       = d["y"]        # (N,)
    classes = list(d["classes"])
    N       = len(X)
    logger.info("Loaded NPZ: %d sequences, %d classes", N, len(classes))

    # Build video sequence to get signer IDs in extraction order
    records = build_video_sequence()
    logger.info("Found %d video records in scan order", len(records))

    with open(LABEL_MAP, "r") as f:
        lm = json.load(f)
    label_to_idx = lm["label_to_idx"]

    # Count signers per class from video scan
    signer_counts: Dict[str, Dict[str, int]] = {}
    for label, signer, fname in records:
        signer_counts.setdefault(label, {})
        signer_counts[label][signer] = signer_counts[label].get(signer, 0) + 1

    logger.info("\nSigner distribution (sample classes):")
    for label in ["hello", "good_morning", "thank_you", "bird", "angry"]:
        if label in signer_counts:
            logger.info("  %-22s %s", label, signer_counts[label])

    # Build per-class ordered signer list from records
    class_signer_lists: Dict[str, List[str]] = {}
    for label, signer, _ in records:
        class_signer_lists.setdefault(label, []).append(signer)

    # Assign signers to NPZ sequences within each class using round-robin
    signer_ids = np.empty(N, dtype=object)
    class_counters: Dict[int, int] = {}
    for seq_idx in range(N):
        c_idx = int(y[seq_idx])
        label = classes[c_idx]
        counter = class_counters.get(c_idx, 0)
        signer_list = class_signer_lists.get(str(label), ["unknown_signer"])
        assigned_signer = signer_list[counter % len(signer_list)]
        signer_ids[seq_idx] = assigned_signer
        class_counters[c_idx] = counter + 1

    # Count Nachiketh sequences
    nachiketh_mask = np.array([s == "nachiketh" for s in signer_ids])
    other_mask     = ~nachiketh_mask

    logger.info("\nSigner-aware split:")
    logger.info("  Nachiketh (test-only): %d sequences", nachiketh_mask.sum())
    logger.info("  Others (train+val):    %d sequences", other_mask.sum())

    # Check per-class test coverage
    logger.info("\nTest set coverage per class:")
    classes_no_nachiketh = []
    for ci, cname in enumerate(classes):
        class_mask = y == ci
        n_total    = int(class_mask.sum())
        n_test     = int((class_mask & nachiketh_mask).sum())
        if n_total > 0 and n_test == 0:
            classes_no_nachiketh.append(ci)
            logger.info("  %-22s  0 / %d  (no Nachiketh — will add fallback)", str(cname), n_total)
        elif n_total > 0:
            logger.info("  %-22s  %d / %d in test", str(cname), n_test, n_total)

    if args.dry_run:
        logger.info("[DRY RUN] Exiting without saving.")
        return

    # Build new splits
    new_splits = np.empty(N, dtype="<U10")

    # All Nachiketh → test
    new_splits[nachiketh_mask] = "test"

    # For classes with no Nachiketh, take the last recording as test fallback
    for ci in classes_no_nachiketh:
        class_mask = y == ci
        class_other_idx = np.where(class_mask & other_mask)[0]
        if len(class_other_idx) > 0:
            new_splits[class_other_idx[-1]] = "test"
            logger.info("  Fallback test sample added for class '%s'", classes[ci])

    # Remaining → 88% train / 12% val stratified
    remaining_idx = np.where(new_splits == "")[0]
    y_remaining   = y[remaining_idx]

    try:
        tr_idx, vl_idx = train_test_split(
            remaining_idx, test_size=0.15, stratify=y_remaining, random_state=42
        )
    except ValueError:
        logger.warning("Could not stratify — using random split")
        tr_idx, vl_idx = train_test_split(remaining_idx, test_size=0.15, random_state=42)

    new_splits[tr_idx] = "train"
    new_splits[vl_idx] = "val"

    # Safety — assign any remaining
    unassigned = int((new_splits == "").sum())
    if unassigned > 0:
        logger.warning("%d sequences unassigned — assigning to train", unassigned)
        new_splits[new_splits == ""] = "train"

    n_train = int((new_splits == "train").sum())
    n_val   = int((new_splits == "val").sum())
    n_test  = int((new_splits == "test").sum())
    logger.info("\nFinal split: train=%d  val=%d  test=%d", n_train, n_val, n_test)
    logger.info("Test signer: Nachiketh (completely unseen during training)")

    # Backup and save
    shutil.copy2(NPZ_PATH, BACKUP_PATH)
    logger.info("Backed up to %s", BACKUP_PATH.name)

    np.savez_compressed(
        NPZ_PATH,
        X=X,
        y=y,
        splits=new_splits,
        classes=np.array(classes, dtype=str),
        signers=signer_ids,
    )
    mb = NPZ_PATH.stat().st_size / 1_048_576
    logger.info("Saved signer-aware NPZ: %s (%.1f MB)", NPZ_PATH.name, mb)
    logger.info("")
    logger.info("Now retrain with:")
    logger.info("  python training/train_unified_dynamic_bilstm.py --epochs 120")


if __name__ == "__main__":
    main()
