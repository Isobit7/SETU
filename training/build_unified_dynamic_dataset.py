"""
SETU — Master Dynamic Dataset Builder
Merges Amrita SLR (49 phrases), ISL Sequence LSTM, MVP Greetings, Custom Signs, and Rest/No-Sign frames
into a single canonical 53-Class Dynamic Spatio-Temporal Dataset:
- 49 Amrita conversational phrases
- 'namaste' (custom recordings)
- 'i' (INCLUDE recordings)
- 'you' (INCLUDE recordings)
- 'no_sign' (negative / resting hand postures)

Standardizes all sequences to (T=20, Dim=316: 158 Holistic + 158 Velocity).
Outputs: data/processed/dynamic/isl_dynamic_53class.npz
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("SETU.BuildDynamicMaster")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
OUTPUT_NPZ = PROCESSED_DIR / "dynamic" / "isl_dynamic_53class.npz"
LABEL_MAP_PATH = ROOT_DIR / "models" / "metadata" / "dynamic_master_label_map.json"


def resample_to_20x316(features: np.ndarray, dt: float = 1.0 / 30.0) -> np.ndarray:
    """Converts any (T, 158/164/316) sequence into normalized (20, 316) with velocities."""
    T_in, D_in = features.shape

    # If already (20, 316), return directly
    if T_in == 20 and D_in == 316:
        return features.astype(np.float32)

    # Extract base 158 position coordinates
    pos = features[:, :158].copy()

    # Temporal resampling to 20 frames
    if T_in != 20:
        orig_t = np.linspace(0.0, 1.0, T_in)
        target_t = np.linspace(0.0, 1.0, 20)
        resampled_pos = np.zeros((20, 158), dtype=np.float32)
        for d in range(158):
            resampled_pos[:, d] = np.interp(target_t, orig_t, pos[:, d])
    else:
        resampled_pos = pos.astype(np.float32)

    # Compute frame-to-frame velocity
    vel = np.zeros_like(resampled_pos)
    vel[1:] = (resampled_pos[1:] - resampled_pos[:-1]) / dt
    vel[0] = vel[1] if len(vel) > 1 else 0.0
    vel[:, 146:148] = 0.0  # Zero presence flag derivatives

    out = np.concatenate([resampled_pos, vel], axis=-1).astype(np.float32)
    return out


def main() -> None:
    logger.info("Building SETU Master 53-Class Dynamic Dataset...")

    # 1. Load Base Amrita 49-class dataset (and preserve any unique pre-merged sequences from existing OUTPUT_NPZ)
    amrita_path = PROCESSED_DIR / "dynamic" / "amrita_50word_sequences.npz"
    if not amrita_path.exists():
        raise FileNotFoundError(f"Amrita base dataset not found at {amrita_path}")

    amrita_data = np.load(amrita_path, allow_pickle=True)
    amrita_X = amrita_data["X"]  # (978, 20, 316)
    amrita_y = amrita_data["y"]
    amrita_classes = [str(c) for c in amrita_data["classes"]]
    amrita_ids = [str(sid) for sid in amrita_data["sample_ids"]]

    logger.info("Loaded Amrita dataset: %d samples across %d classes.", len(amrita_X), len(amrita_classes))

    # Define master classes: 49 Amrita + 'namaste', 'i', 'you', 'no_sign' (strictly 53 classes)
    extra_classes = ["namaste", "i", "you", "no_sign"]
    master_classes = list(amrita_classes)
    for ec in extra_classes:
        if ec not in master_classes:
            master_classes.append(ec)

    label_to_idx = {name: idx for idx, name in enumerate(master_classes)}
    logger.info("Total Master Classes: %d", len(master_classes))

    all_samples: List[Tuple[np.ndarray, int, str, str]] = []
    seen_hashes: set[bytes] = set()

    def _add_sample(seq: np.ndarray, class_idx: int, sample_id: str, split_name: str = "") -> bool:
        seq_f32 = seq.astype(np.float32)
        if not np.isfinite(seq_f32).all():
            logger.warning("Skipping non-finite sequence '%s' (%d)", sample_id, class_idx)
            return False
        h = seq_f32.round(4).tobytes()
        if h in seen_hashes:
            return False
        seen_hashes.add(h)
        all_samples.append((seq_f32, int(class_idx), sample_id, split_name))
        return True

    # Preserve canonical 3,280-sample base + original train/val/test splits when available
    base_npz = PROCESSED_DIR / "dynamic" / "isl_dynamic_53class_pre_include.npz.bak"
    if not base_npz.exists():
        base_npz = OUTPUT_NPZ

    if base_npz.exists() and len(np.load(base_npz, allow_pickle=True)["X"]) >= 3000:
        cur_data = np.load(base_npz, allow_pickle=True)
        cur_X = cur_data["X"]
        cur_y = cur_data["y"]
        cur_splits = [str(s) for s in cur_data["splits"]]
        cur_classes = [str(c) for c in cur_data["classes"]]
        cur_ids = [str(s) for s in cur_data["sample_ids"]] if "sample_ids" in cur_data else [f"base_{i}" for i in range(len(cur_X))]
        kept_existing = 0
        for i in range(len(cur_X)):
            cname = cur_classes[int(cur_y[i])]
            if cname in label_to_idx and _add_sample(cur_X[i], label_to_idx[cname], cur_ids[i], cur_splits[i]):
                kept_existing += 1
        logger.info("Preserved %d unique sequences (and original splits) from %s.", kept_existing, base_npz.name)
    else:
        for i in range(len(amrita_X)):
            class_name = amrita_classes[amrita_y[i]]
            _add_sample(amrita_X[i], label_to_idx[class_name], amrita_ids[i])

    custom_dir = PROCESSED_DIR / "custom"
    mvp_dir = PROCESSED_DIR / "dynamic" / "mvp_clips"

    # 2. Add custom namaste samples (support both restructured custom/ and legacy root)
    namaste_files = sorted(set(list(custom_dir.glob("custom_namaste_*.npz")) + list(PROCESSED_DIR.glob("custom_namaste_*.npz"))))
    added_namaste = 0
    for nf in namaste_files:
        with np.load(nf) as d:
            feat_316 = resample_to_20x316(d["features"])
            if _add_sample(feat_316, label_to_idx["namaste"], nf.stem):
                added_namaste += 1
    logger.info("Added %d 'namaste' samples.", added_namaste)

    # 3. Add INCLUDE clip samples ('i', 'you', and extra 'hello', 'thank_you', 'good_morning')
    include_files = sorted(set(list(mvp_dir.glob("include_*.npz")) + list(PROCESSED_DIR.glob("include_*.npz"))))
    inc_counts: Dict[str, int] = {}
    for inf in include_files:
        stem = inf.stem  # e.g., include_i_s10_0013, include_you_s13_0022
        parts = stem.split("_")
        if len(parts) >= 2:
            if parts[1] == "good" and len(parts) >= 3 and parts[2] == "morning":
                lbl = "good_morning"
            elif parts[1] == "thank" and len(parts) >= 3 and parts[2] == "you":
                lbl = "thank_you"
            else:
                lbl = parts[1]

            if lbl in label_to_idx:
                with np.load(inf) as d:
                    feat_316 = resample_to_20x316(d["features"])
                    if _add_sample(feat_316, label_to_idx[lbl], stem):
                        inc_counts[lbl] = inc_counts.get(lbl, 0) + 1

    # Also backfill 'i' and 'you' from INCLUDE keypoints/pronouns if missing/low
    pronouns_dir = ROOT_DIR / "data" / "raw" / "INCLUDE" / "landmarks" / "extracted" / "keypoints" / "pronouns"
    if pronouns_dir.exists():
        from training.ingest_include_landmarks import parquet_to_sequence
        for folder_name, target_lbl in (("I", "i"), ("You", "you")):
            fdir = pronouns_dir / folder_name
            if not fdir.exists():
                for candidate in pronouns_dir.iterdir():
                    if candidate.is_dir() and candidate.name.lower() == folder_name.lower():
                        fdir = candidate
                        break
            if fdir.exists():
                for pq in sorted(fdir.glob("*.parquet")):
                    seq = parquet_to_sequence(pq)
                    if seq is not None and _add_sample(seq, label_to_idx[target_lbl], pq.stem):
                        inc_counts[target_lbl] = inc_counts.get(target_lbl, 0) + 1

    logger.info("Added INCLUDE dynamic samples: %s", inc_counts)

    # 4. Add custom hello samples
    custom_hello_files = sorted(set(list(custom_dir.glob("custom_hello_*.npz")) + list(PROCESSED_DIR.glob("custom_hello_*.npz"))))
    added_hello = 0
    for ch in custom_hello_files:
        with np.load(ch) as d:
            feat_316 = resample_to_20x316(d["features"])
            if _add_sample(feat_316, label_to_idx["hello"], ch.stem):
                added_hello += 1
    logger.info("Added %d extra custom 'hello' samples.", added_hello)

    # 5. Add resting / idle 'no_sign' samples
    no_sign_files = sorted(set(list(mvp_dir.glob("no_sign_*.npz")) + list(mvp_dir.glob("webcam_no_sign_*.npz"))))
    added_nosign = 0
    for nsf in no_sign_files:
        with np.load(nsf) as d:
            feat_316 = resample_to_20x316(d["features"])
            if _add_sample(feat_316, label_to_idx["no_sign"], nsf.stem):
                added_nosign += 1
    logger.info("Added %d 'no_sign' resting background samples.", added_nosign)

    logger.info("Total Combined Samples: %d across %d classes.", len(all_samples), len(master_classes))

    # 6. Clean Per-Class Split: preserve existing split labels, split newly added samples 80/10/10
    X_arr = np.stack([s[0] for s in all_samples], axis=0).astype(np.float32)
    y_arr = np.array([s[1] for s in all_samples], dtype=np.int64)
    ids_arr = np.array([s[2] for s in all_samples])
    preset_splits = np.array([s[3] for s in all_samples], dtype="<U10")

    splits = preset_splits.copy()
    rng = np.random.RandomState(42)

    for c_idx in range(len(master_classes)):
        c_indices = np.where((y_arr == c_idx) & (preset_splits == ""))[0]
        if len(c_indices) == 0:
            continue
        rng.shuffle(c_indices)
        n = len(c_indices)
        if n >= 10:
            n_test = max(1, int(round(n * 0.10)))
            n_val = max(1, int(round(n * 0.10)))
            n_train = n - n_val - n_test
            splits[c_indices[:n_train]] = "train"
            splits[c_indices[n_train:n_train + n_val]] = "val"
            splits[c_indices[n_train + n_val:]] = "test"
        elif n >= 3:
            splits[c_indices[0]] = "val"
            splits[c_indices[1]] = "test"
            splits[c_indices[2:]] = "train"
        else:
            splits[c_indices] = "train"

    logger.info("Split distribution: Train=%d, Val=%d, Test=%d", 
                np.sum(splits == "train"), np.sum(splits == "val"), np.sum(splits == "test"))

    # 7. Save Merged Dataset NPZ
    np.savez_compressed(
        OUTPUT_NPZ,
        X=X_arr,
        y=y_arr,
        splits=splits,
        classes=np.array(master_classes),
        sample_ids=ids_arr,
    )
    logger.info("Master Dataset successfully saved to: %s", OUTPUT_NPZ.resolve())

    # 8. Save Unified Label Map
    LABEL_MAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    label_map = {
        "classes": master_classes,
        "label_to_idx": label_to_idx,
        "idx_to_label": {idx: name for name, idx in label_to_idx.items()},
        "num_classes": len(master_classes),
        "total_samples": len(all_samples),
        "input_dim": 316,
        "sequence_length": 20,
    }
    with open(LABEL_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)
    logger.info("Unified Label Map saved to: %s", LABEL_MAP_PATH.resolve())


if __name__ == "__main__":
    main()
