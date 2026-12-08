"""SETU — Multi-Dataset 84-D Facial Expression Feature Ingestion.

Extracts mirror-, roll-, and scale-invariant 84-D descriptors (52 symmetrized
MediaPipe FaceLandmarker blendshapes + 32 FACS geometric ratios) across
public RGB facial expression datasets:
  - elipaluma/RAF-DB_Kaggle (train / test)
  - Mauregato/affectnet_short (train / val)

Maps datasets cleanly onto SETU's 6 meaning-shift classes:
  0: neutral           (Neutral)
  1: question_surprise (Surprise)
  2: happy_polite      (Happy)
  3: angry_negation    (Angry + Disgust)
  4: distress_pain     (Fear)
  5: sad_unwell        (Sad)

Saves leak-free train / val / test arrays to data/processed/facial_expressions_84d.npz
(where held-out test comes strictly from RAF-DB test and AffectNet val).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from training.features.facial_geometry import (
    FACIAL_FEATURE_DIM,
    FACIAL_INTENT_CLASSES,
    extract_facial_84d,
)

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("GLOG_minloglevel", "3")

INTENT_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(FACIAL_INTENT_CLASSES)}

# Verified empirically on RAF-DB_Kaggle via blendshape audit + dataset README
RAFDB_ID_TO_INTENT: Dict[int, str] = {
    1: "question_surprise",  # Surprise
    2: "distress_pain",      # Fear
    3: "angry_negation",     # Disgust
    4: "happy_polite",       # Happiness
    5: "sad_unwell",         # Sadness
    6: "angry_negation",     # Anger
    7: "neutral",            # Neutral
}

AFFECTNET_NAME_TO_INTENT: Dict[str, Optional[str]] = {
    "neutral": "neutral",
    "surprise": "question_surprise",
    "happy": "happy_polite",
    "anger": "angry_negation",
    "disgust": "angry_negation",
    "fear": "distress_pain",
    "sad": "sad_unwell",
    "contempt": None,  # Excluded to prevent class boundary noise
}

_WORKER_LANDMARKER = None


def _init_worker(task_path: str, min_conf: float) -> None:
    """Initializes one MediaPipe FaceLandmarker per worker process."""
    global _WORKER_LANDMARKER
    import mediapipe as mp

    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=task_path),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=min_conf,
        output_face_blendshapes=True,
    )
    _WORKER_LANDMARKER = mp.tasks.vision.FaceLandmarker.create_from_options(opts)


def _process_one(job: Tuple[bytes, int, int]) -> Optional[Tuple[np.ndarray, int, int]]:
    """Decodes an RGB image byte buffer, upscales+pads, and extracts 84-D vector."""
    import mediapipe as mp

    raw_bytes, label_id, source_id = job
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    if h < 224 or w < 224:
        rgb = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_CUBIC)
    padded = cv2.copyMakeBorder(rgb, 48, 48, 48, 48, cv2.BORDER_REPLICATE)
    res = _WORKER_LANDMARKER.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=padded))
    if not res.face_landmarks or not res.face_blendshapes:
        return None
    feat = extract_facial_84d(res.face_landmarks[0], res.face_blendshapes[0])
    if float(feat[52 + 31]) < 0.5 or not np.isfinite(feat).all():
        return None
    return feat, label_id, source_id


def _encode_pil_jpeg(img) -> bytes:
    arr = np.asarray(img.convert("RGB"))
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return buf.tobytes() if ok else b""


def _collect_jobs(
    rafdb_split,
    affectnet_split,
    raf_source_id: int,
    aff_source_id: int,
    max_per_source_class: int,
    seed: int,
) -> List[Tuple[bytes, int, int]]:
    rng = np.random.default_rng(seed)
    jobs: List[Tuple[bytes, int, int]] = []

    if rafdb_split is not None:
        by_cls: Dict[int, List[int]] = {i: [] for i in range(len(FACIAL_INTENT_CLASSES))}
        raw_labels = rafdb_split["label"]
        for idx, raw_y in enumerate(raw_labels):
            intent = RAFDB_ID_TO_INTENT.get(int(raw_y))
            if intent is not None:
                by_cls[INTENT_TO_ID[intent]].append(idx)
        for cls_id, indices in by_cls.items():
            if max_per_source_class > 0 and len(indices) > max_per_source_class:
                indices = list(rng.choice(indices, size=max_per_source_class, replace=False))
            for idx in indices:
                b = _encode_pil_jpeg(rafdb_split[int(idx)]["image"])
                if b:
                    jobs.append((b, cls_id, raf_source_id))

    if affectnet_split is not None:
        names = affectnet_split.features["label"].names
        by_cls = {i: [] for i in range(len(FACIAL_INTENT_CLASSES))}
        raw_labels = affectnet_split["label"]
        for idx, raw_y in enumerate(raw_labels):
            cname = str(names[int(raw_y)]).lower()
            intent = AFFECTNET_NAME_TO_INTENT.get(cname)
            if intent is not None:
                by_cls[INTENT_TO_ID[intent]].append(idx)
        for cls_id, indices in by_cls.items():
            if max_per_source_class > 0 and len(indices) > max_per_source_class:
                indices = list(rng.choice(indices, size=max_per_source_class, replace=False))
            for idx in indices:
                b = _encode_pil_jpeg(affectnet_split[int(idx)]["image"])
                if b:
                    jobs.append((b, cls_id, aff_source_id))

    return jobs


def _run_pool(
    jobs: List[Tuple[bytes, int, int]],
    task_path: str,
    workers: int,
    min_conf: float,
    tag: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    feats: List[np.ndarray] = []
    labels: List[int] = []
    sources: List[int] = []
    t0 = time.time()
    total = len(jobs)

    if workers <= 1:
        _init_worker(task_path, min_conf)
        for done, job in enumerate(jobs, 1):
            out = _process_one(job)
            if out is not None:
                feats.append(out[0])
                labels.append(out[1])
                sources.append(out[2])
            if done % 2000 == 0 or done == total:
                dt = max(time.time() - t0, 1e-3)
                print(
                    f"[{tag}] {done}/{total} processed ({len(feats)} hits, "
                    f"{100.0 * len(feats) / done:.1f}%, {done / dt:.1f} img/s)",
                    flush=True,
                )
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(task_path, min_conf),
        ) as pool:
            for done, out in enumerate(pool.map(_process_one, jobs, chunksize=64), 1):
                if out is not None:
                    feats.append(out[0])
                    labels.append(out[1])
                    sources.append(out[2])
                if done % 2000 == 0 or done == total:
                    dt = max(time.time() - t0, 1e-3)
                    print(
                        f"[{tag}] {done}/{total} processed ({len(feats)} hits, "
                        f"{100.0 * len(feats) / done:.1f}%, {done / dt:.1f} img/s)",
                        flush=True,
                    )

    if not feats:
        return (
            np.zeros((0, FACIAL_FEATURE_DIM), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
        )
    return (
        np.stack(feats, axis=0).astype(np.float32),
        np.asarray(labels, dtype=np.int64),
        np.asarray(sources, dtype=np.int64),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest multi-dataset 84-D facial features for SETU.")
    parser.add_argument("--task-model", default="models/tasks/face_landmarker.task")
    parser.add_argument("--output", default="data/processed/facial_expressions_84d.npz")
    parser.add_argument("--summary-json", default="reports/facial_dataset_ingestion.json")
    parser.add_argument("--workers", type=int, default=min(6, max(2, os.cpu_count() or 4)))
    parser.add_argument("--min-conf", type=float, default=0.30)
    parser.add_argument("--max-train-per-source-class", type=int, default=0)
    parser.add_argument("--max-test-per-source-class", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from datasets import load_dataset
    from sklearn.model_selection import StratifiedShuffleSplit

    print("Loading datasets from HuggingFace cache / hub...", flush=True)
    raf_train = load_dataset("elipaluma/RAF-DB_Kaggle", split="train")
    raf_test = load_dataset("elipaluma/RAF-DB_Kaggle", split="test")
    aff_train = load_dataset("Mauregato/affectnet_short", split="train")
    aff_val = load_dataset("Mauregato/affectnet_short", split="val")

    # source_id: 0 = RAF-DB_Kaggle, 1 = AffectNet_short
    print("Preparing train/val pool jobs (no leakage with held-out splits)...", flush=True)
    train_jobs = _collect_jobs(
        raf_train, aff_train, raf_source_id=0, aff_source_id=1,
        max_per_source_class=args.max_train_per_source_class, seed=args.seed,
    )
    print(f"Total train+val candidate images: {len(train_jobs)}", flush=True)
    X_tv, y_tv, s_tv = _run_pool(train_jobs, args.task_model, args.workers, args.min_conf, "train+val")

    print("Preparing held-out test jobs (RAF-DB test + AffectNet val)...", flush=True)
    test_jobs = _collect_jobs(
        raf_test, aff_val, raf_source_id=0, aff_source_id=1,
        max_per_source_class=args.max_test_per_source_class, seed=args.seed + 1,
    )
    print(f"Total held-out test candidate images: {len(test_jobs)}", flush=True)
    X_test, y_test, s_test = _run_pool(test_jobs, args.task_model, args.workers, args.min_conf, "heldout-test")

    # Stratified train / val split keyed by (source * 10 + class)
    strata = s_tv * 10 + y_tv
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=args.val_fraction, random_state=args.seed)
    tr_idx, va_idx = next(splitter.split(X_tv, strata))

    X_train, y_train, s_train = X_tv[tr_idx], y_tv[tr_idx], s_tv[tr_idx]
    X_val, y_val, s_val = X_tv[va_idx], y_tv[va_idx], s_tv[va_idx]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        X_train=X_train,
        y_train=y_train,
        source_train=s_train,
        X_val=X_val,
        y_val=y_val,
        source_val=s_val,
        X_test=X_test,
        y_test=y_test,
        source_test=s_test,
        class_names=np.asarray(FACIAL_INTENT_CLASSES),
        source_names=np.asarray(["elipaluma/RAF-DB_Kaggle", "Mauregato/affectnet_short"]),
    )

    def _counts(y: np.ndarray) -> Dict[str, int]:
        return {FACIAL_INTENT_CLASSES[i]: int(np.sum(y == i)) for i in range(len(FACIAL_INTENT_CLASSES))}

    summary = {
        "feature_dim": FACIAL_FEATURE_DIM,
        "classes": list(FACIAL_INTENT_CLASSES),
        "sources": ["elipaluma/RAF-DB_Kaggle", "Mauregato/affectnet_short"],
        "train_candidates": len(train_jobs),
        "train_extracted": int(len(X_train)),
        "val_extracted": int(len(X_val)),
        "test_candidates": len(test_jobs),
        "test_extracted": int(len(X_test)),
        "train_class_counts": _counts(y_train),
        "val_class_counts": _counts(y_val),
        "test_class_counts": _counts(y_test),
        "output_path": str(out_path),
    }

    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nIngestion complete:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
