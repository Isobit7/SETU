"""SETU — Build Paired (RGB Crop + 84-D Blendshape/FACS + Eye-Roll) Facial Metadata.

Extracts 84-D ARKit blendshape + FACS geometric vectors and inter-ocular roll
angles aligned 1:1 with `tr_pool` (`RAF-DB train` + `AffectNet train`) and
`test_records` (`RAF-DB test` + `AffectNet val`) from `train_facial_expression_vision.py`.

Outputs:
  data/processed/facial/facial_paired_meta.npz
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import datasets
import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from training.features.facial_geometry import FACIAL_FEATURE_DIM, extract_facial_84d
from training.ingest_facial_datasets import AFFECTNET_NAME_TO_INTENT, INTENT_TO_ID, RAFDB_ID_TO_INTENT

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("GLOG_minloglevel", "3")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("SETU.BuildPairedFacial")

OUT_PATH = ROOT_DIR / "data" / "processed" / "facial" / "facial_paired_meta.npz"
TASK_PATH = ROOT_DIR / "models" / "tasks" / "face_landmarker.task"

_WORKER_LANDMARKER = None


def _init_worker(task_path: str) -> None:
    global _WORKER_LANDMARKER
    import mediapipe as mp

    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=task_path),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.30,
        output_face_blendshapes=True,
    )
    _WORKER_LANDMARKER = mp.tasks.vision.FaceLandmarker.create_from_options(opts)


def _process_bytes(raw_bytes: bytes) -> Tuple[np.ndarray, float]:
    import mediapipe as mp

    zero_v = np.zeros(FACIAL_FEATURE_DIM, dtype=np.float32)
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return zero_v, 0.0
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    if h < 192 or w < 192:
        rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_CUBIC)
    padded = cv2.copyMakeBorder(rgb, 40, 40, 40, 40, cv2.BORDER_REPLICATE)
    res = _WORKER_LANDMARKER.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=padded))
    if not res.face_landmarks or not res.face_blendshapes:
        return zero_v, 0.0
    lms = res.face_landmarks[0]
    feat = extract_facial_84d(lms, res.face_blendshapes[0])
    if not np.isfinite(feat).all() or float(feat[FACIAL_FEATURE_DIM - 1]) < 0.5:
        return zero_v, 0.0
    roll_deg = 0.0
    if len(lms) > 362:
        lx = 0.5 * (float(lms[33].x) + float(lms[133].x))
        ly = 0.5 * (float(lms[33].y) + float(lms[133].y))
        rx = 0.5 * (float(lms[362].x) + float(lms[263].x))
        ry = 0.5 * (float(lms[362].y) + float(lms[263].y))
        dx, dy = rx - lx, ry - ly
        if (dx * dx + dy * dy) > 1e-4:
            ang = math.degrees(math.atan2(dy, dx))
            if 1.5 < abs(ang) < 42.0:
                roll_deg = float(ang)
    return feat.astype(np.float32), roll_deg


def _encode_split_records(records: List[Tuple[object, int, int, int]]) -> List[bytes]:
    out: List[bytes] = []
    for split_obj, row_idx, _, _ in records:
        im = split_obj[int(row_idx)]["image"]
        if not isinstance(im, Image.Image):
            im = Image.fromarray(np.asarray(im))
        rgb = np.asarray(im.convert("RGB"))
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        out.append(buf.tobytes() if ok else b"")
    return out


def _extract_batch(records: List[Tuple[object, int, int, int]], tag: str, workers: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    t0 = time.perf_counter()
    jobs = _encode_split_records(records)
    total = len(jobs)
    vecs = np.zeros((total, FACIAL_FEATURE_DIM), dtype=np.float32)
    rolls = np.zeros((total,), dtype=np.float32)
    hits = 0

    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(TASK_PATH),)) as pool:
        for i, (vec, roll) in enumerate(pool.map(_process_bytes, jobs, chunksize=64)):
            vecs[i] = vec
            rolls[i] = roll
            if float(vec[FACIAL_FEATURE_DIM - 1]) >= 0.5:
                hits += 1
            if (i + 1) % 5000 == 0 or (i + 1) == total:
                dt = max(time.perf_counter() - t0, 1e-3)
                logger.info("[%s] %d/%d (%d hits, %.1f%%, %.1f img/s)", tag, i + 1, total, hits, 100.0 * hits / (i + 1), (i + 1) / dt)
    return vecs, rolls


def main() -> None:
    if not TASK_PATH.exists():
        raise FileNotFoundError(f"FaceLandmarker task missing at {TASK_PATH}")

    ds_raf = datasets.load_dataset("elipaluma/RAF-DB_Kaggle")
    ds_aff = datasets.load_dataset("Mauregato/affectnet_short")
    aff_names = ds_aff["train"].features["label"].names

    def extract_raf(split_obj, src_id: int) -> List[Tuple]:
        out = []
        for idx, y_raw in enumerate(split_obj["label"]):
            intent = RAFDB_ID_TO_INTENT.get(int(y_raw))
            if intent is not None:
                out.append((split_obj, idx, INTENT_TO_ID[intent], src_id))
        return out

    def extract_aff(split_obj, src_id: int) -> List[Tuple]:
        out = []
        for idx, y_raw in enumerate(split_obj["label"]):
            intent = AFFECTNET_NAME_TO_INTENT.get(aff_names[int(y_raw)].lower())
            if intent is not None:
                out.append((split_obj, idx, INTENT_TO_ID[intent], src_id))
        return out

    tr_pool = extract_raf(ds_raf["train"], 0) + extract_aff(ds_aff["train"], 1)
    test_records = extract_raf(ds_raf["test"], 0) + extract_aff(ds_aff["val"], 1)
    logger.info("Extracting paired 84-D + roll metadata: tr_pool=%d, test=%d", len(tr_pool), len(test_records))

    tr_vecs, tr_rolls = _extract_batch(tr_pool, tag="train_pool", workers=8)
    te_vecs, te_rolls = _extract_batch(test_records, tag="heldout_test", workers=8)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_PATH,
        tr_pool_vec84=tr_vecs.astype(np.float16),
        tr_pool_roll=tr_rolls.astype(np.float32),
        test_vec84=te_vecs.astype(np.float16),
        test_roll=te_rolls.astype(np.float32),
    )
    logger.info("Saved paired metadata to %s (%.2f MB)", OUT_PATH, OUT_PATH.stat().st_size / (1024 * 1024))


if __name__ == "__main__":
    main()
