"""
Parallel raw-landmark extraction into unrotated SETU-Graph v3 caches.

Extracts raw images and videos from `data/raw/` using MediaPipe Holistic/Hands
WITHOUT stripping camera-space wrist rotation or arm/torso context.
Excludes Hindi Vowels per project scope.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import os
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zipfile

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from training.features.graph_v3 import (
    GRAPH_V3_FLAT_DIM,
    GRAPH_V3_GLOBAL_DIM,
    GRAPH_V3_NODE_DIM,
    GRAPH_V3_NUM_NODES,
    extract_graph_v3_frame,
    extract_graph_v3_sequence,
    pack_graph_v3_flat,
)

CLASSES_36: Tuple[str, ...] = tuple(chr(ord("A") + i) for i in range(26)) + tuple(str(d) for d in range(10))
CLASS_TO_IDX_36: Dict[str, int] = {c: i for i, c in enumerate(CLASSES_36)}

STATIC_ZIP_PATH = Path(
    "data/raw/NOT TRAINED/Static gestures of Indian Sign Language (ISL) for English Alphabet, Hindi Vowels and Numerals.zip"
)
REALSIGN_ROOT = Path("data/raw/NOT TRAINED/RealSign-Indian-Sign-Language-Dataset-main/RealSign-Indian-Sign-Language-Dataset-main/Dataset")
SETU_CUSTOM_ROOT = Path("data/raw/setu_custom/SETU")
AMRITA_RAW_ROOT = Path("data/raw/NOT TRAINED/sign project")
AMRITA_NPZ_REF = Path("data/processed/amrita_slr_sequences.npz")
FS_ROOT = Path("data/raw/NOT TRAINED/ISL-Fingerspelling")
REAL_NO_SIGN_ROOT = Path("data/raw/real_no_sign")
OUT_DIR = Path("data/processed/graph_v3")

# Module-level lazy MediaPipe singletons inside worker processes
_WORKER_HOLISTIC_STATIC: Any = None
_WORKER_HOLISTIC_VIDEO: Any = None
_WORKER_HANDS_STATIC: Any = None


def _get_holistic_static():
    global _WORKER_HOLISTIC_STATIC
    if _WORKER_HOLISTIC_STATIC is None:
        _WORKER_HOLISTIC_STATIC = mp.solutions.holistic.Holistic(
            static_image_mode=True,
            model_complexity=0,
            min_detection_confidence=0.38,
        )
    return _WORKER_HOLISTIC_STATIC


def _get_holistic_video():
    global _WORKER_HOLISTIC_VIDEO
    if _WORKER_HOLISTIC_VIDEO is None:
        _WORKER_HOLISTIC_VIDEO = mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=0,
            min_detection_confidence=0.38,
            min_tracking_confidence=0.38,
        )
    return _WORKER_HOLISTIC_VIDEO


def _get_hands_static():
    global _WORKER_HANDS_STATIC
    if _WORKER_HANDS_STATIC is None:
        _WORKER_HANDS_STATIC = mp.solutions.hands.Hands(
            static_image_mode=True,
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=0.32,
        )
    return _WORKER_HANDS_STATIC


def _resize_bgr_max(bgr: np.ndarray, max_side: int = 640) -> np.ndarray:
    h, w = bgr.shape[:2]
    if max(h, w) > max_side:
        s = max_side / float(max(h, w))
        return cv2.resize(bgr, (int(w * s), int(h * s)))
    return bgr


def _lm_to_list(lm_list: Any) -> Optional[List[List[float]]]:
    if lm_list is None:
        return None
    pts = getattr(lm_list, "landmark", lm_list)
    if not pts:
        return None
    return [[float(p.x), float(p.y), float(getattr(p, "z", 0.0))] for p in pts]


def _extract_holistic_or_hands_rgb(
    rgb: np.ndarray,
    static: bool = True,
    canonicalize_single_left: bool = False,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    hol = _get_holistic_static() if static else _get_holistic_video()
    res = hol.process(rgb)
    rh = _lm_to_list(res.right_hand_landmarks)
    lh = _lm_to_list(res.left_hand_landmarks)
    pose = _lm_to_list(res.pose_landmarks)
    if rh is None and lh is None:
        # Close-up photos without torso/face frequently fail Holistic ROI; recover via Hands
        hnd = _get_hands_static().process(rgb)
        if not hnd.multi_hand_landmarks:
            return None, None
        for idx, h_lms in enumerate(hnd.multi_hand_landmarks):
            pts = _lm_to_list(h_lms)
            lbl = hnd.multi_handedness[idx].classification[0].label if (hnd.multi_handedness and idx < len(hnd.multi_handedness)) else "Right"
            if lbl.lower() == "left":
                rh = pts if rh is None else rh
            else:
                lh = pts if lh is None else lh
    return extract_graph_v3_frame(
        rh, lh, pose,
        canonicalize_single_left=canonicalize_single_left,
        has_camera_orientation=True,
    )


def _canonical_static_label(folder_name: str) -> Optional[str]:
    up = folder_name.strip().upper()
    if up in ("E1", "E2"):
        return "E"
    if up in ("9A", "9B"):
        return "9"
    return up if up in CLASS_TO_IDX_36 else None


def _natural_num_key(name: str) -> Tuple[str, int, str]:
    m = re.search(r"(\d+)(?!.*\d)", name)
    return (os.path.dirname(name), int(m.group(1)) if m else -1, os.path.basename(name))


def _worker_static_zip_chunk(tasks: List[Tuple[str, int, str, str]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Processes chunk of `(entry_name, y_idx, split, group_tag)` from STATIC_ZIP_PATH."""
    nodes_l, gvec_l, y_l, sp_l, grp_l = [], [], [], [], []
    with zipfile.ZipFile(STATIC_ZIP_PATH, "r") as zf:
        for entry, y_idx, split_name, grp in tasks:
            buf = np.frombuffer(zf.read(entry), np.uint8)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            bgr = _resize_bgr_max(bgr, 640)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            n, g = _extract_holistic_or_hands_rgb(rgb, static=True, canonicalize_single_left=True)
            if n is not None and g is not None:
                nodes_l.append(n)
                gvec_l.append(g)
                y_l.append(y_idx)
                sp_l.append(split_name)
                grp_l.append(grp)
    if not nodes_l:
        return (
            np.zeros((0, GRAPH_V3_NUM_NODES, GRAPH_V3_NODE_DIM), dtype=np.float32),
            np.zeros((0, GRAPH_V3_GLOBAL_DIM), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype="<U8"),
            np.zeros((0,), dtype="<U40"),
        )
    return (
        np.stack(nodes_l, axis=0),
        np.stack(gvec_l, axis=0),
        np.asarray(y_l, dtype=np.int64),
        np.asarray(sp_l, dtype="<U8"),
        np.asarray(grp_l, dtype="<U40"),
    )


def extract_static_zip(max_per_class: int = 650, workers: int = 8, force: bool = False) -> Path:
    out_path = OUT_DIR / "static_unrotated_36class.npz"
    if out_path.exists() and not force:
        print(f"[SKIP] {out_path} already exists")
        return out_path

    # Bucket zip entries by (label, age_group, sleeve)
    buckets: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    with zipfile.ZipFile(STATIC_ZIP_PATH, "r") as zf:
        for name in zf.namelist():
            if not name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            if "/Hindi Vowels/" in name:
                continue
            parts = name.split("/")
            if "/English Alphabet/" in name:
                lbl = _canonical_static_label(name.split("/English Alphabet/")[1].split("/")[0])
            elif "/Numerals/" in name:
                lbl = _canonical_static_label(name.split("/Numerals/")[1].split("/")[0])
            else:
                lbl = None
            if lbl is None:
                continue
            age = parts[2] if len(parts) > 2 else "unk"
            sleeve = "Full" if "Full" in (parts[3] if len(parts) > 3 else "") else "Half"
            buckets[(lbl, f"{age[:6]}_{sleeve}")].append(name)

    by_label: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for (lbl, grp), entries in buckets.items():
        entries.sort(key=_natural_num_key)
        for e in entries:
            by_label[lbl].append((e, grp))

    tasks: List[Tuple[str, int, str, str]] = []
    for lbl in CLASSES_36:
        subgroups: Dict[str, List[str]] = defaultdict(list)
        for entry, grp in by_label[lbl]:
            subgroups[grp].append(entry)
        n_sub = max(len(subgroups), 1)
        per_sub_cap = max(1, int(np.ceil(max_per_class / n_sub)))
        picked_for_cls = 0
        for grp, entries in sorted(subgroups.items()):
            # Uniform end-to-end sampling without slicing off tail subjects, then contiguous 75/12.5/12.5 split
            if len(entries) <= per_sub_cap:
                sampled = entries
            else:
                pick_idx = np.linspace(0, len(entries) - 1, per_sub_cap, dtype=np.int64)
                sampled = [entries[int(i)] for i in pick_idx]
            m = len(sampled)
            n_tr = max(1, int(round(m * 0.75)))
            n_va = max(1, int(round(m * 0.125))) if m >= 6 else 0
            for idx, entry in enumerate(sampled):
                sp = "train" if idx < n_tr else ("val" if idx < n_tr + n_va else "test")
                tasks.append((entry, CLASS_TO_IDX_36[lbl], sp, grp))
                picked_for_cls += 1
        print(f"  Static ZIP {lbl}: queued {picked_for_cls} imgs across {n_sub} groups")

    chunk_size = max(1, len(tasks) // max(workers * 3, 1))
    chunks = [tasks[i : i + chunk_size] for i in range(0, len(tasks), chunk_size)]
    nodes_all, gvec_all, y_all, sp_all, grp_all = [], [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for done_idx, (n_c, g_c, y_c, s_c, gr_c) in enumerate(ex.map(_worker_static_zip_chunk, chunks), 1):
            if len(y_c) > 0:
                nodes_all.append(n_c)
                gvec_all.append(g_c)
                y_all.append(y_c)
                sp_all.append(s_c)
                grp_all.append(gr_c)
            if done_idx % 4 == 0 or done_idx == len(chunks):
                print(f"  Static ZIP progress: {done_idx}/{len(chunks)} chunks")

    nodes_arr = np.concatenate(nodes_all, axis=0)
    gvec_arr = np.concatenate(gvec_all, axis=0)
    y_arr = np.concatenate(y_all, axis=0)
    sp_arr = np.concatenate(sp_all, axis=0)
    grp_arr = np.concatenate(grp_all, axis=0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        nodes=nodes_arr,
        gvec=gvec_arr,
        y=y_arr,
        splits=sp_arr,
        groups=grp_arr,
        classes=np.asarray(CLASSES_36),
    )
    print(f"[SAVED] {out_path}: N={len(y_arr)} (train={np.sum(sp_arr=='train')}, val={np.sum(sp_arr=='val')}, test={np.sum(sp_arr=='test')})")
    return out_path


def _worker_realsign_chunk(tasks: List[Tuple[str, int, str]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hands = _get_hands_static()
    nodes_l, gvec_l, y_l, sp_l = [], [], [], []
    for path_str, y_idx, sp in tasks:
        bgr = cv2.imread(path_str)
        if bgr is None:
            continue
        rgb = cv2.cvtColor(_resize_bgr_max(bgr, 480), cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)
        if not res.multi_hand_landmarks:
            continue
        rh, lh = None, None
        for idx, h_lms in enumerate(res.multi_hand_landmarks):
            pts = _lm_to_list(h_lms)
            lbl = "Right"
            if res.multi_handedness and idx < len(res.multi_handedness):
                lbl = res.multi_handedness[idx].classification[0].label
            # Non-selfie photos invert Hands handedness label relative to Holistic anatomical hand
            if lbl.lower() == "left":
                rh = pts if rh is None else rh
            else:
                lh = pts if lh is None else lh
        n, g = extract_graph_v3_frame(rh, lh, None, canonicalize_single_left=True, has_camera_orientation=True)
        nodes_l.append(n)
        gvec_l.append(g)
        y_l.append(y_idx)
        sp_l.append(sp)
    if not nodes_l:
        return (
            np.zeros((0, GRAPH_V3_NUM_NODES, GRAPH_V3_NODE_DIM), dtype=np.float32),
            np.zeros((0, GRAPH_V3_GLOBAL_DIM), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype="<U8"),
        )
    return np.stack(nodes_l), np.stack(gvec_l), np.asarray(y_l, np.int64), np.asarray(sp_l, "<U8")


def extract_realsign(max_train_per_class: int = 1000, workers: int = 8, force: bool = False) -> Path:
    out_path = OUT_DIR / "realsign_unrotated_26class.npz"
    if out_path.exists() and not force:
        print(f"[SKIP] {out_path} already exists")
        return out_path

    tasks: List[Tuple[str, int, str]] = []
    split_map = {"Training": ("train", max_train_per_class), "Validation": ("val", 99999), "Testing": ("test", 99999)}
    for folder, (sp, cap) in split_map.items():
        base = REALSIGN_ROOT / folder
        if not base.exists():
            continue
        for c_dir in sorted(base.iterdir()):
            lbl = c_dir.name.strip().upper()
            if lbl not in CLASS_TO_IDX_36:
                continue
            imgs = sorted((p for p in c_dir.glob("*.*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")), key=lambda p: _natural_num_key(p.name))
            if len(imgs) > cap:
                pick_idx = np.linspace(0, len(imgs) - 1, cap, dtype=np.int64)
                imgs = [imgs[int(i)] for i in pick_idx]
            for p in imgs:
                tasks.append((str(p), CLASS_TO_IDX_36[lbl], sp))

    chunk_size = max(1, len(tasks) // max(workers * 3, 1))
    chunks = [tasks[i : i + chunk_size] for i in range(0, len(tasks), chunk_size)]
    nodes_all, gvec_all, y_all, sp_all = [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for n_c, g_c, y_c, s_c in ex.map(_worker_realsign_chunk, chunks):
            if len(y_c) > 0:
                nodes_all.append(n_c)
                gvec_all.append(g_c)
                y_all.append(y_c)
                sp_all.append(s_c)

    nodes_arr = np.concatenate(nodes_all, axis=0)
    gvec_arr = np.concatenate(gvec_all, axis=0)
    y_arr = np.concatenate(y_all, axis=0)
    sp_arr = np.concatenate(sp_all, axis=0)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, nodes=nodes_arr, gvec=gvec_arr, y=y_arr, splits=sp_arr, classes=np.asarray(CLASSES_36[:26]))
    print(f"[SAVED] {out_path}: N={len(y_arr)} (train={np.sum(sp_arr=='train')}, val={np.sum(sp_arr=='val')}, test={np.sum(sp_arr=='test')})")
    return out_path


def _extract_video_landmarks(
    video_path: Path,
    max_frames: int = 120,
    stride: int = 1,
    static_mode: bool = False,
) -> Tuple[List[Optional[List[List[float]]]], List[Optional[List[List[float]]]], List[Optional[List[List[float]]]], float]:
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if not np.isfinite(fps) or fps < 5.0:
        fps = 30.0
    hol = _get_holistic_static() if static_mode else mp.solutions.holistic.Holistic(
        static_image_mode=False, model_complexity=0, min_detection_confidence=0.38, min_tracking_confidence=0.38
    )
    hnd = mp.solutions.hands.Hands(
        static_image_mode=False, max_num_hands=2, model_complexity=0, min_detection_confidence=0.32, min_tracking_confidence=0.32
    )
    rh_l, lh_l, pose_l = [], [], []
    idx = 0
    while len(rh_l) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            rgb = cv2.cvtColor(_resize_bgr_max(frame, 640), cv2.COLOR_BGR2RGB)
            res = hol.process(rgb)
            rh_pts = _lm_to_list(res.right_hand_landmarks)
            lh_pts = _lm_to_list(res.left_hand_landmarks)
            if rh_pts is None and lh_pts is None:
                hres = hnd.process(rgb)
                for h_i, h_lms in enumerate(hres.multi_hand_landmarks or []):
                    pts = _lm_to_list(h_lms)
                    lbl = hres.multi_handedness[h_i].classification[0].label if (hres.multi_handedness and h_i < len(hres.multi_handedness)) else "Right"
                    if lbl.lower() == "left":
                        rh_pts = pts if rh_pts is None else rh_pts
                    else:
                        lh_pts = pts if lh_pts is None else lh_pts
            rh_l.append(rh_pts)
            lh_l.append(lh_pts)
            pose_l.append(_lm_to_list(res.pose_landmarks))
        idx += 1
    cap.release()
    hnd.close()
    if not static_mode:
        hol.close()
    dt = float(stride) / fps
    return rh_l, lh_l, pose_l, dt


def extract_custom(force: bool = False) -> Path:
    out_path = OUT_DIR / "setu_custom_graph_v3.npz"
    if out_path.exists() and not force:
        print(f"[SKIP] {out_path} already exists")
        return out_path

    nodes_l, gvec_l, y_l, sp_l = [], [], [], []
    for c_dir in sorted(SETU_CUSTOM_ROOT.iterdir()):
        lbl = c_dir.name.strip().upper()
        if lbl not in CLASS_TO_IDX_36:
            continue
        cid = CLASS_TO_IDX_36[lbl]
        files = sorted(c_dir.iterdir())
        n_files = len(files)
        for idx, p in enumerate(files):
            sp = "test" if idx == n_files - 1 else ("val" if n_files >= 3 and idx == n_files - 2 else "train")
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                bgr = cv2.imread(str(p))
                if bgr is None:
                    continue
                n, g = _extract_holistic_or_hands_rgb(
                    cv2.cvtColor(_resize_bgr_max(bgr, 640), cv2.COLOR_BGR2RGB),
                    static=True,
                    canonicalize_single_left=True,
                )
                if n is not None and g is not None:
                    nodes_l.append(n); gvec_l.append(g); y_l.append(cid); sp_l.append(sp)
            elif p.suffix.lower() in (".mp4", ".mov", ".avi"):
                rh, lh, pose, dt = _extract_video_landmarks(p, max_frames=24, stride=2, static_mode=False)
                if rh:
                    ns, gs = extract_graph_v3_sequence(rh, lh, pose, dt_array=dt, canonicalize_single_left=True)
                    valid_idx = np.where((gs[:, 68] > 0.5) | (gs[:, 69] > 0.5))[0]
                    if len(valid_idx) >= 4:
                        mid = valid_idx[len(valid_idx) // 4 : (3 * len(valid_idx)) // 4]
                        valid_idx = mid if len(mid) > 0 else valid_idx
                    for k in valid_idx[::2]:
                        nodes_l.append(ns[k]); gvec_l.append(gs[k]); y_l.append(cid); sp_l.append(sp)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nodes_arr = np.stack(nodes_l) if nodes_l else np.zeros((0, GRAPH_V3_NUM_NODES, GRAPH_V3_NODE_DIM), np.float32)
    gvec_arr = np.stack(gvec_l) if gvec_l else np.zeros((0, GRAPH_V3_GLOBAL_DIM), np.float32)
    y_arr = np.asarray(y_l, np.int64)
    sp_arr = np.asarray(sp_l, "<U8")
    np.savez_compressed(out_path, nodes=nodes_arr, gvec=gvec_arr, y=y_arr, splits=sp_arr, classes=np.asarray(CLASSES_36[:26]))
    print(f"[SAVED] {out_path}: N={len(y_arr)} (train={np.sum(sp_arr=='train')}, val={np.sum(sp_arr=='val')}, test={np.sum(sp_arr=='test')})")
    return out_path


def _clean_amrita_folder_name(name: str) -> str:
    raw = re.sub(r"^\d+\.\s*", "", name.strip()).lower().replace(" ", "_")
    aliases = {
        "youareperfect": "you_are_perfect",
        "goodmorning": "good_morning",
        "thankyou": "thank_you",
        "areyoufree": "are_you_free",
    }
    return aliases.get(raw, raw)


def _worker_amrita_video(item: Tuple[str, int, str, str]) -> Tuple[np.ndarray, float, int, str, str]:
    vid_path, y_idx, split_name, sid = item
    rh, lh, pose, dt = _extract_video_landmarks(Path(vid_path), max_frames=120, stride=1, static_mode=False)
    if len(rh) < 4:
        return np.zeros((0, GRAPH_V3_FLAT_DIM), np.float32), dt, y_idx, split_name, sid
    ns, gs = extract_graph_v3_sequence(rh, lh, pose, dt_array=dt, canonicalize_single_left=False, has_camera_orientation=True)
    return pack_graph_v3_flat(ns, gs), dt, y_idx, split_name, sid


def extract_amrita_dynamic(workers: int = 8, force: bool = False) -> Path:
    out_path = OUT_DIR / "amrita_raw_49class_graph_v3.npz"
    if out_path.exists() and not force:
        print(f"[SKIP] {out_path} already exists")
        return out_path

    # Reuse exact existing split assignments from amrita_slr_sequences.npz keyed by (class_idx_name, filename)
    ref = np.load(AMRITA_NPZ_REF, allow_pickle=True)
    ref_classes = [str(c) for c in ref["classes"].tolist()]
    ref_split_lookup: Dict[Tuple[str, str], str] = {}
    for yi, sp, sid in zip(ref["y"].tolist(), ref["splits"].tolist(), ref["sample_ids"].tolist()):
        ref_split_lookup[(ref_classes[yi], str(sid))] = str(sp)

    class_names = sorted({_clean_amrita_folder_name(d.name) for d in AMRITA_RAW_ROOT.iterdir() if d.is_dir()})
    if "no_sign" not in class_names:
        class_names.append("no_sign")
    c_to_idx = {c: i for i, c in enumerate(class_names)}

    tasks: List[Tuple[str, int, str, str]] = []
    for c_dir in sorted(AMRITA_RAW_ROOT.iterdir()):
        if not c_dir.is_dir():
            continue
        cname = _clean_amrita_folder_name(c_dir.name)
        vids = sorted(c_dir.glob("*.mp4"))
        for idx, vp in enumerate(vids):
            sp = ref_split_lookup.get((cname, vp.name))
            if sp is None:
                sp = "test" if idx == 0 else ("val" if idx == 1 else "train")
            tasks.append((str(vp), c_to_idx[cname], sp, vp.name))

    # Add real_no_sign videos across splits (one per split)
    for idx, nsvp in enumerate(sorted(REAL_NO_SIGN_ROOT.glob("*.mp4"))):
        sp = ["train", "val", "test"][idx % 3]
        tasks.append((str(nsvp), c_to_idx["no_sign"], sp, nsvp.name))

    flats, offsets, dts, ys, sps, sids = [], [0], [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for done_idx, (flat, dt, y_i, sp, sid) in enumerate(ex.map(_worker_amrita_video, tasks), 1):
            if len(flat) == 0:
                continue
            flats.append(flat)
            offsets.append(offsets[-1] + len(flat))
            dts.append(dt)
            ys.append(y_i)
            sps.append(sp)
            sids.append(sid)
            if done_idx % 100 == 0 or done_idx == len(tasks):
                print(f"  Amrita video progress: {done_idx}/{len(tasks)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    flat_all = np.concatenate(flats, axis=0) if flats else np.zeros((0, GRAPH_V3_FLAT_DIM), np.float32)
    np.savez_compressed(
        out_path,
        flat=flat_all,
        offsets=np.asarray(offsets, dtype=np.int64),
        dt=np.asarray(dts, dtype=np.float32),
        y=np.asarray(ys, dtype=np.int64),
        splits=np.asarray(sps, dtype="<U8"),
        sample_ids=np.asarray(sids, dtype="<U48"),
        classes=np.asarray(class_names),
    )
    print(f"[SAVED] {out_path}: clips={len(ys)}, frames={len(flat_all)}, classes={len(class_names)}")
    return out_path


def _worker_fs_video(item: Tuple[str, str, str, str]) -> Tuple[np.ndarray, float, str, str, str]:
    vid_path, uid, transcript, split_name = item
    rh, lh, pose, dt = _extract_video_landmarks(Path(vid_path), max_frames=180, stride=1, static_mode=False)
    if len(rh) < 6:
        return np.zeros((0, GRAPH_V3_FLAT_DIM), np.float32), dt, uid, transcript, split_name
    ns, gs = extract_graph_v3_sequence(rh, lh, pose, dt_array=dt, canonicalize_single_left=False, has_camera_orientation=True)
    return pack_graph_v3_flat(ns, gs), dt, uid, transcript, split_name


def extract_fingerspelling(max_train: int = 240, max_val: int = 40, max_test: int = 80, workers: int = 8, force: bool = False) -> Path:
    out_path = OUT_DIR / "isl_fingerspelling_graph_v3.npz"
    if out_path.exists() and not force:
        print(f"[SKIP] {out_path} already exists")
        return out_path

    df_sp = pd.read_csv(FS_ROOT / "signer_split.csv")
    df_tx = pd.read_csv(FS_ROOT / "fingerspelling_annotations_updated.csv")
    tx_map = {str(r.uid): str(r.text).strip().upper() for r in df_tx.itertuples(index=False)}

    # Keep alphanumeric-only transcripts cleanly matching A-Z & 0-9 vocabulary
    def _clean_text(s: str) -> str:
        return re.sub(r"[^A-Z0-9]", "", s.upper())

    rows_tr, rows_va, rows_te = [], [], []
    for r in df_sp.itertuples(index=False):
        uid = str(r.uid)
        txt = _clean_text(tx_map.get(uid, ""))
        vp = FS_ROOT / "videos" / f"{uid}.mp4"
        if not txt or not vp.exists():
            continue
        if r.split == "test":
            rows_te.append((str(vp), uid, txt, "test"))
        elif r.signer == "signer_01":
            rows_va.append((str(vp), uid, txt, "val"))
        else:
            rows_tr.append((str(vp), uid, txt, "train"))

    def _even_pick(lst: List[Tuple[str, str, str, str]], cap: int) -> List[Tuple[str, str, str, str]]:
        if len(lst) <= cap:
            return lst
        stride = max(1, len(lst) // cap)
        return lst[::stride][:cap]

    tasks = _even_pick(rows_tr, max_train) + _even_pick(rows_va, max_val) + _even_pick(rows_te, max_test)
    flats, offsets, dts, uids, txs, sps = [], [0], [], [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for done_idx, (flat, dt, uid, tx, sp) in enumerate(ex.map(_worker_fs_video, tasks), 1):
            if len(flat) == 0:
                continue
            flats.append(flat)
            offsets.append(offsets[-1] + len(flat))
            dts.append(dt)
            uids.append(uid)
            txs.append(tx)
            sps.append(sp)
            if done_idx % 50 == 0 or done_idx == len(tasks):
                print(f"  ISL-FS progress: {done_idx}/{len(tasks)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    flat_all = np.concatenate(flats, axis=0) if flats else np.zeros((0, GRAPH_V3_FLAT_DIM), np.float32)
    np.savez_compressed(
        out_path,
        flat=flat_all,
        offsets=np.asarray(offsets, dtype=np.int64),
        dt=np.asarray(dts, dtype=np.float32),
        uids=np.asarray(uids, dtype="<U32"),
        transcripts=np.asarray(txs, dtype="<U48"),
        splits=np.asarray(sps, dtype="<U8"),
    )
    print(f"[SAVED] {out_path}: clips={len(uids)}, frames={len(flat_all)}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract raw datasets into SETU-Graph v3 caches")
    parser.add_argument("--only", choices=("static", "realsign", "custom", "amrita", "fingerspelling", "all"), default="all")
    parser.add_argument("--static-per-class", type=int, default=650)
    parser.add_argument("--realsign-train-per-class", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=min(8, max(2, (os.cpu_count() or 4) // 2)))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.only in ("static", "all"):
        extract_static_zip(max_per_class=args.static_per_class, workers=args.workers, force=args.force)
    if args.only in ("realsign", "all"):
        extract_realsign(max_train_per_class=args.realsign_train_per_class, workers=args.workers, force=args.force)
    if args.only in ("custom", "all"):
        extract_custom(force=args.force)
    if args.only in ("amrita", "all"):
        extract_amrita_dynamic(workers=args.workers, force=args.force)
    if args.only in ("fingerspelling", "all"):
        extract_fingerspelling(workers=args.workers, force=args.force)


if __name__ == "__main__":
    main()
