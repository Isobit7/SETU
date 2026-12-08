"""SETU — Facial Non-Manual Marker (NMM) 84-D Geometry & Blendshape Feature Extractor.

Builds a mirror-invariant, scale-invariant, and roll-aligned 84-D vector per face:
  - [0..52)  : Symmetrized MediaPipe FaceLandmarker 52 ARKit blendshapes
               (symmetric L/R channels store mean(L, R) in Left and |L - R| in Right)
  - [52..84) : 32 normalized FACS geometric ratios from canonical 468 face landmarks
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union
import numpy as np

FACIAL_INTENT_CLASSES: Tuple[str, ...] = (
    "neutral",
    "question_surprise",
    "happy_polite",
    "angry_negation",
    "distress_pain",
    "sad_unwell",
)

BLENDSHAPE_DIM = 52
FACIAL_GEOM_DIM = 32
FACIAL_FEATURE_DIM = BLENDSHAPE_DIM + FACIAL_GEOM_DIM  # 84

MEDIAPIPE_BLENDSHAPE_NAMES: Tuple[str, ...] = (
    "_neutral",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
)

_BLENDSHAPE_INDEX: Dict[str, int] = {name: i for i, name in enumerate(MEDIAPIPE_BLENDSHAPE_NAMES)}

# Lateral pairs where mirroring swaps Left <-> Right; converted into (mean(L, R), |L - R|)
_BLENDSHAPE_LR_PAIRS: Tuple[Tuple[int, int], ...] = tuple(
    (_BLENDSHAPE_INDEX[name], _BLENDSHAPE_INDEX[name[:-4] + "Right"])
    for name in MEDIAPIPE_BLENDSHAPE_NAMES
    if name.endswith("Left") and (name[:-4] + "Right") in _BLENDSHAPE_INDEX
)

# Canonical MediaPipe Face Mesh landmark indices (all < 400)
_FOREHEAD = 10
_CHIN = 152
_NOSE_BRIDGE = 168
_NOSE_MID = 6
_NOSE_TIP = 1
_NOSTRIL_L, _NOSTRIL_R = 49, 279

_EYE_OUTER_L, _EYE_OUTER_R = 33, 263
_EYE_INNER_L, _EYE_INNER_R = 133, 362
_EYE_TOP_L, _EYE_TOP_R = 159, 386
_EYE_BOT_L, _EYE_BOT_R = 145, 374

_BROW_INNER_L, _BROW_INNER_R = 55, 285
_BROW_MID_L, _BROW_MID_R = 105, 334
_BROW_OUTER_L, _BROW_OUTER_R = 70, 300

_CHEEK_L, _CHEEK_R = 116, 345
_LIP_OUTER_TOP, _LIP_OUTER_BOT = 0, 17
_LIP_INNER_TOP, _LIP_INNER_BOT = 13, 14
_MOUTH_CORNER_L, _MOUTH_CORNER_R = 61, 291


def _parse_blendshape_scores(face_blendshapes: Optional[Any]) -> np.ndarray:
    """Extracts canonical 52-D blendshape array with mirror-invariant L/R symmetrization."""
    vec = np.zeros(BLENDSHAPE_DIM, dtype=np.float32)
    if not face_blendshapes:
        return vec

    # Accept list[Category], Result.face_blendshapes[0], dict[str, float], or flat 52-float sequence
    items: Any = face_blendshapes
    if hasattr(items, "categories"):
        items = items.categories
    elif isinstance(items, (list, tuple)) and items and isinstance(items[0], (list, tuple)) or (
        isinstance(items, (list, tuple)) and items and hasattr(items[0], "categories")
    ):
        first = items[0]
        items = first.categories if hasattr(first, "categories") else first

    if isinstance(items, dict):
        for name, val in items.items():
            idx = _BLENDSHAPE_INDEX.get(str(name))
            if idx is not None:
                vec[idx] = float(val)
    elif isinstance(items, np.ndarray) and items.ndim == 1 and len(items) == BLENDSHAPE_DIM:
        vec[:] = items.astype(np.float32)
    elif isinstance(items, (list, tuple)) and items:
        if isinstance(items[0], (int, float, np.floating)):
            n = min(len(items), BLENDSHAPE_DIM)
            vec[:n] = np.asarray(items[:n], dtype=np.float32)
        else:
            for cat in items:
                cname = getattr(cat, "category_name", None) or (cat.get("categoryName") if isinstance(cat, dict) else None)
                score = getattr(cat, "score", None)
                if score is None and isinstance(cat, dict):
                    score = cat.get("score", 0.0)
                if cname in _BLENDSHAPE_INDEX and score is not None:
                    vec[_BLENDSHAPE_INDEX[cname]] = float(score)

    for l_idx, r_idx in _BLENDSHAPE_LR_PAIRS:
        lv, rv = float(vec[l_idx]), float(vec[r_idx])
        vec[l_idx] = 0.5 * (lv + rv)
        vec[r_idx] = abs(lv - rv)

    return vec


def _landmarks_to_array(face_landmarks: Optional[Any]) -> Optional[np.ndarray]:
    """Converts list/array of MediaPipe face landmarks to shape (N, 3) float32."""
    if face_landmarks is None:
        return None
    if isinstance(face_landmarks, np.ndarray):
        if face_landmarks.ndim == 2 and face_landmarks.shape[0] >= 400 and face_landmarks.shape[1] >= 2:
            if face_landmarks.shape[1] >= 3:
                return face_landmarks[:, :3].astype(np.float32, copy=False)
            z = np.zeros((face_landmarks.shape[0], 1), dtype=np.float32)
            return np.concatenate([face_landmarks.astype(np.float32), z], axis=1)
        return None

    n = len(face_landmarks)
    if n < 400:
        return None
    out = np.zeros((n, 3), dtype=np.float32)
    for i, lm in enumerate(face_landmarks):
        if hasattr(lm, "x"):
            out[i, 0] = float(lm.x)
            out[i, 1] = float(lm.y)
            out[i, 2] = float(getattr(lm, "z", 0.0))
        elif isinstance(lm, dict):
            out[i, 0] = float(lm.get("x", 0.0))
            out[i, 1] = float(lm.get("y", 0.0))
            out[i, 2] = float(lm.get("z", 0.0))
        else:
            out[i, 0] = float(lm[0])
            out[i, 1] = float(lm[1])
            out[i, 2] = float(lm[2]) if len(lm) > 2 else 0.0
    return out


def extract_facial_geometry_32d(face_landmarks: Optional[Any]) -> np.ndarray:
    """Computes 32 scale-, roll-, and mirror-invariant FACS geometric ratios."""
    out = np.zeros(FACIAL_GEOM_DIM, dtype=np.float32)
    pts = _landmarks_to_array(face_landmarks)
    if pts is None:
        return out

    eye_l = pts[_EYE_OUTER_L]
    eye_r = pts[_EYE_OUTER_R]
    dx = float(eye_r[0] - eye_l[0])
    dy = float(eye_r[1] - eye_l[1])
    iod = math.hypot(dx, dy)
    if iod < 1e-4:
        return out

    # Align coordinates around nose bridge with upright eye-line roll stabilization
    anchor = pts[_NOSE_BRIDGE]
    shifted = (pts - anchor) / iod
    flipped_x = dx < 0.0
    if flipped_x:
        theta = -math.atan2(dy, -dx)
    else:
        theta = -math.atan2(dy, dx)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    sx = -shifted[:, 0] if flipped_x else shifted[:, 0]
    rx = sx * cos_t - shifted[:, 1] * sin_t
    ry = sx * sin_t + shifted[:, 1] * cos_t
    rz = shifted[:, 2]

    def _dist(a: int, b: int) -> float:
        return float(math.hypot(rx[a] - rx[b], ry[a] - ry[b]))

    def _sym(v_l: float, v_r: float) -> Tuple[float, float]:
        return 0.5 * (v_l + v_r), abs(v_l - v_r)

    # Eye-to-brow lifts (negative Y is higher on screen, so eye_y - brow_y is positive lift)
    in_l = float(ry[_EYE_INNER_L] - ry[_BROW_INNER_L])
    in_r = float(ry[_EYE_INNER_R] - ry[_BROW_INNER_R])
    mid_l = float(ry[_EYE_TOP_L] - ry[_BROW_MID_L])
    mid_r = float(ry[_EYE_TOP_R] - ry[_BROW_MID_R])
    out_l = float(ry[_EYE_OUTER_L] - ry[_BROW_OUTER_L])
    out_r = float(ry[_EYE_OUTER_R] - ry[_BROW_OUTER_R])

    eye_ap_l = float(ry[_EYE_BOT_L] - ry[_EYE_TOP_L])
    eye_ap_r = float(ry[_EYE_BOT_R] - ry[_EYE_TOP_R])

    in_mean, in_diff = _sym(in_l, in_r)
    mid_mean, mid_diff = _sym(mid_l, mid_r)
    out_mean, out_diff = _sym(out_l, out_r)
    ap_mean, ap_diff = _sym(eye_ap_l, eye_ap_r)

    brow_slope_l = float(ry[_BROW_INNER_L] - ry[_BROW_OUTER_L])
    brow_slope_r = float(ry[_BROW_INNER_R] - ry[_BROW_OUTER_R])
    brow_slope_mean = 0.5 * (brow_slope_l + brow_slope_r)
    brow_mid_to_nose = float(ry[_NOSE_MID] - 0.5 * (ry[_BROW_MID_L] + ry[_BROW_MID_R]))

    lip_mid_y = 0.5 * float(ry[_LIP_INNER_TOP] + ry[_LIP_INNER_BOT])
    corner_elev_l = float(lip_mid_y - ry[_MOUTH_CORNER_L])
    corner_elev_r = float(lip_mid_y - ry[_MOUTH_CORNER_R])
    ce_mean, ce_diff = _sym(corner_elev_l, corner_elev_r)

    stretch_l = _dist(_MOUTH_CORNER_L, _CHEEK_L)
    stretch_r = _dist(_MOUTH_CORNER_R, _CHEEK_R)
    st_mean, st_diff = _sym(stretch_l, stretch_r)

    mouth_w = _dist(_MOUTH_CORNER_L, _MOUTH_CORNER_R)
    mouth_open = _dist(_LIP_INNER_TOP, _LIP_INNER_BOT)
    face_h = max(abs(float(ry[_CHIN] - ry[_FOREHEAD])), 0.25)
    eye_mid_x = 0.5 * float(rx[_EYE_OUTER_L] + rx[_EYE_OUTER_R])
    eye_mid_y = 0.5 * float(ry[_EYE_OUTER_L] + ry[_EYE_OUTER_R])

    cheek_raise_l = float(ry[_EYE_BOT_L] - ry[_CHEEK_L])
    cheek_raise_r = float(ry[_EYE_BOT_R] - ry[_CHEEK_R])

    out[0] = in_mean
    out[1] = in_diff
    out[2] = mid_mean
    out[3] = mid_diff
    out[4] = out_mean
    out[5] = out_diff
    out[6] = _dist(_BROW_INNER_L, _BROW_INNER_R)  # furrow squeeze distance
    out[7] = _dist(_BROW_OUTER_L, _BROW_OUTER_R)  # outer brow span
    out[8] = ap_mean
    out[9] = ap_diff
    out[10] = brow_slope_mean
    out[11] = brow_mid_to_nose
    out[12] = _dist(_NOSE_BRIDGE, _NOSE_TIP)      # nose scrunch shortening
    out[13] = _dist(_NOSTRIL_L, _NOSTRIL_R)       # alar flare width
    out[14] = float(ry[_LIP_OUTER_TOP] - ry[_NOSE_TIP])
    out[15] = 0.5 * (cheek_raise_l + cheek_raise_r)
    out[16] = mouth_w
    out[17] = _dist(_LIP_OUTER_TOP, _LIP_OUTER_BOT)
    out[18] = mouth_open
    out[19] = mouth_open / max(mouth_w, 0.05)
    out[20] = ce_mean
    out[21] = ce_diff
    out[22] = st_mean
    out[23] = st_diff
    out[24] = _dist(_LIP_OUTER_TOP, _LIP_INNER_TOP)
    out[25] = _dist(_LIP_INNER_BOT, _LIP_OUTER_BOT)
    out[26] = float(ry[_CHIN] - ry[_LIP_OUTER_TOP])
    out[27] = float(rz[_CHIN] - rz[_NOSE_BRIDGE])
    out[28] = abs(float(rx[_NOSE_TIP] - eye_mid_x))
    out[29] = float(ry[_NOSE_TIP] - eye_mid_y) / face_h
    out[30] = abs(float(rz[_EYE_OUTER_L] - rz[_EYE_OUTER_R]))
    out[31] = 1.0  # valid landmark presence flag
    return out


def extract_facial_84d(
    face_landmarks: Optional[Any],
    face_blendshapes: Optional[Any] = None,
) -> np.ndarray:
    """Combines 52 symmetrized blendshapes + 32 FACS ratios into canonical 84-D vector."""
    bs = _parse_blendshape_scores(face_blendshapes)
    geom = extract_facial_geometry_32d(face_landmarks)
    return np.concatenate([bs, geom], axis=0).astype(np.float32)


def extract_facial_sequence(
    frame_features: Sequence[np.ndarray],
    seq_len: int = 10,
) -> np.ndarray:
    """Right-aligns/pads facial frames into fixed (seq_len, 84) tensor for temporal classifier."""
    mat = np.zeros((seq_len, FACIAL_FEATURE_DIM), dtype=np.float32)
    if not frame_features:
        return mat
    recent = frame_features[-seq_len:]
    start = seq_len - len(recent)
    for i, feat in enumerate(recent):
        arr = np.asarray(feat, dtype=np.float32).reshape(-1)
        if len(arr) >= FACIAL_FEATURE_DIM:
            mat[start + i] = arr[:FACIAL_FEATURE_DIM]
        else:
            mat[start + i, : len(arr)] = arr
    if start > 0 and len(recent) > 0:
        mat[:start] = mat[start]
    return mat
