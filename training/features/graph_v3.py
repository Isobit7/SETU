"""
SETU-Graph v3 Spatial-Temporal Feature Extractor.

Preserves camera-space hand orientation (palm normal, heading, knuckle axis),
torso-relative coordinates, anatomical directed bone vectors, thumb-loop edges,
and real-dt velocities while remaining backward-compatible with legacy 126-D
and 158/316-D datasets via an explicit `has_camera_orientation` validity flag.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple, Union
import numpy as np

from training.features.geometry import (
    FINGER_JOINT_TRIPLETS_15,
    compute_adjacent_fingertip_distances,
    compute_fingertip_to_thumb_distances,
    compute_joint_angles_15,
    normalize_wrist_coordinates,
)
from training.features.extractor import _to_numpy_21x3

GRAPH_V3_NUM_HAND_NODES: int = 21
GRAPH_V3_NUM_TORSO_NODES: int = 6  # Nose, LShoulder, RShoulder, LElbow, RElbow, Chest
GRAPH_V3_NUM_NODES: int = 48       # 0..20 RH, 21..41 LH, 42..47 Torso
GRAPH_V3_NODE_DIM: int = 12        # pos_torso(3), pos_local(3), bone_dir(3), vel_torso(3)
GRAPH_V3_GLOBAL_DIM: int = 72      # palm SO(3)(18) + angles(30) + dists(16) + inter(4) + flags(4)
GRAPH_V3_FLAT_DIM: int = GRAPH_V3_NUM_NODES * GRAPH_V3_NODE_DIM + GRAPH_V3_GLOBAL_DIM  # 648

# Parent index per joint inside a 21-joint MediaPipe hand (Wrist 0 is root -> self)
HAND_PARENTS_21: Tuple[int, ...] = (
    0,
    0, 1, 2, 3,
    0, 5, 6, 7,
    0, 9, 10, 11,
    0, 13, 14, 15,
    0, 17, 18, 19,
)

# Relative indices inside torso slice 42..47:
# 0=Nose(42), 1=LS(43), 2=RS(44), 3=LE(45), 4=RE(46), 5=Chest(47)
TORSO_PARENTS_LOCAL: Tuple[int, ...] = (5, 5, 5, 1, 2, 5)

# Finger tip indices in a 21-joint hand
_TIP_INDICES = (4, 8, 12, 16, 20)


def _normalize_vec(v: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm < eps or not np.isfinite(norm):
        return np.zeros(3, dtype=np.float32)
    return (v / norm).astype(np.float32)


def _parse_pose_anchors_6(pose_landmarks: Any) -> Tuple[Optional[np.ndarray], bool]:
    """
    Extracts 6 torso landmarks [Nose(0), LS(11), RS(12), LE(13), RE(14), Chest(mid)] -> (6, 3).
    Returns (None, False) when valid shoulders/nose are absent.
    """
    if pose_landmarks is None:
        return None, False
    if hasattr(pose_landmarks, "landmark"):
        pose_landmarks = pose_landmarks.landmark
    elif (
        isinstance(pose_landmarks, (list, tuple))
        and len(pose_landmarks) > 0
        and len(pose_landmarks) < 15
        and isinstance(pose_landmarks[0], (list, tuple))
        and len(pose_landmarks[0]) >= 15
    ):
        pose_landmarks = pose_landmarks[0]

    if pose_landmarks is None or len(pose_landmarks) < 15:
        return None, False

    def _pt(idx: int) -> Optional[np.ndarray]:
        lm = pose_landmarks[idx]
        if hasattr(lm, "x") and hasattr(lm, "y"):
            return np.array([float(lm.x), float(lm.y), float(getattr(lm, "z", 0.0))], dtype=np.float32)
        if isinstance(lm, dict):
            return np.array([float(lm.get("x", 0.0)), float(lm.get("y", 0.0)), float(lm.get("z", 0.0))], dtype=np.float32)
        if isinstance(lm, (list, tuple, np.ndarray)) and len(lm) >= 2:
            return np.array([float(lm[0]), float(lm[1]), float(lm[2]) if len(lm) >= 3 else 0.0], dtype=np.float32)
        return None

    pts = [_pt(0), _pt(11), _pt(12), _pt(13), _pt(14)]
    if pts[1] is None or pts[2] is None:
        return None, False
    nose = pts[0] if pts[0] is not None else (pts[1] + pts[2]) * 0.5
    ls, rs = pts[1], pts[2]
    le = pts[3] if pts[3] is not None else ls
    re = pts[4] if pts[4] is not None else rs
    chest = 0.5 * (ls + rs)
    out = np.stack([nose, ls, rs, le, re, chest], axis=0).astype(np.float32)
    if float(np.linalg.norm(ls - rs)) < 1e-4:
        return None, False
    return out, True


def compute_camera_palm_frame(
    landmarks_21x3: Optional[np.ndarray],
    is_left_hand: bool = False,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Computes camera-space SO(3) palm basis without erasing orientation:
    - u_palm: wrist(0) -> middle_mcp(9) unit vector
    - s_knuckle: pinky_mcp(17) -> index_mcp(5) unit vector
    - n_palm: palm normal unit vector pointing anatomically outward from palm
    - palm_scale: ||middle_mcp(9) - wrist(0)||
    """
    zero = np.zeros(3, dtype=np.float32)
    if landmarks_21x3 is None or landmarks_21x3.shape != (21, 3):
        return zero, zero, zero.copy(), 0.0

    wrist = landmarks_21x3[0]
    idx_mcp = landmarks_21x3[5]
    mid_mcp = landmarks_21x3[9]
    pnk_mcp = landmarks_21x3[17]

    v_u = mid_mcp - wrist
    palm_scale = float(np.linalg.norm(v_u))
    if palm_scale < eps:
        return zero, zero, zero.copy(), 0.0

    u_palm = _normalize_vec(v_u, eps=eps)
    s_knuckle = _normalize_vec(idx_mcp - pnk_mcp, eps=eps)
    v_idx = idx_mcp - wrist
    v_pnk = pnk_mcp - wrist
    raw_cross = np.cross(v_pnk, v_idx) if is_left_hand else np.cross(v_idx, v_pnk)
    n_palm = _normalize_vec(raw_cross, eps=eps)
    return u_palm, s_knuckle, n_palm, palm_scale


def build_graph_v3_adjacency() -> np.ndarray:
    """
    Returns (3, 48, 48) float32 symmetric normalized adjacency tensor:
    - Partition 0: Self connections
    - Partition 1: Anatomical kinematic bones (hand fingers + torso/arms)
    - Partition 2: Cross-knuckle edges, thumb-to-fingertip loop edges, & bilateral wrist bridge
    """
    def _norm_adj(mat: np.ndarray) -> np.ndarray:
        deg = mat.sum(axis=1)
        inv_sqrt = np.where(deg > 0, np.power(np.maximum(deg, 1e-6), -0.5), 0.0)
        d = np.diag(inv_sqrt)
        return (d @ mat @ d).astype(np.float32)

    a_self = np.eye(GRAPH_V3_NUM_NODES, dtype=np.float32)
    a_bone = np.zeros((GRAPH_V3_NUM_NODES, GRAPH_V3_NUM_NODES), dtype=np.float32)
    a_loop = np.zeros((GRAPH_V3_NUM_NODES, GRAPH_V3_NUM_NODES), dtype=np.float32)

    # Hand kinematic bones (RH: 0..20, LH: 21..41)
    for offset in (0, 21):
        for child, parent in enumerate(HAND_PARENTS_21):
            if child != parent:
                c, p = offset + child, offset + parent
                a_bone[c, p] = a_bone[p, c] = 1.0
        # Knuckle bridge (5-9-13-17) + Thumb-to-fingertip pinch loops (4 -> 8,12,16,20)
        for u, v in ((5, 9), (9, 13), (13, 17), (1, 5), (4, 8), (4, 12), (4, 16), (4, 20)):
            a_loop[offset + u, offset + v] = a_loop[offset + v, offset + u] = 1.0

    # Torso & arm kinematic tree (42=Nose, 43=LS, 44=RS, 45=LE, 46=RE, 47=Chest)
    for child_rel, parent_rel in enumerate(TORSO_PARENTS_LOCAL):
        if child_rel != parent_rel:
            c, p = 42 + child_rel, 42 + parent_rel
            a_bone[c, p] = a_bone[p, c] = 1.0
    # Attach elbows -> wrists & inter-wrist bilateral link
    for u, v in ((45, 21), (46, 0)):
        a_bone[u, v] = a_bone[v, u] = 1.0
    for u, v in ((0, 21), (43, 44), (42, 0), (42, 21)):
        a_loop[u, v] = a_loop[v, u] = 1.0

    return np.stack([a_self, _norm_adj(a_bone + a_self), _norm_adj(a_loop + a_self)], axis=0)


def _hand_bones_camera(raw_hand: np.ndarray, palm_scale: float) -> np.ndarray:
    """Computes directed bone vectors (child - parent) / palm_scale in current coordinate frame."""
    bones = np.zeros((21, 3), dtype=np.float32)
    if palm_scale < 1e-6:
        return bones
    parents = np.asarray(HAND_PARENTS_21, dtype=np.int64)
    bones = (raw_hand - raw_hand[parents]) / palm_scale
    # Root wrist directional anchor points toward middle MCP in current frame
    bones[0] = (raw_hand[9] - raw_hand[0]) / palm_scale
    return bones.astype(np.float32)


def _mirror_single_left_scene(
    lh: np.ndarray,
    pose: Optional[np.ndarray],
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Mirrors single-hand left scene sagitally across wrist X to match canonical right hand."""
    pivot_x = float(lh[0, 0])
    rh_eq = lh.copy()
    rh_eq[:, 0] = 2.0 * pivot_x - rh_eq[:, 0]
    if pose is None:
        return rh_eq, None
    p = pose.copy()
    p[:, 0] = 2.0 * pivot_x - p[:, 0]
    # Swap LS<->RS (1<->2) and LE<->RE (3<->4) after sagittal mirror
    p[[1, 2]] = p[[2, 1]]
    p[[3, 4]] = p[[4, 3]]
    return rh_eq, p


def extract_graph_v3_frame(
    right_hand: Optional[Union[np.ndarray, List[Any]]] = None,
    left_hand: Optional[Union[np.ndarray, List[Any]]] = None,
    pose_landmarks: Optional[Any] = None,
    canonicalize_single_left: bool = False,
    has_camera_orientation: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extracts single-frame SETU-Graph v3 tensors `(nodes (48, 12), global_vec (72,))`.
    Channels 9..11 (`vel_torso`) remain zeros until `extract_graph_v3_sequence` fills them.
    """
    nodes = np.zeros((GRAPH_V3_NUM_NODES, GRAPH_V3_NODE_DIM), dtype=np.float32)
    gvec = np.zeros(GRAPH_V3_GLOBAL_DIM, dtype=np.float32)

    raw_rh = _to_numpy_21x3(right_hand) if right_hand is not None else None
    raw_lh = _to_numpy_21x3(left_hand) if left_hand is not None else None
    if raw_rh is not None and float(np.linalg.norm(raw_rh[9] - raw_rh[0])) < 1e-6:
        raw_rh = None
    if raw_lh is not None and float(np.linalg.norm(raw_lh[9] - raw_lh[0])) < 1e-6:
        raw_lh = None

    pose_6, has_pose = _parse_pose_anchors_6(pose_landmarks)

    if canonicalize_single_left and raw_lh is not None and raw_rh is None:
        raw_rh, pose_6 = _mirror_single_left_scene(raw_lh, pose_6)
        raw_lh = None

    has_rh = raw_rh is not None
    has_lh = raw_lh is not None

    # Torso normalization frame
    if has_pose and pose_6 is not None:
        torso_origin = pose_6[5]
        torso_scale = max(float(np.linalg.norm(pose_6[1] - pose_6[2])), 1e-4)
        pose_norm = (pose_6 - torso_origin) / torso_scale
        nodes[42:48, 0:3] = pose_norm
        nodes[42:48, 3:6] = pose_norm
        p_parents = np.asarray(TORSO_PARENTS_LOCAL, dtype=np.int64)
        nodes[42:48, 6:9] = pose_norm - pose_norm[p_parents]
    else:
        # Fallback camera/wrist centroid frame when upper-body pose is unavailable
        if has_rh and has_lh:
            torso_origin = 0.5 * (raw_rh[0] + raw_lh[0])
        elif has_rh:
            torso_origin = raw_rh[0]
        elif has_lh:
            torso_origin = raw_lh[0]
        else:
            torso_origin = np.zeros(3, dtype=np.float32)
        scale_r = float(np.linalg.norm(raw_rh[9] - raw_rh[0])) if has_rh else 0.0
        scale_l = float(np.linalg.norm(raw_lh[9] - raw_lh[0])) if has_lh else 0.0
        torso_scale = max(2.4 * max(scale_r, scale_l), 1e-4)

    # Right Hand (nodes 0..20)
    if has_rh and raw_rh is not None:
        u_r, s_r, n_r, scale_r = compute_camera_palm_frame(raw_rh, is_left_hand=False)
        norm_rh, _ = normalize_wrist_coordinates(raw_rh)
        nodes[0:21, 0:3] = (raw_rh - torso_origin) / torso_scale
        nodes[0:21, 3:6] = norm_rh
        nodes[0:21, 6:9] = _hand_bones_camera(raw_rh, scale_r)
        if has_camera_orientation:
            gvec[0:3], gvec[3:6], gvec[6:9] = u_r, s_r, n_r
        gvec[18:33] = compute_joint_angles_15(raw_rh)
        gvec[48:52] = compute_fingertip_to_thumb_distances(raw_rh, include_self=False) / max(scale_r, 1e-6)
        gvec[52:56] = compute_adjacent_fingertip_distances(raw_rh) / max(scale_r, 1e-6)

    # Left Hand (nodes 21..41)
    if has_lh and raw_lh is not None:
        u_l, s_l, n_l, scale_l = compute_camera_palm_frame(raw_lh, is_left_hand=True)
        norm_lh, _ = normalize_wrist_coordinates(raw_lh)
        nodes[21:42, 0:3] = (raw_lh - torso_origin) / torso_scale
        nodes[21:42, 3:6] = norm_lh
        nodes[21:42, 6:9] = _hand_bones_camera(raw_lh, scale_l)
        if has_camera_orientation:
            gvec[9:12], gvec[12:15], gvec[15:18] = u_l, s_l, n_l
        gvec[33:48] = compute_joint_angles_15(raw_lh)
        gvec[56:60] = compute_fingertip_to_thumb_distances(raw_lh, include_self=False) / max(scale_l, 1e-6)
        gvec[60:64] = compute_adjacent_fingertip_distances(raw_lh) / max(scale_l, 1e-6)

    # Inter-hand relational camera geometry
    if has_rh and has_lh and raw_rh is not None and raw_lh is not None:
        s_ref = max(
            float(np.linalg.norm(raw_rh[9] - raw_rh[0])),
            float(np.linalg.norm(raw_lh[9] - raw_lh[0])),
            1e-6,
        )
        gvec[64:67] = (raw_rh[0] - raw_lh[0]) / s_ref
        rh_tips = raw_rh[list(_TIP_INDICES)]
        pw = np.linalg.norm(rh_tips[:, None, :] - raw_lh[None, :, :], axis=-1) / s_ref
        gvec[67] = float(np.min(pw))

    gvec[68] = 1.0 if has_rh else 0.0
    gvec[69] = 1.0 if has_lh else 0.0
    gvec[70] = 1.0 if has_pose else 0.0
    gvec[71] = 1.0 if (has_camera_orientation and (has_rh or has_lh)) else 0.0
    return np.nan_to_num(nodes, 0.0).astype(np.float32), np.nan_to_num(gvec, 0.0).astype(np.float32)


def fill_sequence_velocities(
    nodes_seq: np.ndarray,
    global_seq: np.ndarray,
    dt_array: Optional[Union[float, Sequence[float], np.ndarray]] = None,
) -> np.ndarray:
    """Populates real-dt velocity channels `[..., 9:12]` masking frame pairs where hand presence toggles."""
    T = nodes_seq.shape[0]
    out = nodes_seq.copy()
    out[:, :, 9:12] = 0.0
    if T <= 1:
        return out

    if dt_array is None:
        dt = np.full(T - 1, 1.0 / 30.0, dtype=np.float32)
    elif np.ndim(dt_array) == 0:
        dt = np.full(T - 1, max(float(dt_array), 1e-4), dtype=np.float32)
    else:
        arr = np.asarray(dt_array, dtype=np.float32).reshape(-1)
        dt = np.clip(arr[: T - 1] if len(arr) >= T - 1 else np.pad(arr, (0, T - 1 - len(arr)), mode="edge"), 1e-4, 1.0)

    diff = (out[1:, :, 0:3] - out[:-1, :, 0:3]) / dt[:, None, None]
    # Zero out step velocities when a hand/pose appears or drops out to avoid artificial boundary spikes
    rh_pair = (global_seq[1:, 68] > 0.5) & (global_seq[:-1, 68] > 0.5)
    lh_pair = (global_seq[1:, 69] > 0.5) & (global_seq[:-1, 69] > 0.5)
    po_pair = (global_seq[1:, 70] > 0.5) & (global_seq[:-1, 70] > 0.5)
    diff[~rh_pair, 0:21, :] = 0.0
    diff[~lh_pair, 21:42, :] = 0.0
    diff[~po_pair, 42:48, :] = 0.0
    out[1:, :, 9:12] = np.clip(diff, -25.0, 25.0)
    return out


def extract_graph_v3_sequence(
    frames_rh: Sequence[Optional[Union[np.ndarray, List[Any]]]],
    frames_lh: Optional[Sequence[Optional[Union[np.ndarray, List[Any]]]]] = None,
    frames_pose: Optional[Sequence[Optional[Any]]] = None,
    dt_array: Optional[Union[float, Sequence[float], np.ndarray]] = None,
    canonicalize_single_left: bool = False,
    has_camera_orientation: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extracts `(T, 48, 12)` and `(T, 72)` tensors across a temporal sequence."""
    T = len(frames_rh)
    if T == 0:
        return np.zeros((0, GRAPH_V3_NUM_NODES, GRAPH_V3_NODE_DIM), dtype=np.float32), np.zeros((0, GRAPH_V3_GLOBAL_DIM), dtype=np.float32)
    nodes_seq = np.zeros((T, GRAPH_V3_NUM_NODES, GRAPH_V3_NODE_DIM), dtype=np.float32)
    global_seq = np.zeros((T, GRAPH_V3_GLOBAL_DIM), dtype=np.float32)
    raw_rh_cache: List[Optional[np.ndarray]] = []
    raw_lh_cache: List[Optional[np.ndarray]] = []

    for t in range(T):
        lh_t = frames_lh[t] if frames_lh is not None and t < len(frames_lh) else None
        pose_t = frames_pose[t] if frames_pose is not None and t < len(frames_pose) else None
        rh_arr = _to_numpy_21x3(frames_rh[t]) if frames_rh[t] is not None else None
        lh_arr = _to_numpy_21x3(lh_t) if lh_t is not None else None
        if canonicalize_single_left and lh_arr is not None and rh_arr is None:
            rh_arr, _ = _mirror_single_left_scene(lh_arr, None)
            lh_arr = None
        raw_rh_cache.append(rh_arr)
        raw_lh_cache.append(lh_arr)
        nodes_seq[t], global_seq[t] = extract_graph_v3_frame(
            right_hand=frames_rh[t],
            left_hand=lh_t,
            pose_landmarks=pose_t,
            canonicalize_single_left=canonicalize_single_left,
            has_camera_orientation=has_camera_orientation,
        )

    nodes_seq = fill_sequence_velocities(nodes_seq, global_seq, dt_array=dt_array)
    # When upper-body pose is absent, preserve camera-space hand translation velocity instead of subtracting moving wrist
    if T > 1:
        dt_vec = (
            np.full(T - 1, 1.0 / 30.0, dtype=np.float32)
            if dt_array is None
            else (
                np.full(T - 1, max(float(dt_array), 1e-4), dtype=np.float32)
                if np.ndim(dt_array) == 0
                else np.clip(np.asarray(dt_array, dtype=np.float32).reshape(-1)[: T - 1], 1e-4, 1.0)
            )
        )
        for t in range(1, T):
            has_pose_pair = (global_seq[t, 70] > 0.5) and (global_seq[t - 1, 70] > 0.5)
            if has_pose_pair:
                continue
            dt_t = float(dt_vec[t - 1]) if (t - 1) < len(dt_vec) else float(dt_vec[-1])
            rh_t, rh_prev = raw_rh_cache[t], raw_rh_cache[t - 1]
            if rh_t is not None and rh_prev is not None and global_seq[t, 68] > 0.5 and global_seq[t - 1, 68] > 0.5:
                scale = max(2.4 * float(np.linalg.norm(rh_t[9] - rh_t[0])), 1e-4)
                nodes_seq[t, 0:21, 9:12] = np.clip((rh_t - rh_prev) / (scale * dt_t), -25.0, 25.0)
            lh_t_arr, lh_prev = raw_lh_cache[t], raw_lh_cache[t - 1]
            if lh_t_arr is not None and lh_prev is not None and global_seq[t, 69] > 0.5 and global_seq[t - 1, 69] > 0.5:
                scale = max(2.4 * float(np.linalg.norm(lh_t_arr[9] - lh_t_arr[0])), 1e-4)
                nodes_seq[t, 21:42, 9:12] = np.clip((lh_t_arr - lh_prev) / (scale * dt_t), -25.0, 25.0)
    return nodes_seq, global_seq


def graph_v3_from_mediapipe_result(mp_result: Any, canonicalize_single_left: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Direct adapter for MediaPipe HolisticLandmarkerResult or HandLandmarkerResult."""
    rh = getattr(mp_result, "right_hand_landmarks", None)
    lh = getattr(mp_result, "left_hand_landmarks", None)
    pose = getattr(mp_result, "pose_landmarks", None)
    if rh is None and lh is None and hasattr(mp_result, "hand_landmarks") and getattr(mp_result, "hand_landmarks"):
        hands = mp_result.hand_landmarks
        handedness = getattr(mp_result, "handedness", [])
        for idx, h in enumerate(hands):
            label = "Right"
            if idx < len(handedness) and handedness[idx]:
                cat = handedness[idx][0]
                label = getattr(cat, "category_name", getattr(cat, "display_name", "Right"))
            if "left" in str(label).lower():
                lh = h
            else:
                rh = h
    return extract_graph_v3_frame(
        right_hand=rh,
        left_hand=lh,
        pose_landmarks=pose,
        canonicalize_single_left=canonicalize_single_left,
        has_camera_orientation=True,
    )


def _hand_batch_angles_dists(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 15 angles + 4 thumb dists + 4 adj dists for `(N, 21, 3)` wrist-normalized batch."""
    triplets = np.asarray(FINGER_JOINT_TRIPLETS_15, dtype=np.int64)
    p_a = pts[:, triplets[:, 0], :]
    p_b = pts[:, triplets[:, 1], :]
    p_c = pts[:, triplets[:, 2], :]
    va, vc = p_a - p_b, p_c - p_b
    na = np.linalg.norm(va, axis=-1)
    nc = np.linalg.norm(vc, axis=-1)
    denom = np.maximum(na * nc, 1e-7)
    cos_v = np.clip(np.sum(va * vc, axis=-1) / denom, -1.0, 1.0)
    ang_15 = np.where((na >= 1e-7) & (nc >= 1e-7), np.arccos(cos_v) / np.pi, 0.0).astype(np.float32)

    palm_len = np.maximum(np.linalg.norm(pts[:, 9, :] - pts[:, 0, :], axis=-1, keepdims=True), 1e-6)
    d_thumb = (np.linalg.norm(pts[:, [8, 12, 16, 20], :] - pts[:, 4:5, :], axis=-1) / palm_len).astype(np.float32)
    d_adj = (np.linalg.norm(pts[:, [8, 12, 16, 20], :] - pts[:, [4, 8, 12, 16], :], axis=-1) / palm_len).astype(np.float32)
    return ang_15, d_thumb, d_adj


def legacy_126d_to_graph_v3(X_126d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vectorized adapter converting legacy canonical `(N, 126)` (LH[0:63], RH[63:126])
    into SETU-Graph v3 `(N, 48, 12)` and `(N, 72)` with `has_camera_orientation = 0.0`.
    """
    arr = np.asarray(X_126d, dtype=np.float32)
    single = arr.ndim == 1
    if single:
        arr = arr.reshape(1, 126)
    N = arr.shape[0]
    nodes = np.zeros((N, GRAPH_V3_NUM_NODES, GRAPH_V3_NODE_DIM), dtype=np.float32)
    gvec = np.zeros((N, GRAPH_V3_GLOBAL_DIM), dtype=np.float32)

    lh_raw = arr[:, :63].reshape(N, 21, 3)
    rh_raw = arr[:, 63:126].reshape(N, 21, 3)
    has_lh = np.linalg.norm(arr[:, :63], axis=1) > 1e-4
    has_rh = np.linalg.norm(arr[:, 63:126], axis=1) > 1e-4
    parents = np.asarray(HAND_PARENTS_21, dtype=np.int64)

    if np.any(has_rh):
        m = has_rh
        pts = rh_raw[m]
        nodes[m, 0:21, 0:3] = pts / 2.4
        nodes[m, 0:21, 3:6] = pts
        bones = pts - pts[:, parents, :]
        bones[:, 0, :] = pts[:, 9, :] - pts[:, 0, :]
        nodes[m, 0:21, 6:9] = bones
        a15, dt4, da4 = _hand_batch_angles_dists(pts)
        gvec[m, 18:33] = a15
        gvec[m, 48:52] = dt4
        gvec[m, 52:56] = da4
        gvec[m, 68] = 1.0

    if np.any(has_lh):
        m = has_lh
        pts = lh_raw[m]
        nodes[m, 21:42, 0:3] = pts / 2.4
        nodes[m, 21:42, 3:6] = pts
        bones = pts - pts[:, parents, :]
        bones[:, 0, :] = pts[:, 9, :] - pts[:, 0, :]
        nodes[m, 21:42, 6:9] = bones
        a15, dt4, da4 = _hand_batch_angles_dists(pts)
        gvec[m, 33:48] = a15
        gvec[m, 56:60] = dt4
        gvec[m, 60:64] = da4
        gvec[m, 69] = 1.0

    # has_pose = 0, has_camera_orientation = 0 explicitly!
    gvec[:, 70] = 0.0
    gvec[:, 71] = 0.0
    nodes = np.nan_to_num(nodes, 0.0).astype(np.float32)
    gvec = np.nan_to_num(gvec, 0.0).astype(np.float32)
    return (nodes[0], gvec[0]) if single else (nodes, gvec)


def legacy_seq_to_graph_v3(X_seq: np.ndarray, dt: float = 1.0 / 30.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Converts legacy `(T, 158/164/176/316)` dynamic feature sequence into `(T, 48, 12)` and `(T, 72)`.
    Uses the stored 158-D slots (`RH[0:63]`, `LH[73:136]`, `inter_wrist[148:151]`, flags `[146:148]`).
    """
    seq = np.asarray(X_seq, dtype=np.float32)
    T, D = seq.shape
    if D < 158:
        raise ValueError(f"Expected >=158 dims, got {D}")

    x126 = np.concatenate([seq[:, 73:136], seq[:, 0:63]], axis=1)
    nodes, gvec = legacy_126d_to_graph_v3(x126)
    gvec[:, 68] = (seq[:, 146] > 0.5).astype(np.float32)
    gvec[:, 69] = (seq[:, 147] > 0.5).astype(np.float32)
    both = (gvec[:, 68] > 0.5) & (gvec[:, 69] > 0.5)
    gvec[both, 64:67] = seq[both, 148:151]
    # Populate approximate torso-level relative offset for dual hands when available
    nodes[both, 0:21, 0:3] += seq[both, 148:151][:, None, :] * 0.5
    nodes[both, 21:42, 0:3] -= seq[both, 148:151][:, None, :] * 0.5
    nodes = fill_sequence_velocities(nodes, gvec, dt_array=dt)
    return nodes, gvec


def pack_graph_v3_flat(nodes: np.ndarray, gvec: np.ndarray) -> np.ndarray:
    """Packs `([..., 48, 12], [..., 72])` into flat `[..., 648]` float32 tensor."""
    lead = nodes.shape[:-2]
    return np.concatenate([nodes.reshape(*lead, -1), gvec.reshape(*lead, GRAPH_V3_GLOBAL_DIM)], axis=-1).astype(np.float32)


def unpack_graph_v3_flat(flat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Inverse of `pack_graph_v3_flat` for flat `[..., 648]` float32 tensor."""
    lead = flat.shape[:-1]
    split = GRAPH_V3_NUM_NODES * GRAPH_V3_NODE_DIM
    nodes = flat[..., :split].reshape(*lead, GRAPH_V3_NUM_NODES, GRAPH_V3_NODE_DIM)
    gvec = flat[..., split : split + GRAPH_V3_GLOBAL_DIM]
    return nodes, gvec
