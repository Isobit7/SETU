"""Tests for SETU-Graph v3 spatial-temporal extractor and continuous stream composer."""

import numpy as np
import pytest

from training.features.graph_v3 import (
    GRAPH_V3_FLAT_DIM,
    GRAPH_V3_GLOBAL_DIM,
    GRAPH_V3_NODE_DIM,
    GRAPH_V3_NUM_NODES,
    build_graph_v3_adjacency,
    extract_graph_v3_frame,
    extract_graph_v3_sequence,
    legacy_126d_to_graph_v3,
    legacy_seq_to_graph_v3,
    pack_graph_v3_flat,
    unpack_graph_v3_flat,
)
from training.features.extractor import FeatureExtractor158
from training.features.geometry import extract_dual_hand_126d


def _make_upright_l_hand() -> np.ndarray:
    """Synthetic 21x3 right hand forming an upright L (index up -Y, thumb right +X, palm facing camera -Z)."""
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[0] = [0.50, 0.70, 0.00]
    # Thumb toward +X
    pts[1], pts[2], pts[3], pts[4] = [0.54, 0.68, 0.0], [0.58, 0.68, 0.0], [0.62, 0.68, 0.0], [0.66, 0.68, 0.0]
    # Index straight up (-Y)
    pts[5], pts[6], pts[7], pts[8] = [0.52, 0.58, 0.0], [0.52, 0.50, 0.0], [0.52, 0.43, 0.0], [0.52, 0.36, 0.0]
    # Middle, ring, pinky curled toward palm
    for base, x in ((9, 0.50), (13, 0.48), (17, 0.46)):
        pts[base] = [x, 0.58, 0.0]
        pts[base + 1] = [x, 0.61, -0.02]
        pts[base + 2] = [x, 0.64, -0.01]
        pts[base + 3] = [x, 0.66, 0.0]
    return pts


def _rotate_z(pts: np.ndarray, degrees: float) -> np.ndarray:
    rad = np.deg2rad(degrees)
    c, s = np.cos(rad), np.sin(rad)
    center = pts[0].copy()
    rel = pts - center
    rx = rel[:, 0] * c - rel[:, 1] * s
    ry = rel[:, 0] * s + rel[:, 1] * c
    out = np.stack([rx, ry, rel[:, 2]], axis=1) + center
    return out.astype(np.float32)


def test_graph_v3_preserves_camera_orientation_between_rotated_twins():
    """
    Reproduces the L vs rotated-L ('7'-like) orientation collapse:
    legacy 126-D rotates both into identical wrist-aligned coordinates,
    whereas SETU-Graph v3 distinguishes palm heading and camera-space bones.
    """
    hand_upright = _make_upright_l_hand()
    hand_rotated_90 = _rotate_z(hand_upright, 90.0)

    old_u = extract_dual_hand_126d(right_hand=hand_upright)
    old_r = extract_dual_hand_126d(right_hand=hand_rotated_90)
    assert np.allclose(old_u, old_r, atol=1e-4)

    n_u, g_u = extract_graph_v3_frame(right_hand=hand_upright)
    n_r, g_r = extract_graph_v3_frame(right_hand=hand_rotated_90)
    assert n_u.shape == (GRAPH_V3_NUM_NODES, GRAPH_V3_NODE_DIM)
    assert g_u.shape == (GRAPH_V3_GLOBAL_DIM,)
    # Canonical local coordinates still align, proving shape invariance
    assert np.allclose(n_u[:21, 3:6], n_r[:21, 3:6], atol=1e-4)
    # Camera-space palm heading (g[0:3]) & bones clearly diverge (~90 deg orthogonal!)
    heading_dot = float(np.dot(g_u[0:3], g_r[0:3]))
    assert abs(heading_dot) < 1e-3
    assert np.linalg.norm(n_u[:21, 6:9] - n_r[:21, 6:9]) > 1.0
    assert g_u[71] == 1.0 and g_r[71] == 1.0


def test_graph_v3_palm_normal_distinguishes_front_vs_side_facing():
    hand_front = _make_upright_l_hand()
    # Yaw hand 90 deg around Y axis so palm turns edge-on (+X/-X normal vs Z normal)
    center = hand_front[0].copy()
    rel = hand_front - center
    hand_side = np.stack([-rel[:, 2], rel[:, 1], rel[:, 0]], axis=1) + center
    _, g_front = extract_graph_v3_frame(right_hand=hand_front)
    _, g_side = extract_graph_v3_frame(right_hand=hand_side)
    # Cross dot product of palm normals ~ 0 (orthogonal normals)
    assert abs(float(np.dot(g_front[6:9], g_side[6:9]))) < 1e-3


def test_graph_v3_single_left_canonicalization_and_sequence_velocity():
    rh = _make_upright_l_hand()
    # Sagittal mirror to create left-hand twin
    lh = rh.copy()
    lh[:, 0] = 2.0 * rh[0, 0] - lh[:, 0]

    n_rh, g_rh = extract_graph_v3_frame(right_hand=rh, canonicalize_single_left=True)
    n_lh, g_lh = extract_graph_v3_frame(left_hand=lh, canonicalize_single_left=True)
    assert np.allclose(n_rh, n_lh, atol=1e-4)
    assert np.allclose(g_rh, g_lh, atol=1e-4)

    # Sequence velocity over real dt + pack/unpack roundtrip
    rh_t1 = rh.copy()
    rh_t1[:, 0] += 0.06  # Move right by 0.06 over dt=0.05 -> positive X velocity
    nodes_seq, g_seq = extract_graph_v3_sequence([rh, rh_t1, None], dt_array=[0.05, 0.05])
    assert nodes_seq.shape == (3, GRAPH_V3_NUM_NODES, GRAPH_V3_NODE_DIM)
    assert nodes_seq[1, 0, 9] > 1.0  # Real velocity along X
    # Frame 2 hand missing -> velocity masked to zero (no artificial snap-back spike)
    assert np.allclose(nodes_seq[2], 0.0)

    flat = pack_graph_v3_flat(nodes_seq, g_seq)
    assert flat.shape == (3, GRAPH_V3_FLAT_DIM)
    u_n, u_g = unpack_graph_v3_flat(flat)
    assert np.allclose(u_n, nodes_seq)
    assert np.allclose(u_g, g_seq)


def test_graph_v3_adjacency_and_legacy_converters():
    adj = build_graph_v3_adjacency()
    assert adj.shape == (3, GRAPH_V3_NUM_NODES, GRAPH_V3_NUM_NODES)
    assert np.all(np.isfinite(adj))
    assert np.allclose(adj, np.transpose(adj, (0, 2, 1)), atol=1e-6)

    # Verify list-of-[x,y,z] 33-joint poselandmarks parses properly (regression test)
    rh = _make_upright_l_hand()
    pose_33 = [[0.5, 0.25, 0.0] for _ in range(33)]
    pose_33[0] = [0.50, 0.25, 0.0]   # Nose
    pose_33[11] = [0.65, 0.45, 0.0]  # LS
    pose_33[12] = [0.35, 0.45, 0.0]  # RS
    pose_33[13] = [0.70, 0.65, 0.0]  # LE
    pose_33[14] = [0.35, 0.65, 0.0]  # RE
    n_pose, g_pose = extract_graph_v3_frame(right_hand=rh, pose_landmarks=pose_33)
    assert g_pose[70] == 1.0
    assert np.linalg.norm(n_pose[42:48, 0:3]) > 0.5
    lh = rh.copy()
    lh[:, 0] -= 0.25
    x126 = np.stack([extract_dual_hand_126d(lh, rh), np.zeros(126, dtype=np.float32)], axis=0)
    n126, g126 = legacy_126d_to_graph_v3(x126)
    assert n126.shape == (2, GRAPH_V3_NUM_NODES, GRAPH_V3_NODE_DIM)
    assert g126.shape == (2, GRAPH_V3_GLOBAL_DIM)
    assert g126[0, 68] == 1.0 and g126[0, 69] == 1.0
    assert g126[0, 71] == 0.0  # Orientation explicitly flagged unavailable
    assert np.allclose(n126[1], 0.0) and g126[1, 68] == 0.0

    seq158 = np.stack([FeatureExtractor158.extract_from_hands(rh, lh) for _ in range(5)], axis=0)
    ns, gs = legacy_seq_to_graph_v3(seq158, dt=1.0 / 30.0)
    assert ns.shape == (5, GRAPH_V3_NUM_NODES, GRAPH_V3_NODE_DIM)
    assert np.all(gs[:, 71] == 0.0)
    assert np.all(np.isfinite(ns)) and np.all(np.isfinite(gs))


def test_continuous_stream_composer_restores_all_words_and_min_jerk():
    from training.compose_continuous_streams import (
        SignClipPool,
        build_unified_vocab,
        compose_mixed_stream,
        min_jerk_transition,
        STATE_REST_TRANSITION,
    )
    from models.adapters.dynamic_unified import STATIC_COLLIDING_DYNAMIC_EXCLUSIONS

    vocab, tok_id = build_unified_vocab(["i", "you"])
    assert vocab[0] == "<blank>"
    assert "no_sign" not in tok_id
    # Restores Amrita colliding classes without exclusions (and excludes Hindi vowels)
    for w in ("bird", "you_are_perfect", "umbrella", "hand", "evening", "afternoon", "cow", "fish", "monsoon", "ring", "i"):
        assert w in tok_id
    for vowel in ("अ", "आ", "इ", "ई", "उ", "ऊ", "ए", "ऐ"):
        assert vowel not in tok_id

    rh_l = _make_upright_l_hand()
    rh_r = _rotate_z(rh_l, 90.0)
    f_l = pack_graph_v3_flat(*extract_graph_v3_frame(right_hand=rh_l))
    f_r = pack_graph_v3_flat(*extract_graph_v3_frame(right_hand=rh_r))
    trans = min_jerk_transition(f_l, f_r, n_steps=6)
    assert trans.shape == (6, GRAPH_V3_FLAT_DIM)
    assert np.all(np.isfinite(trans))
    # Transition SO(3) palm heading norm preserved (~1.0)
    _, g_tr = unpack_graph_v3_flat(trans)
    assert np.allclose(np.linalg.norm(g_tr[:, 0:3], axis=-1), 1.0, atol=1e-4)

    pool = SignClipPool(
        static_by_split_tok={"train": {"L": np.repeat(f_l[None, :], 4, axis=0), "7": np.repeat(f_r[None, :], 4, axis=0)}},
        dynamic_by_split_tok={"train": {"bird": [(np.repeat(f_l[None, :], 18, axis=0), 1.0 / 30.0)]}},
        no_sign_by_split={"train": [(np.zeros((10, GRAPH_V3_FLAT_DIM), dtype=np.float32), 1.0 / 30.0)]},
        fs_by_split={"train": []},
        vocab=vocab,
        token_to_id=tok_id,
    )
    rng = np.random.default_rng(123)
    seq, states, targets, dt = compose_mixed_stream(pool, "train", rng, min_signs=3, max_signs=3)
    assert len(seq) == len(states) > 35
    assert len(targets) == 3
    assert all(t != 0 for t in targets)
    assert states[0] == STATE_REST_TRANSITION and states[-1] == STATE_REST_TRANSITION
    assert np.all(np.isfinite(seq))
    # Verify overlapping exclusion set from old unified_dynamic is now representable in unified CTC vocab
    assert len(STATIC_COLLIDING_DYNAMIC_EXCLUSIONS & set(tok_id.keys())) >= 11


def test_ctc_alias_folding_and_letter_continuity_prior():
    import math
    from models.ctc_beam_decoder import DEFAULT_CTC_TOKEN_ALIASES, ctc_prefix_beam_search

    vocab = ["<blank>", "A", "B", "0", "O", "tomorrow", "tommorow", "umbrella", "umberlla"]
    lp = np.full((3, len(vocab)), -8.0, dtype=np.float64)
    # Typo token has higher single logit than canonical, combined mass -> canonical "tomorrow"
    lp[0, 6] = math.log(0.45)  # tommorow
    lp[1, 5] = math.log(0.40)  # tomorrow
    lp[2, 0] = math.log(0.90)  # blank
    toks, _ = ctc_prefix_beam_search(lp, vocab, beam_width=4, aliases=DEFAULT_CTC_TOKEN_ALIASES)
    assert toks == ["tomorrow"]

    # After letter "A", marginal tie between "O" (letter) and "0" (digit) resolves to "O" with lm_weight > 0
    lp_tie = np.full((3, len(vocab)), -8.0, dtype=np.float64)
    lp_tie[0, 1] = math.log(0.90)  # "A"
    lp_tie[1, 0] = math.log(0.90)  # blank
    lp_tie[2, 3] = math.log(0.40)  # "0"
    lp_tie[2, 4] = math.log(0.40)  # "O"
    toks_tie, _ = ctc_prefix_beam_search(lp_tie, vocab, beam_width=4, lm_weight=0.12)
    assert toks_tie == ["A", "O"]
