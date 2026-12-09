"""SETU — Unified Continuous Static-vs-Dynamic Routing & Context Arbitration.

Coordinates entry-lift buffer isolation, parallel MoE + ConvBiLSTM arbitration
on motion settle, early cooldown breakout when holding steady static signs, and
linguistic context inference for physical homographs (V/2, O/0, S/0, W/5).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.app.services.vision.kinetic_segmenter import GestureState
from backend.app.websocket.ws_common import RecognitionSessionState
from models.adapters.realsign import load_calibration_bounds

_CAL_BOUNDS = load_calibration_bounds()

KINETIC_ENERGY_THRESHOLD = 0.025
UNIFIED_DYNAMIC_START_KINETIC = 0.105
UNIFIED_STATIC_HOLD_KINETIC = 0.095
UNIFIED_DYNAMIC_PEAK_MIN = 0.14
UNIFIED_DYNAMIC_MIN_TRAVEL = 0.055
UNIFIED_DYNAMIC_MIN_FINGER_ARTIC = 0.42
UNIFIED_STATIC_STEADY_KINETIC = 0.035
UNIFIED_STATIC_COOLDOWN_BREAK_FRAMES = 4
UNIFIED_DYNAMIC_MIN_CONF = float(_CAL_BOUNDS.get("dynamic_min_confidence", 0.50))
UNIFIED_DYNAMIC_SETTLED_MIN_CONF = min(UNIFIED_DYNAMIC_MIN_CONF, 0.42)
UNIFIED_DYNAMIC_MAX_NOSIGN_PROB = float(_CAL_BOUNDS.get("dynamic_max_nosign_prob", 0.25))
UNIFIED_DYNAMIC_SETTLED_MAX_NOSIGN_PROB = max(UNIFIED_DYNAMIC_MAX_NOSIGN_PROB, 0.35)
UNIFIED_DYNAMIC_MIN_MARGIN = float(_CAL_BOUNDS.get("dynamic_min_margin", 0.14))
UNIFIED_DYNAMIC_SETTLED_MIN_MARGIN = min(UNIFIED_DYNAMIC_MIN_MARGIN, 0.10)


def append_gesture_frame(
    state: RecognitionSessionState,
    feat_176: np.ndarray,
    right_hand: List[Dict[str, float]],
    left_hand: List[Dict[str, float]],
    feat_graph_648: Optional[np.ndarray] = None,
    dt_frame: float = 1.0 / 30.0,
) -> None:
    """Append active frame features and raw wrist centroids for both hands' spatial travel gating."""
    state.gesture_sequence_buffer.append(feat_176)
    if len(state.gesture_sequence_buffer) > 60:
        state.gesture_sequence_buffer.pop(0)
    if feat_graph_648 is not None:
        state.gesture_graph_v3_buffer.append(feat_graph_648)
        state.gesture_dt_buffer.append(float(dt_frame))
        if len(state.gesture_graph_v3_buffer) > 60:
            state.gesture_graph_v3_buffer.pop(0)
        if len(state.gesture_dt_buffer) > 60:
            state.gesture_dt_buffer.pop(0)
    wrist_src = right_hand[0] if right_hand else (left_hand[0] if left_hand else None)
    if wrist_src is not None:
        state.gesture_hand_centers.append((float(wrist_src["x"]), float(wrist_src["y"])))
        if len(state.gesture_hand_centers) > 60:
            state.gesture_hand_centers.pop(0)
    if left_hand:
        state.gesture_left_centers.append((float(left_hand[0]["x"]), float(left_hand[0]["y"])))
        if len(state.gesture_left_centers) > 60:
            state.gesture_left_centers.pop(0)


def _clear_dynamic_stroke(state: RecognitionSessionState) -> None:
    """Reset active dynamic stroke buffers cleanly without touching static hold state."""
    state.is_actively_signing = False
    state.settled_frames_count = 0
    state.gesture_sequence_buffer.clear()
    state.gesture_graph_v3_buffer.clear()
    state.gesture_dt_buffer.clear()
    state.gesture_hand_centers.clear()
    state.gesture_left_centers.clear()
    state.peak_kinetic_energy = 0.0
    state.last_dynamic_eval_len = 0


def _span_1d(centers: List[Tuple[float, float]]) -> float:
    if len(centers) < 2:
        return 0.0
    xs = [c[0] for c in centers]
    ys = [c[1] for c in centers]
    return float(np.hypot(max(xs) - min(xs), max(ys) - min(ys)))


def _path_1d(centers: List[Tuple[float, float]]) -> float:
    if len(centers) < 2:
        return 0.0
    return float(
        sum(
            np.hypot(centers[idx][0] - centers[idx - 1][0], centers[idx][1] - centers[idx - 1][1])
            for idx in range(1, len(centers))
        )
    )


def sequence_spatial_travel(
    centers: List[Tuple[float, float]],
    left_centers: Optional[List[Tuple[float, float]]] = None,
) -> float:
    """Return normalized screen diagonal span of wrist movement across dominant/both hands."""
    base = _span_1d(centers)
    return max(base, _span_1d(left_centers)) if left_centers else base


def sequence_path_length(
    centers: List[Tuple[float, float]],
    left_centers: Optional[List[Tuple[float, float]]] = None,
) -> float:
    """Return cumulative Euclidean wrist path length across buffered frames."""
    base = _path_1d(centers)
    return max(base, _path_1d(left_centers)) if left_centers else base


def sequence_effective_travel(
    centers: List[Tuple[float, float]],
    left_centers: Optional[List[Tuple[float, float]]] = None,
) -> float:
    """Combine endpoint span and articulatory arc path length so cyclical waves trigger cleanly."""
    return max(
        sequence_spatial_travel(centers, left_centers=left_centers),
        sequence_path_length(centers, left_centers=left_centers) * 0.55,
    )


def sequence_finger_articulation(seq_frames: Any) -> float:
    """Measure cumulative 2D wrist-centered finger articulation independent of arm translation."""
    if seq_frames is None or len(seq_frames) < 2:
        return 0.0
    arr = np.asarray(seq_frames, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 148:
        return 0.0
    rh = arr[:, :63].reshape(len(arr), 21, 3)[:, :, :2]
    lh = arr[:, 73:136].reshape(len(arr), 21, 3)[:, :, :2]
    rf = arr[:, 146] > 0.5
    lf = arr[:, 147] > 0.5
    r_disp = np.linalg.norm(rh[1:] - rh[:-1], axis=-1).mean(axis=-1) * (rf[1:] & rf[:-1])
    l_disp = np.linalg.norm(lh[1:] - lh[:-1], axis=-1).mean(axis=-1) * (lf[1:] & lf[:-1])
    return float(np.sum(np.maximum(r_disp, l_disp)))


def _has_dynamic_motion_evidence(state: RecognitionSessionState) -> bool:
    """True when either wrist arc travel or intrinsic finger articulation crosses dynamic thresholds."""
    return bool(
        sequence_effective_travel(state.gesture_hand_centers, state.gesture_left_centers) >= UNIFIED_DYNAMIC_MIN_TRAVEL
        or sequence_finger_articulation(list(state.gesture_sequence_buffer)) >= UNIFIED_DYNAMIC_MIN_FINGER_ARTIC
    )


def is_entry_lift_apron(
    right_hand: List[Dict[str, float]],
    left_hand: List[Dict[str, float]],
    rest_y: float,
) -> bool:
    """True while every detected wrist still sits in the lower entry-lift apron."""
    active_wrists = [
        float(h[0]["y"]) for h in (right_hand, left_hand) if len(h) > 0 and "y" in h[0]
    ]
    if not active_wrists:
        return False
    apron_y = max(0.45, float(rest_y) - 0.07)
    return all(wy >= apron_y for wy in active_wrists)


def is_monotonic_entry_lift(centers: List[Tuple[float, float]]) -> bool:
    """True when trajectory is predominantly an upward lift without lateral dynamic signing."""
    if len(centers) < 4:
        return False
    xs = [c[0] for c in centers]
    x_span = max(xs) - min(xs)
    dy_upward = centers[0][1] - centers[-1][1]
    return bool(dy_upward >= 0.14 and x_span < 0.08)


def derive_static_domain_context(state: RecognitionSessionState, now: float) -> Optional[str]:
    """Infer whether active unified static signs belong to spelling ('alpha') or numerals ('num')."""
    cw = (state.accumulator.current_word or "").strip()
    if cw:
        if cw.isdigit():
            return "num"
        if cw.isalpha():
            return "alpha"
    last_static = (state.alphabet_last_committed or "").strip()
    if (
        last_static
        and (now - state.alphabet_last_committed_time) <= 3.5
        and state.alphabet_last_committed_time >= state.last_settled_phrase_time
    ):
        if last_static.isdigit():
            return "num"
        if last_static.isalpha():
            return "alpha"
    return None


def _can_break_dynamic_cooldown(state: RecognitionSessionState, low_ke: bool, now: float) -> bool:
    """Break dynamic cooldown into static hold only when not awaiting nod confirm on a fresh phrase."""
    if not low_ke or state.static_hold_frames < UNIFIED_STATIC_COOLDOWN_BREAK_FRAMES:
        return False
    awaiting_phrase_nod = bool(
        state.require_head_nod_confirm
        and state.last_settled_phrase
        and not state.phrase_nod_committed
        and (now - state.last_word_pred_time) < 2.0
    )
    return not awaiting_phrase_nod


def step_unified_routing(
    state: RecognitionSessionState,
    hand_detected: bool,
    is_resting_hand: bool,
    kinetic_energy: float,
    feat_176: np.ndarray,
    right_hand: List[Dict[str, float]],
    left_hand: List[Dict[str, float]],
    has_static_feat: bool,
    now: float,
    hand_pts_21x3: Optional[np.ndarray] = None,
    dt_frame: float = 1.0 / 30.0,
    aux_left_pts_21x3: Optional[np.ndarray] = None,
    feat_graph_648: Optional[np.ndarray] = None,
) -> Tuple[str, bool, bool]:
    """Advance unified static/dynamic state machine and return (eval_mode, should_infer, settled_now)."""
    has_recent_phrase = bool(state.last_settled_phrase and (now - state.last_settled_phrase_time < 3.5))
    unified_eval_mode = ""
    should_run_inference = False
    motion_settled_now = False

    if not hand_detected or is_resting_hand:
        finished_dyn_sweep = bool(
            state.is_actively_signing
            and len(state.gesture_sequence_buffer) >= 5
            and not is_monotonic_entry_lift(state.gesture_hand_centers)
            and _has_dynamic_motion_evidence(state)
        )
        state.kinetic_segmenter.reset()
        state.kinetic_segmenter_left.reset()
        if finished_dyn_sweep:
            # Hand exited/lowered at end of a genuine dynamic sweep (e.g. THANK YOU / HELLO):
            # evaluate the buffered stroke before ws_frame clears state.
            return "dynamic", True, True

        _clear_dynamic_stroke(state)
        state.static_hold_frames = 0
        if not has_recent_phrase or state.phrase_nod_committed:
            state.unified_branch = "idle"
            state.dynamic_cooldown_until = 0.0
        if is_resting_hand and not (has_recent_phrase and not state.phrase_nod_committed):
            unified_eval_mode = "static"
            should_run_inference = True
        return unified_eval_mode, should_run_inference, motion_settled_now

    # KineticEnergySegmenter mode (strict temporal boundary isolation when landmarks are supplied)
    if hand_pts_21x3 is not None and len(hand_pts_21x3) == 21:
        # Project to 2D screen plane (x, y) for motion/hold segmentation so monocular webcam Z-noise
        # does not keep KineticEnergySegmenter locked in GESTURE_ACTIVE on stationary signs.
        pts_2d = np.asarray(hand_pts_21x3, dtype=np.float32).copy()
        pts_2d[:, 2] = 0.0

        # Evaluate segmenter on fixed 1/30s nominal frames so 15-24 FPS streams or GC pauses
        # do not shrink per-frame displacement below the kinetic onset threshold.
        dt_seg = 1.0 / 30.0
        prev_seg_state = state.kinetic_segmenter.state
        r_state, r_ke, r_trig = state.kinetic_segmenter.process_frame(
            pts_2d, dt=dt_seg
        )
        if aux_left_pts_21x3 is not None and len(aux_left_pts_21x3) == 21:
            l_2d = np.asarray(aux_left_pts_21x3, dtype=np.float32).copy()
            l_2d[:, 2] = 0.0
            l_prev_state = state.kinetic_segmenter_left.state
            l_state, l_ke, l_trig = state.kinetic_segmenter_left.process_frame(l_2d, dt=dt_seg)
            if l_prev_state in (GestureState.GESTURE_START, GestureState.GESTURE_ACTIVE, GestureState.GESTURE_SETTLED):
                prev_seg_state = l_prev_state
        else:
            state.kinetic_segmenter_left.reset()
            l_state, l_ke, l_trig = GestureState.IDLE, 0.0, False

        active_states = (GestureState.GESTURE_START, GestureState.GESTURE_ACTIVE)
        should_trigger = bool(
            (r_trig and l_state not in active_states)
            or (l_trig and r_state not in active_states)
        )
        if should_trigger:
            seg_state = GestureState.GESTURE_SETTLED
        elif r_state in active_states or l_state in active_states:
            seg_state = GestureState.GESTURE_ACTIVE if (r_state == GestureState.GESTURE_ACTIVE or l_state == GestureState.GESTURE_ACTIVE) else GestureState.GESTURE_START
        elif r_state == GestureState.GESTURE_SETTLED or l_state == GestureState.GESTURE_SETTLED:
            seg_state = GestureState.GESTURE_SETTLED
        else:
            seg_state = GestureState.IDLE
        smoothed_ke = max(float(r_ke), float(l_ke))

        if should_trigger or seg_state == GestureState.GESTURE_SETTLED:
            append_gesture_frame(state, feat_176, right_hand, left_hand, feat_graph_648=feat_graph_648, dt_frame=dt_frame)
            if len(state.gesture_sequence_buffer) >= 5 and _has_dynamic_motion_evidence(state):
                state.is_actively_signing = True
                unified_eval_mode = "dynamic"
                should_run_inference = True
                motion_settled_now = True
            else:
                _clear_dynamic_stroke(state)
                state.static_hold_frames = max(
                    state.static_hold_frames, state.kinetic_segmenter.settle_window_frames
                )
                if not (now < state.dynamic_cooldown_until and state.last_word_is_known):
                    unified_eval_mode = "static"
                    should_run_inference = has_static_feat
            return unified_eval_mode, should_run_inference, motion_settled_now

        if seg_state in (GestureState.GESTURE_START, GestureState.GESTURE_ACTIVE):
            if prev_seg_state == GestureState.GESTURE_SETTLED:
                _clear_dynamic_stroke(state)
            # Entry-lift isolation: moving single hands rising gently from the lower apron must not open
            # a dynamic buffer, whereas bimanual or sustained active strokes in lower torso zone proceed.
            if (
                len(state.gesture_sequence_buffer) == 0
                and len(left_hand) == 0
                and state.kinetic_segmenter.active_frame_count <= 3
                and smoothed_ke < 0.30
                and is_entry_lift_apron(right_hand, left_hand, state.client_rest_y)
            ):
                state.is_actively_signing = False
                state.settled_frames_count = 0
                state.static_hold_frames = 0
                return unified_eval_mode, should_run_inference, motion_settled_now

            state.is_actively_signing = True
            state.settled_frames_count = state.kinetic_segmenter.settled_frame_count
            state.static_hold_frames = 0
            state.peak_kinetic_energy = max(
                state.peak_kinetic_energy, float(smoothed_ke), float(kinetic_energy)
            )
            append_gesture_frame(state, feat_176, right_hand, left_hand, feat_graph_648=feat_graph_648, dt_frame=dt_frame)
            state.alphabet_streak_count = 0
            state.alphabet_streak_candidate = "Awaiting Sign Input"
            nod_window = 2.0 if (state.require_head_nod_confirm and state.last_settled_phrase and not state.phrase_nod_committed) else 1.2
            has_live_dynamic = bool(
                state.unified_branch == "dynamic"
                and state.last_word_is_known
                and (now - state.last_word_pred_time) < nod_window
            )
            if state.kinetic_segmenter.active_frame_count >= 2 and not has_live_dynamic:
                state.unified_branch = "idle"
            # Run periodic in-flight dynamic evaluation for longer/cyclical dynamic gestures (e.g. HELLO/WAVE)
            buf_len = len(state.gesture_sequence_buffer)
            if (
                buf_len >= 10
                and (buf_len - state.last_dynamic_eval_len >= 4)
                and _has_dynamic_motion_evidence(state)
            ):
                state.last_dynamic_eval_len = buf_len
                unified_eval_mode = "dynamic"
                should_run_inference = True
            return unified_eval_mode, should_run_inference, motion_settled_now

        # GestureState.IDLE: either steady hold, completed dynamic stroke, or transient <5-frame twitch
        if prev_seg_state in (GestureState.GESTURE_START, GestureState.GESTURE_ACTIVE, GestureState.GESTURE_SETTLED):
            _clear_dynamic_stroke(state)
            if prev_seg_state == GestureState.GESTURE_SETTLED and now < state.dynamic_cooldown_until:
                state.static_hold_frames = 0
            else:
                state.static_hold_frames = max(
                    state.static_hold_frames, state.kinetic_segmenter.settled_frame_count
                )
        else:
            state.static_hold_frames += 1
            state.peak_kinetic_energy = 0.0

        if now < state.dynamic_cooldown_until and state.last_word_is_known:
            if _can_break_dynamic_cooldown(state, smoothed_ke < 0.008, now):
                state.dynamic_cooldown_until = 0.0
                state.unified_branch = "static"
                unified_eval_mode = "static"
                should_run_inference = has_static_feat
            else:
                state.unified_branch = "dynamic"
                should_run_inference = False
        elif state.static_hold_frames >= 2:
            unified_eval_mode = "static"
            should_run_inference = has_static_feat
        return unified_eval_mode, should_run_inference, motion_settled_now

    # Scalar kinetic_energy fallback when landmarks array is omitted (direct unit tests)
    if kinetic_energy >= UNIFIED_DYNAMIC_START_KINETIC:
        # Entry-lift isolation: do not open a dynamic segment while hands are still rising from rest
        if len(state.gesture_sequence_buffer) == 0 and is_entry_lift_apron(
            right_hand, left_hand, state.client_rest_y
        ):
            state.static_hold_frames = 0
            return unified_eval_mode, should_run_inference, motion_settled_now

        state.is_actively_signing = True
        state.settled_frames_count = 0
        state.static_hold_frames = 0
        state.peak_kinetic_energy = max(state.peak_kinetic_energy, float(kinetic_energy))
        append_gesture_frame(state, feat_176, right_hand, left_hand, feat_graph_648=feat_graph_648, dt_frame=dt_frame)
        state.alphabet_streak_count = 0
        state.alphabet_streak_candidate = "Awaiting Sign Input"
        buf_len = len(state.gesture_sequence_buffer)
        if (
            buf_len >= 18
            and (buf_len - state.last_dynamic_eval_len >= 6)
            and _has_dynamic_motion_evidence(state)
        ):
            state.last_dynamic_eval_len = buf_len
            unified_eval_mode = "dynamic"
            should_run_inference = True
        return unified_eval_mode, should_run_inference, motion_settled_now

    if state.is_actively_signing:
        if kinetic_energy >= UNIFIED_STATIC_HOLD_KINETIC:
            state.settled_frames_count = 0
            state.peak_kinetic_energy = max(state.peak_kinetic_energy, float(kinetic_energy))
            append_gesture_frame(state, feat_176, right_hand, left_hand, feat_graph_648=feat_graph_648, dt_frame=dt_frame)
            return unified_eval_mode, should_run_inference, motion_settled_now

        state.settled_frames_count += 1
        append_gesture_frame(state, feat_176, right_hand, left_hand, feat_graph_648=feat_graph_648, dt_frame=dt_frame)
        has_spatial_motion = _has_dynamic_motion_evidence(state)
        if (
            len(state.gesture_sequence_buffer) >= 7
            and state.peak_kinetic_energy >= UNIFIED_DYNAMIC_PEAK_MIN
            and has_spatial_motion
        ):
            unified_eval_mode = "dynamic"
            should_run_inference = True
            motion_settled_now = True
        else:
            _clear_dynamic_stroke(state)
            state.static_hold_frames += 1
            if not (now < state.dynamic_cooldown_until and state.last_word_is_known):
                unified_eval_mode = "static"
                should_run_inference = has_static_feat
        return unified_eval_mode, should_run_inference, motion_settled_now

    # Steady static holding state (+ early cooldown breakout when holding completely still)
    state.static_hold_frames += 1
    state.peak_kinetic_energy = 0.0
    if now < state.dynamic_cooldown_until and state.last_word_is_known:
        if _can_break_dynamic_cooldown(state, kinetic_energy < UNIFIED_STATIC_STEADY_KINETIC, now):
            state.dynamic_cooldown_until = 0.0
            state.unified_branch = "static"
            unified_eval_mode = "static"
            should_run_inference = has_static_feat
        else:
            state.unified_branch = "dynamic"
            should_run_inference = False
    elif state.static_hold_frames >= 2 or state.unified_branch == "static":
        unified_eval_mode = "static"
        should_run_inference = has_static_feat
    return unified_eval_mode, should_run_inference, motion_settled_now


def resolve_unified_dynamic_decision(
    seq_pred: Any,
    static_candidate: Any,
    seq_travel: float,
    is_entry_lift: bool,
    seq_thresh: float,
    motion_settled_now: bool = False,
    finger_artic: float = -1.0,
) -> bool:
    """Decide whether a dynamic prediction beats static hold + no_sign + margin gates."""
    if not (
        seq_pred
        and getattr(seq_pred, "is_known_sign", False)
        and getattr(seq_pred, "label", "") not in ("", "no_sign", "unknown", "Awaiting Sign Input")
    ):
        return False

    min_conf_gate = UNIFIED_DYNAMIC_SETTLED_MIN_CONF if motion_settled_now else UNIFIED_DYNAMIC_MIN_CONF
    max_nosign_gate = UNIFIED_DYNAMIC_SETTLED_MAX_NOSIGN_PROB if motion_settled_now else UNIFIED_DYNAMIC_MAX_NOSIGN_PROB
    min_margin_gate = UNIFIED_DYNAMIC_SETTLED_MIN_MARGIN if motion_settled_now else UNIFIED_DYNAMIC_MIN_MARGIN

    dyn_conf = float(getattr(seq_pred, "confidence", 0.0))
    if dyn_conf < max(float(seq_thresh), min_conf_gate):
        return False

    probs = getattr(seq_pred, "probabilities", None) or {}
    p_no_sign = float(probs.get("no_sign", 0.0))
    if p_no_sign >= max_nosign_gate:
        return False

    active_probs = sorted((float(v) for k, v in probs.items() if k != "no_sign"), reverse=True)
    top1_prob = max(dyn_conf, active_probs[0]) if active_probs else dyn_conf
    top2_prob = active_probs[1] if len(active_probs) >= 2 else 0.0
    if (top1_prob - top2_prob) < min_margin_gate:
        return False

    if seq_travel < UNIFIED_DYNAMIC_MIN_TRAVEL and finger_artic < UNIFIED_DYNAMIC_MIN_FINGER_ARTIC:
        return False

    if (
        static_candidate is not None
        and getattr(static_candidate, "is_known_sign", False)
        and float(getattr(static_candidate, "confidence", 0.0)) >= 0.72
    ):
        if is_entry_lift and dyn_conf < 0.85:
            return False
        if not motion_settled_now and dyn_conf < 0.55 and p_no_sign >= 0.10:
            return False

    return True
