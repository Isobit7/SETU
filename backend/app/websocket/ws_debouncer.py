"""
SETU — WebSocket Debouncing, Head-Gesture Confirmation & Disambiguation Resolution.
Extracted from ws_frame.py to isolate stateful temporal streak/latching logic cleanly.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

from backend.app.websocket.ws_common import DISPLAY_NAMES, RecognitionSessionState
from backend.app.websocket.ws_unified_router import _clear_dynamic_stroke
from models.adapters.include import INCLUDEResult
from models.adapters.sequence_lstm import SequencePrediction as ISLSequencePrediction

logger = logging.getLogger("setu.backend.ws")

_SEQ_LSTM_MODELS = ("isl_sequence_lstm", "amrita_isl_phrase_bilstm", "dynamic_unified")


def _format_static_display(label: str, upper: bool = False) -> str:
    """Format single-character static letters, digits, or multi-char vowels cleanly."""
    if len(label) == 1:
        if label.isdigit():
            return f"NUMBER {label}" if upper else f"Number {label}"
        return f"LETTER {label}" if upper else f"Letter {label}"
    return label.upper() if upper else label


def _to_visual_x(cam_x: float, mirrored: bool) -> float:
    return (1.0 - float(cam_x)) if mirrored else float(cam_x)


def _hand_point_vx_vy(hand: List[Dict[str, float]], idx: int, mirrored: bool) -> Tuple[float, float]:
    pt = hand[idx]
    px = float(pt.get("x", 0.5)) if isinstance(pt, dict) else float(getattr(pt, "x", 0.5))
    py = float(pt.get("y", 0.5)) if isinstance(pt, dict) else float(getattr(pt, "y", 0.5))
    return _to_visual_x(px, mirrored), py


def _is_index_pointing(hand: Optional[List[Dict[str, float]]]) -> bool:
    """True when index finger (MCP 5 -> PIP 6 -> TIP 8) is clearly extended away from palm."""
    if not hand or len(hand) < 21:
        return False
    pts = [
        (
            float(p.get("x", 0.0)) if isinstance(p, dict) else float(getattr(p, "x", 0.0)),
            float(p.get("y", 0.0)) if isinstance(p, dict) else float(getattr(p, "y", 0.0)),
        )
        for p in hand
    ]
    wx, wy = pts[0]
    mx, my = pts[5]
    px, py = pts[6]
    tx, ty = pts[8]
    d_mcp = math.hypot(mx - wx, my - wy)
    d_pip = math.hypot(px - wx, py - wy)
    d_tip = math.hypot(tx - wx, ty - wy)
    return bool(d_tip > 0.06 and d_tip > d_pip * 1.07 and d_tip > d_mcp * 1.25)


def _pointer_screen_zone(
    hand: Optional[List[Dict[str, float]]],
    mirrored: bool,
    mid_vx: float,
    strict_box_only: bool = False,
) -> Tuple[str, str]:
    """Map index fingertip (and MCP->TIP ray, with wrist fallback) onto Left/Right screen boxes."""
    if not hand or len(hand) < 21:
        return "", ""
    tip_vx, tip_vy = _hand_point_vx_vy(hand, 8, mirrored)
    mcp_vx, _ = _hand_point_vx_vy(hand, 5, mirrored)
    wrist_vx, _ = _hand_point_vx_vy(hand, 0, mirrored)

    ray_vx = min(1.0, max(0.0, tip_vx + 0.65 * (tip_vx - mcp_vx)))
    pointing = _is_index_pointing(hand)

    if strict_box_only:
        if not pointing:
            return "", ""
        in_box_y = 0.10 <= tip_vy <= 0.72
        if in_box_y and (tip_vx <= 0.28 or (tip_vx <= 0.36 and ray_vx <= 0.22)):
            return "left", "left"
        if in_box_y and (tip_vx >= 0.72 or (tip_vx >= 0.64 and ray_vx >= 0.78)):
            return "right", "right"
        return "", ""

    left_thresh = max(0.36, min(0.45, mid_vx - 0.06))
    right_thresh = min(0.64, max(0.55, mid_vx + 0.06))
    if tip_vx <= 0.38 or (pointing and ray_vx <= 0.30) or tip_vx <= left_thresh or wrist_vx <= left_thresh:
        return "left", "left"
    if tip_vx >= 0.62 or (pointing and ray_vx >= 0.70) or tip_vx >= right_thresh or wrist_vx >= right_thresh:
        return "right", "right"
    return "", ""


def _handle_alphabet_debouncing(
    state: RecognitionSessionState,
    hand_detected: bool,
    has_realsign_feat: bool,
    is_pred_valid: bool,
    pred_label: str,
    raw_conf: float,
    required_streak: int,
    is_wild_transit: bool,
    nmm_marker: Any,
    now: float,
    realsign_pred: Optional[Any] = None,
    left_active: bool = False,
    right_active: bool = False,
    left_hand: Optional[List[Dict[str, float]]] = None,
    right_hand: Optional[List[Dict[str, float]]] = None,
) -> Tuple[str, float, bool, bool]:
    """Update alphabet/digit/vowel streak debouncer & head-nod gating; return display/conf/stable/awaiting_nod."""
    awaiting_nod = False
    two_hands_signing = bool(left_active and right_active)

    # Trigger Left/Right disambiguation when 1-hand unified static MoE sees static vs numeral doubt
    from models.adapters.unified_static_moe import HOMOGRAPH_DIGIT_TO_LETTERS, HOMOGRAPH_LETTER_TO_DIGITS

    amb_pair = getattr(realsign_pred, "ambiguity_candidates", None) if realsign_pred is not None else None
    raw_is_amb = bool(
        realsign_pred is not None
        and getattr(realsign_pred, "is_ambiguous", False)
        and isinstance(amb_pair, tuple)
        and len(amb_pair) == 2
    )
    cross_frame_homo_flip = False
    if (
        not raw_is_amb
        and state.active_model == "unified"
        and not two_hands_signing
        and not state.disambiguation_active
        and not is_wild_transit
        and is_pred_valid
        and pred_label not in ("", "no_sign", "unknown", "Awaiting Sign Input")
    ):
        prev_cand = (
            state.res_label
            if state.res_label not in ("", "no_sign", "unknown", "Awaiting Sign Input")
            else state.alphabet_streak_candidate
        )
        if prev_cand and prev_cand != pred_label:
            p_u, c_u = str(prev_cand).upper(), str(pred_label).upper()
            if c_u in HOMOGRAPH_LETTER_TO_DIGITS.get(p_u, ()):
                amb_pair = (p_u, c_u)
                cross_frame_homo_flip = True
            elif c_u in HOMOGRAPH_DIGIT_TO_LETTERS.get(p_u, ()):
                amb_pair = (c_u, p_u)
                cross_frame_homo_flip = True

    is_amb = bool(
        state.active_model == "unified"
        and realsign_pred is not None
        and (raw_is_amb or cross_frame_homo_flip)
        and isinstance(amb_pair, tuple)
        and len(amb_pair) == 2
        and not two_hands_signing
        and not state.disambiguation_active
        and not is_wild_transit
        and hand_detected
        and has_realsign_feat
        and now >= state.disambiguation_cooldown_until
        and not (state.disambiguation_override_label and now < state.disambiguation_override_until)
    )
    if is_amb:
        if cross_frame_homo_flip:
            # Already saw frame 1 as prev_cand and frame 2 as its physical twin
            state.disambiguation_pending_pair = amb_pair
            state.disambiguation_pending_count = max(state.disambiguation_pending_count + 1, 2)
        elif state.disambiguation_pending_pair == amb_pair:
            state.disambiguation_pending_count += 1
        else:
            state.disambiguation_pending_pair = amb_pair
            state.disambiguation_pending_count = 1

        if state.disambiguation_pending_count >= 2:
            alpha_cand, num_cand = str(amb_pair[0]).upper(), str(amb_pair[1])
            state.disambiguation_active = True
            state.disambiguation_top1 = alpha_cand
            state.disambiguation_top2 = num_cand
            state.disambiguation_options = [
                {"label": alpha_cand, "display": f"Letter {alpha_cand}", "hand": "left"},
                {"label": num_cand, "display": f"Number {num_cand}", "hand": "right"},
            ]
            if right_active and not left_active:
                state.disambiguation_signing_hand = "right"
                state.disambiguation_ref_wrist_y = float(right_hand[0]["y"]) if (right_hand and len(right_hand) > 0) else 0.5
            elif left_active and not right_active:
                state.disambiguation_signing_hand = "left"
                state.disambiguation_ref_wrist_y = float(left_hand[0]["y"]) if (left_hand and len(left_hand) > 0) else 0.5
            else:
                state.disambiguation_signing_hand = "unknown"
                state.disambiguation_ref_wrist_y = 0.5
            state.disambiguation_start_time = now
            state.disambiguation_pending_count = 0
            state.disambiguation_choice_candidate = ""
            state.disambiguation_choice_streak = 0
            state.alphabet_streak_count = 0
            state.alphabet_streak_candidate = "Awaiting Sign Input"
    elif not state.disambiguation_active:
        state.disambiguation_pending_count = 0
        state.disambiguation_pending_pair = ("", "")

    if state.disambiguation_active:
        # Cancel disambiguation only when the user actually switches to a clearly different non-homograph sign;
        # never cancel simply because the other hand enters frame to pick Left/Right.
        pointing_now = _is_index_pointing(left_hand) or _is_index_pointing(right_hand)
        other_hand_selecting = bool(
            (state.disambiguation_signing_hand == "right" and left_active)
            or (state.disambiguation_signing_hand == "left" and right_active)
        )
        clear_switch = bool(
            not is_amb
            and not other_hand_selecting
            and not state.disambiguation_hover_hand
            and realsign_pred is not None
            and not (
                pointing_now
                and not two_hands_signing
                and (now - state.disambiguation_start_time) < 2.5
            )
            and (
                (two_hands_signing and state.disambiguation_signing_hand == "unknown" and (now - state.disambiguation_start_time) >= 0.4)
                or (
                    is_pred_valid
                    and pred_label not in ("", "no_sign", "unknown", "Awaiting Sign Input", state.disambiguation_top1, state.disambiguation_top2)
                )
            )
        )
        if clear_switch:
            state.disambiguation_active = False
            state.disambiguation_options = []
            state.disambiguation_top1 = ""
            state.disambiguation_top2 = ""
            state.disambiguation_signing_hand = ""
            state.disambiguation_choice_candidate = ""
            state.disambiguation_choice_streak = 0
            state.disambiguation_hover_hand = ""
        else:
            # Keep candidate confirmation paused while showing clear Left/Right prompt
            state.res_label = state.disambiguation_top1 or "Awaiting Sign Input"
            state.res_is_known = True
            return (
                f"{_format_static_display(state.disambiguation_top1, upper=True)} / {_format_static_display(state.disambiguation_top2, upper=True)}",
                round(float(max(raw_conf, 0.5)), 2),
                False,
                False,
            )

    is_candidate_valid = bool(
        hand_detected
        and has_realsign_feat
        and is_pred_valid
        and pred_label not in ("", "no_sign", "unknown", "Awaiting Sign Input")
    )
    current_prediction = pred_label if (is_candidate_valid and not is_wild_transit) else "Awaiting Sign Input"

    if is_wild_transit:
        state.alphabet_streak_count = 0
        state.alphabet_streak_candidate = "Awaiting Sign Input"
        state.alphabet_nod_committed = False
    elif current_prediction == state.alphabet_streak_candidate and current_prediction != "Awaiting Sign Input":
        state.alphabet_streak_count += 1
    else:
        state.alphabet_streak_candidate = current_prediction
        state.alphabet_streak_count = 1 if current_prediction != "Awaiting Sign Input" else 0
        state.alphabet_nod_committed = False

    if (
        state.alphabet_streak_candidate != "Awaiting Sign Input"
        and (state.alphabet_streak_count >= required_streak or (state.alphabet_streak_count >= 1 and raw_conf >= 0.65))
    ):
        state.last_settled_candidate = state.alphabet_streak_candidate
        state.last_settled_time = now

    if is_candidate_valid:
        state.transition_grace_frames = 2
        prev_ema = state.smoothed_confidence_ema
        state.smoothed_confidence_ema = 0.70 * raw_conf + 0.30 * (prev_ema if prev_ema > 0 else raw_conf)
        state.res_label = pred_label
        res_display = _format_static_display(pred_label, upper=True)
        res_conf = round(float(state.smoothed_confidence_ema), 2)
        state.res_is_known = True
        is_stable = bool(state.alphabet_streak_count >= required_streak)
    elif state.transition_grace_frames > 0 and hand_detected and state.res_label not in ("", "no_sign", "Awaiting Sign Input"):
        state.transition_grace_frames -= 1
        state.smoothed_confidence_ema *= 0.85
        res_conf = round(float(state.smoothed_confidence_ema), 2)
        res_display = _format_static_display(state.res_label, upper=False)
        is_stable = False
    else:
        state.smoothed_confidence_ema = 0.0
        state.res_label = "Awaiting Sign Input"
        res_display = (
            "Signing in progress..."
            if state.is_actively_signing
            else ("Waiting for a hand..." if not hand_detected else "Awaiting Sign Input")
        )
        res_conf = 0.0
        state.res_is_known = False
        is_stable = False

    if state.alphabet_nod_committed and nmm_marker.head_gesture != "nod":
        state.alphabet_nod_committed = False

    if nmm_marker.head_gesture == "nod":
        target_sign = (
            state.alphabet_streak_candidate
            if state.alphabet_streak_candidate != "Awaiting Sign Input"
            else (
                state.last_settled_candidate
                if (now - state.last_settled_time < 3.5)
                else (pred_label if is_candidate_valid else "")
            )
        )
        is_same_as_last = target_sign == state.alphabet_last_committed
        allow_nod_commit = bool(
            target_sign
            and not state.alphabet_nod_committed
            and ((not is_same_as_last) or state.had_idle_baseline or (now - state.alphabet_last_committed_time >= 0.85))
        )
        if allow_nod_commit:
            emitted = state.accumulator.add_continuous_token(
                target_sign,
                confidence=max(raw_conf, 0.85),
                token_type="letter",
                timestamp=now,
                bypass_debounce=True,
            )
            if emitted:
                state.alphabet_last_committed = target_sign
                state.alphabet_last_committed_time = now
                state.alphabet_repeat_lock = True
                state.alphabet_nod_committed = True
                state.had_idle_baseline = False
                state.res_label = target_sign
                res_display = f"✓ {target_sign}"
                res_conf = raw_conf if raw_conf > 0 else 0.85
                state.res_is_known = True
                is_stable = True
                awaiting_nod = False
                state.last_settled_candidate = ""
                state.disambiguation_override_label = ""
                state.disambiguation_override_until = 0.0
                state.accumulator.translate_sentence(async_neural=True)
                logger.info("COMMITTED SIGN VIA HEAD NOD: %s", target_sign)
    elif nmm_marker.head_gesture == "shake":
        had_undone = state.accumulator.reject_last()
        state.alphabet_streak_candidate = "Awaiting Sign Input"
        state.alphabet_streak_count = 0
        state.last_settled_candidate = ""
        state.alphabet_nod_committed = False
        state.disambiguation_override_label = ""
        state.disambiguation_override_until = 0.0
        state.res_label = "Awaiting Sign Input"
        res_display = "✕ Undone" if had_undone else "Awaiting Sign Input"
        res_conf = 0.0
        state.res_is_known = False
        is_stable = False
        awaiting_nod = False
        logger.info("UNDID LAST SIGN VIA HEAD SHAKE (undone=%s)", had_undone)
    elif state.alphabet_streak_count >= required_streak and state.alphabet_streak_candidate != "Awaiting Sign Input":
        state.res_label = state.alphabet_streak_candidate
        res_conf = raw_conf
        state.res_is_known = True
        is_stable = True

        if state.require_head_nod_confirm:
            if (now - state.alphabet_last_committed_time < 1.0) and (
                state.alphabet_streak_candidate == state.alphabet_last_committed
            ):
                res_display = f"✓ {state.alphabet_last_committed}"
                awaiting_nod = False
            else:
                awaiting_nod = True
                res_display = _format_static_display(state.alphabet_streak_candidate, upper=False)
        else:
            res_display = _format_static_display(state.alphabet_streak_candidate, upper=False)
            time_since_commit = now - state.alphabet_last_committed_time
            is_same_letter = state.alphabet_streak_candidate == state.alphabet_last_committed
            if (not is_same_letter) or (state.had_idle_baseline and time_since_commit >= 1.2):
                emitted = state.accumulator.add_continuous_token(
                    state.alphabet_streak_candidate,
                    confidence=raw_conf,
                    token_type="letter",
                    timestamp=now,
                )
                if emitted:
                    state.alphabet_last_committed = state.alphabet_streak_candidate
                    state.alphabet_last_committed_time = now
                    state.alphabet_repeat_lock = True
                    state.had_idle_baseline = False
                    state.accumulator.translate_sentence(async_neural=True)

    state.candidate_streak = state.alphabet_streak_count
    return res_display, res_conf, is_stable, awaiting_nod


def _reset_unified_after_phrase(state: RecognitionSessionState) -> None:
    """Clear active dynamic buffers and kinetic segmenters after a unified phrase action."""
    _clear_dynamic_stroke(state)
    state.kinetic_segmenter.reset()
    state.kinetic_segmenter_left.reset()
    state.dynamic_cooldown_until = 0.0
    state.static_hold_frames = 0
    state.unified_branch = "idle"


def _handle_phrase_debouncing(
    state: RecognitionSessionState,
    hand_detected: bool,
    hand_absent_duration: float,
    is_pred_valid: bool,
    pred_label: str,
    raw_conf: float,
    res_probs: Dict[str, float],
    raw_top_3: List[Tuple[str, float]],
    required_streak: int,
    seq_pred: Optional[ISLSequencePrediction],
    include_pred: Optional[INCLUDEResult],
    nmm_marker: Any,
    now: float,
) -> Tuple[str, float, bool, bool, Dict[str, float], List[Tuple[str, float]]]:
    """Update phrase/sequence latching, disambiguation trigger, and head-nod confirmation."""
    awaiting_nod = False
    active_model = state.active_model

    if is_pred_valid and pred_label not in ("", "no_sign", "unknown", "Awaiting Sign Input", "awaiting_sign"):
        state.last_word_label = pred_label
        if active_model == "include_stream" and include_pred is not None:
            state.last_word_display = include_pred.display_name
        elif active_model in _SEQ_LSTM_MODELS or active_model == "unified":
            state.last_word_display = DISPLAY_NAMES.get(pred_label, pred_label.upper().replace("_", " "))
        else:
            state.last_word_display = DISPLAY_NAMES.get(pred_label, pred_label.upper())
        state.last_word_conf = raw_conf
        state.last_word_is_known = True
        state.last_word_probs = res_probs
        state.last_word_top3 = raw_top_3
        state.last_word_pred_time = now
        state.last_settled_phrase = state.last_word_display
        state.last_settled_phrase_time = now

    has_recent_pred = bool(state.last_word_is_known and (now - state.last_word_pred_time < 3.0))
    has_settled_phrase = bool(state.last_settled_phrase and (now - state.last_settled_phrase_time < 3.5))
    target_phrase = (
        state.last_word_display
        if (has_recent_pred and state.last_word_display)
        else (state.last_settled_phrase if has_settled_phrase else "")
    )

    if target_phrase:
        state.res_label = state.last_word_label or target_phrase
        res_conf = state.last_word_conf if state.last_word_conf > 0 else 0.85
        state.res_is_known = True
        is_stable = True
        if not res_probs and state.last_word_probs:
            res_probs = state.last_word_probs
        if not raw_top_3 and state.last_word_top3:
            raw_top_3 = state.last_word_top3

        if state.candidate_label == target_phrase:
            state.candidate_streak += 1
        else:
            state.candidate_label = target_phrase
            state.candidate_streak = 1
            state.phrase_nod_committed = False

        if (now - state.last_committed_time < 1.0) and (target_phrase == state.last_committed_sign):
            res_display = f"✓ {target_phrase}"
            awaiting_nod = False
        elif state.require_head_nod_confirm:
            awaiting_nod = True
            res_display = target_phrase
        else:
            awaiting_nod = False
            res_display = target_phrase

        if seq_pred and getattr(seq_pred, "is_ambiguous", False) and len(seq_pred.top_3) >= 2 and not state.disambiguation_active:
            t1_lbl, t2_lbl = seq_pred.top_3[0][0], seq_pred.top_3[1][0]
            if t1_lbl not in ("no_sign", "unknown") and t2_lbl not in ("no_sign", "unknown"):
                state.disambiguation_active = True
                state.disambiguation_top1 = t1_lbl
                state.disambiguation_top2 = t2_lbl
                state.disambiguation_options = [
                    {"label": t1_lbl, "display": DISPLAY_NAMES.get(t1_lbl, t1_lbl.upper().replace("_", " ")), "hand": "left"},
                    {"label": t2_lbl, "display": DISPLAY_NAMES.get(t2_lbl, t2_lbl.upper().replace("_", " ")), "hand": "right"},
                ]
                state.disambiguation_start_time = now
    else:
        if not hand_detected and (now - state.last_settled_phrase_time >= 3.5):
            state.last_word_label = ""
            state.last_word_display = ""
            state.last_word_conf = 0.0
            state.last_word_is_known = False
            state.last_settled_phrase = ""
            state.phrase_nod_committed = False
            state.alphabet_nod_committed = False
            state.last_word_probs = {}
            state.last_word_top3 = []
            state.had_idle_baseline = True

        state.res_label = "Awaiting Sign Input"
        res_display = (
            "Signing in progress..."
            if state.is_actively_signing
            else ("Waiting for a hand..." if not hand_detected else "Awaiting Sign Input")
        )
        res_conf = 0.0
        state.res_is_known = False
        is_stable = False
        state.candidate_streak = 0
        state.candidate_label = ""
        awaiting_nod = False

    if state.phrase_nod_committed and (now - state.last_committed_time >= 0.80):
        state.phrase_nod_committed = False

    if nmm_marker.head_gesture == "nod":
        if target_phrase and not state.phrase_nod_committed and not state.disambiguation_active:
            state.accumulator.add_token(target_phrase, token_type="phrase", timestamp=now)
            state.accumulator.translate_sentence(async_neural=True)
            state.last_committed_sign = target_phrase
            state.last_committed_time = now
            state.phrase_nod_committed = True
            state.last_settled_phrase = ""
            state.last_word_label = ""
            state.last_word_is_known = False
            state.res_label = target_phrase
            res_display = f"✓ {target_phrase}"
            res_conf = max(state.last_word_conf, 0.85)
            state.res_is_known = True
            is_stable = True
            awaiting_nod = False
            if active_model == "unified":
                _reset_unified_after_phrase(state)
            logger.info("COMMITTED PHRASE VIA HEAD NOD: %s", target_phrase)
    elif nmm_marker.head_gesture == "shake":
        had_undone = state.accumulator.reject_last(remove_whole_token=True)
        state.accumulator.detected_negation = False
        state.candidate_streak = 0
        state.phrase_nod_committed = False
        state.last_settled_phrase = ""
        state.last_word_label = ""
        state.last_word_is_known = False
        state.res_label = "Awaiting Sign Input"
        res_display = "✕ Undone" if had_undone else "Awaiting Sign Input"
        res_conf = 0.0
        state.res_is_known = False
        is_stable = False
        awaiting_nod = False
        if active_model == "unified":
            _reset_unified_after_phrase(state)
        logger.info("UNDID LAST PHRASE VIA HEAD SHAKE (undone=%s)", had_undone)
    elif (
        not state.require_head_nod_confirm
        and target_phrase
        and state.candidate_streak >= required_streak
        and not state.disambiguation_active
    ):
        is_same_sign = target_phrase == state.last_committed_sign
        can_commit = (hand_absent_duration >= 0.5 and state.had_idle_baseline) if is_same_sign else True
        if can_commit:
            state.accumulator.add_token(target_phrase, token_type="phrase", timestamp=now)
            state.accumulator.translate_sentence(async_neural=True)
            state.last_committed_sign = target_phrase
            state.last_committed_time = now
            state.had_idle_baseline = False
            if active_model == "unified":
                _reset_unified_after_phrase(state)
                state.last_settled_phrase = ""
                state.last_word_label = ""
                state.last_word_is_known = False

    return res_display, res_conf, is_stable, awaiting_nod, res_probs, raw_top_3


def _resolve_disambiguation_by_hand_lift(
    state: RecognitionSessionState,
    left_hand: List[Dict[str, float]],
    right_hand: List[Dict[str, float]],
    has_left: bool,
    has_right: bool,
    required_streak: int,
    now: float,
    pose: Optional[List[Dict[str, float]]] = None,
) -> Optional[str]:
    if not state.disambiguation_active:
        return None

    rest_y = float(getattr(state, "client_rest_y", 0.82))
    sel_y_ceil = min(0.83, max(0.35, rest_y - 0.02))
    mirrored = bool(getattr(state, "client_mirrored", True))

    mid_cam_x = 0.50
    if pose and len(pose) > 12:
        p11_x = pose[11].get("x") if isinstance(pose[11], dict) else getattr(pose[11], "x", None)
        p12_x = pose[12].get("x") if isinstance(pose[12], dict) else getattr(pose[12], "x", None)
        if p11_x is not None and p12_x is not None:
            mid_cam_x = 0.5 * (float(p11_x) + float(p12_x))

    mid_vx = _to_visual_x(mid_cam_x, mirrored)

    lw_ok = bool(
        has_left
        and len(left_hand) > 0
        and min(float(left_hand[0]["y"]), float(left_hand[8]["y"]) if len(left_hand) > 8 else 1.0) < sel_y_ceil
    )
    rw_ok = bool(
        has_right
        and len(right_hand) > 0
        and min(float(right_hand[0]["y"]), float(right_hand[8]["y"]) if len(right_hand) > 8 else 1.0) < sel_y_ceil
    )

    cand_choice = ""
    hover_hand = ""
    signing_hand = getattr(state, "disambiguation_signing_hand", "unknown") or "unknown"
    allow_same_hand_point = (now - state.disambiguation_start_time) >= 0.20

    def _map_zone(zone: str) -> Tuple[str, str]:
        if zone == "left":
            return state.disambiguation_top1, "left"
        if zone == "right":
            return state.disambiguation_top2, "right"
        return "", ""

    if signing_hand == "right":
        if lw_ok:
            zone, _ = _pointer_screen_zone(left_hand, mirrored, mid_vx, strict_box_only=False)
            cand_choice, hover_hand = _map_zone(zone)
        elif rw_ok:
            if allow_same_hand_point:
                zone, _ = _pointer_screen_zone(right_hand, mirrored, mid_vx, strict_box_only=True)
                cand_choice, hover_hand = _map_zone(zone)
            if not cand_choice and float(right_hand[0]["y"]) < min(0.24, float(getattr(state, "disambiguation_ref_wrist_y", 0.5)) - 0.16):
                cand_choice, hover_hand = _map_zone("right")
    elif signing_hand == "left":
        if rw_ok:
            zone, _ = _pointer_screen_zone(right_hand, mirrored, mid_vx, strict_box_only=False)
            cand_choice, hover_hand = _map_zone(zone)
        elif lw_ok:
            if allow_same_hand_point:
                zone, _ = _pointer_screen_zone(left_hand, mirrored, mid_vx, strict_box_only=True)
                cand_choice, hover_hand = _map_zone(zone)
            if not cand_choice and float(left_hand[0]["y"]) < min(0.24, float(getattr(state, "disambiguation_ref_wrist_y", 0.5)) - 0.16):
                cand_choice, hover_hand = _map_zone("left")
    else:
        # 2-hand / unknown signing hand: direct finger pointing on either side box or elevated hand side
        if allow_same_hand_point:
            for h_cand in (left_hand if lw_ok else None, right_hand if rw_ok else None):
                zone, _ = _pointer_screen_zone(h_cand, mirrored, mid_vx, strict_box_only=True)
                if zone:
                    cand_choice, hover_hand = _map_zone(zone)
                    break
        if not cand_choice:
            if lw_ok and rw_ok:
                lw_y = float(left_hand[0]["y"])
                rw_y = float(right_hand[0]["y"])
                if lw_y < rw_y - 0.10:
                    cand_choice, hover_hand = _map_zone("left")
                elif rw_y < lw_y - 0.10:
                    cand_choice, hover_hand = _map_zone("right")
            elif lw_ok and float(left_hand[0]["y"]) < 0.28:
                cand_choice, hover_hand = _map_zone("left")
            elif rw_ok and float(right_hand[0]["y"]) < 0.28:
                cand_choice, hover_hand = _map_zone("right")

    state.disambiguation_hover_hand = hover_hand
    resolved_choice = ""
    if cand_choice:
        if cand_choice == state.disambiguation_choice_candidate:
            state.disambiguation_choice_streak += 1
        else:
            state.disambiguation_choice_candidate = cand_choice
            state.disambiguation_choice_streak = 1
        if state.disambiguation_choice_streak >= 2:
            resolved_choice = cand_choice
    else:
        state.disambiguation_choice_candidate = ""
        state.disambiguation_choice_streak = 0

    if resolved_choice:
        is_static_char = len(resolved_choice) == 1 and resolved_choice.isalnum()
        disp = (
            resolved_choice.upper()
            if is_static_char
            else DISPLAY_NAMES.get(resolved_choice.lower(), resolved_choice.upper().replace("_", " "))
        )
        # Moving the other hand Left/Right is an explicit user confirmation -> enter directly into buffer
        if is_static_char:
            state.accumulator.add_continuous_token(
                disp,
                confidence=0.95,
                token_type="letter",
                timestamp=now,
                bypass_debounce=True,
            )
            state.alphabet_last_committed = resolved_choice
            state.alphabet_last_committed_time = now
            state.alphabet_nod_committed = True
            state.alphabet_repeat_lock = True
            state.had_idle_baseline = False
            state.alphabet_streak_candidate = resolved_choice
            state.alphabet_streak_count = required_streak
            state.disambiguation_override_label = resolved_choice
            state.disambiguation_override_until = now + 1.5
        else:
            state.accumulator.add_token(disp, token_type="phrase", timestamp=now)
            state.last_committed_sign = disp
            state.last_committed_time = now
            state.phrase_nod_committed = True
            state.candidate_label = resolved_choice
            state.candidate_streak = required_streak
        state.accumulator.translate_sentence(async_neural=True)

        state.disambiguation_cooldown_until = now + 2.5
        state.disambiguation_active = False
        state.disambiguation_options = []
        state.disambiguation_top1 = ""
        state.disambiguation_top2 = ""
        state.disambiguation_signing_hand = ""
        state.disambiguation_choice_candidate = ""
        state.disambiguation_choice_streak = 0
        state.disambiguation_hover_hand = ""
        return resolved_choice

    if now - state.disambiguation_start_time > 6.0:
        state.disambiguation_active = False
        state.disambiguation_options = []
        state.disambiguation_top1 = ""
        state.disambiguation_top2 = ""
        state.disambiguation_signing_hand = ""
        state.disambiguation_choice_candidate = ""
        state.disambiguation_choice_streak = 0
        state.disambiguation_hover_hand = ""
        state.disambiguation_cooldown_until = now + 2.0

    return None


__all__ = [
    "_SEQ_LSTM_MODELS",
    "_format_static_display",
    "_handle_alphabet_debouncing",
    "_handle_phrase_debouncing",
    "_resolve_disambiguation_by_hand_lift",
]
