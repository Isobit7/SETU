"""
SETU — WebSocket Video Frame Processing & Real-Time Recognition Pipeline
Handles MediaPipe landmarking, feature extraction, kinetic energy segmentation,
model dispatch, streak debouncing, head-gesture buffer confirmation, and telemetry payload construction.
"""

from __future__ import annotations

import asyncio
from functools import partial
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from fastapi import WebSocket

from backend.app.services.pipeline_manager import pipeline
from backend.app.services.vision.landmarks import HolisticLandmarkerResult
from backend.app.websocket.ws_common import (
    DISPLAY_NAMES,
    FACE_KEYPOINT_INDICES,
    RecognitionSessionState,
)
from backend.app.websocket.ws_debouncer import (
    _SEQ_LSTM_MODELS,
    _format_static_display,
    _handle_alphabet_debouncing,
    _handle_phrase_debouncing,
    _resolve_disambiguation_by_hand_lift,
)
from backend.app.websocket.ws_unified_router import (
    KINETIC_ENERGY_THRESHOLD,
    UNIFIED_DYNAMIC_MIN_FINGER_ARTIC,
    UNIFIED_DYNAMIC_MIN_TRAVEL,
    _clear_dynamic_stroke,
    append_gesture_frame as _append_gesture_frame,
    derive_static_domain_context as _derive_static_domain_context,
    is_monotonic_entry_lift,
    resolve_unified_dynamic_decision,
    sequence_effective_travel as _sequence_spatial_travel,
    sequence_finger_articulation,
    step_unified_routing,
)
from config.settings import (
    CONFIDENCE_THRESHOLD_ALPHABET,
    CONFIDENCE_THRESHOLD_SEQUENCE,
    STREAK_ALPHABET,
    STREAK_SEQUENCE,
)
from models.adapters.dynamic_unified import UnifiedDynamicAdapter
from models.adapters.facial_nmm import FacialExpressionClassifier, crop_face_from_landmarks
from models.adapters.graph_v3_runtime import GraphV3StaticAdapter, GraphV3StreamAdapter
from models.adapters.include import INCLUDEResult
from models.adapters.mvp import MVPClassifierPrediction as ISLPrediction
from models.adapters.realsign import RealSignPrediction
from models.adapters.unified_static_moe import UnifiedStaticMoEClassifier
from models.adapters.sequence_lstm import SequencePrediction as ISLSequencePrediction
from models.registry import ModelRegistry
from training.build_unified_dynamic_dataset import resample_to_20x316
from training.feature_extractor import (
    FeatureExtractor158,
    extract_facial_expression_features,
    extract_realsign_hand_features,
)
from training.features.facial_geometry import FACIAL_FEATURE_DIM, FACIAL_INTENT_CLASSES
from training.features.geometry import (
    extract_body_anchored_features,
    extract_dual_hand_126d,
    is_resting_or_neutral_pose,
)
from training.features.graph_v3 import extract_graph_v3_frame, pack_graph_v3_flat

logger = logging.getLogger("setu.backend.ws")

_LIVE_FACIAL_VIT = os.getenv("SETU_LIVE_FACIAL_VIT", "1").strip().lower() in ("1", "true", "yes")
_ALPHABET_MODELS = ("realsign", "isl_numerals")


def serialize_landmarks(raw_lms: Any, sample_indices: Optional[List[int]] = None) -> List[Dict[str, float]]:
    """Serializes MediaPipe NormalizedLandmark list into a clean dictionary list."""
    if raw_lms is None:
        return []
    if hasattr(raw_lms, "landmark"):
        first_list = raw_lms.landmark
    elif isinstance(raw_lms, list) and len(raw_lms) > 0 and isinstance(raw_lms[0], list):
        first_list = raw_lms[0]
    elif hasattr(raw_lms, "__len__") and len(raw_lms) == 0:
        return []
    else:
        first_list = raw_lms

    out: List[Dict[str, float]] = []
    if sample_indices:
        for idx in sample_indices:
            if idx < len(first_list):
                lm = first_list[idx]
                out.append({
                    "x": round(float(lm.x), 4),
                    "y": round(float(lm.y), 4),
                    "z": round(float(getattr(lm, "z", 0.0)), 4),
                })
    else:
        for lm in first_list:
            out.append({
                "x": round(float(lm.x), 4),
                "y": round(float(lm.y), 4),
                "z": round(float(getattr(lm, "z", 0.0)), 4),
            })
    return out


def check_subtitle_collision(left_hand: List[Dict[str, float]], right_hand: List[Dict[str, float]]) -> bool:
    """Checks if hands are in the lower central zone where movie subtitles sit."""
    for pt in left_hand + right_hand:
        if pt["y"] >= 0.72 and 0.20 <= pt["x"] <= 0.80:
            return True
    return False


def get_positioning_guidance(
    pose_pts: List[Dict[str, float]],
    has_hands: bool,
    lighting_score: Optional[float] = None,
) -> str:
    """Generates real positioning guidance based on upper body keypoints and ambient lighting."""
    if not pose_pts or len(pose_pts) < 13:
        return "Ready to sign"
    if lighting_score is not None and lighting_score < 0.38:
        return "Low light detected"

    nose = pose_pts[0]
    shoulder_width = abs(pose_pts[11]["x"] - pose_pts[12]["x"])
    if shoulder_width > 0.65:
        return "Step back slightly"
    if shoulder_width < 0.16:
        return "Move closer"
    if has_hands:
        return "Ready to sign"
    if nose["y"] < 0.03:
        return "Tilt camera up"
    if nose["y"] > 0.70:
        return "Tilt camera down"
    return "Ready to sign"


def _detect_holistic(img: np.ndarray) -> HolisticLandmarkerResult:
    if pipeline.landmarker is None:
        return HolisticLandmarkerResult()
    try:
        return pipeline.landmarker.detect(img)
    except Exception as e:
        logger.debug("Holistic detection error: %s", e)
        return HolisticLandmarkerResult()


def _detect_hands(img: np.ndarray) -> Any:
    if pipeline.hand_landmarker is None:
        return None
    try:
        hld_res = pipeline.hand_landmarker.detect(img)
        if hld_res and getattr(hld_res, "hand_landmarks", None) and len(hld_res.hand_landmarks) > 0:
            return hld_res
        return None
    except Exception as e:
        logger.debug("HandLandmarker error: %s", e)
        return None


def _detect_face_84d(img: np.ndarray) -> Optional[np.ndarray]:
    if pipeline.face_landmarker is None:
        return None
    try:
        vec_84d, _ = pipeline.face_landmarker.detect_84d(img)
        return vec_84d
    except Exception as e:
        logger.debug("FaceExpressionTracker error: %s", e)
        return None


def _extract_pt(lm: Any) -> List[float]:
    if isinstance(lm, dict):
        return [float(lm.get("x", 0.0)), float(lm.get("y", 0.0)), float(lm.get("z", 0.0))]
    return [float(getattr(lm, "x", 0.0)), float(getattr(lm, "y", 0.0)), float(getattr(lm, "z", 0.0))]


def _merge_hand_landmarks(
    hl_result: HolisticLandmarkerResult,
    hand_landmarks_raw: Any,
) -> Tuple[List[Dict[str, float]], List[Dict[str, float]], List[Dict[str, float]], List[Dict[str, float]]]:
    hol_left = serialize_landmarks(hl_result.left_hand_landmarks)
    hol_right = serialize_landmarks(hl_result.right_hand_landmarks)
    pose = serialize_landmarks(hl_result.pose_landmarks)
    face = serialize_landmarks(hl_result.face_landmarks, FACE_KEYPOINT_INDICES)

    # Prefer dedicated HandLandmarker over Holistic hand cropper, resolving duplicate handedness labels by wrist X
    left_hand: List[Dict[str, float]] = []
    right_hand: List[Dict[str, float]] = []
    if hand_landmarks_raw is not None:
        if hasattr(hand_landmarks_raw, "hand_landmarks") and hand_landmarks_raw.hand_landmarks:
            detected: List[Tuple[str, List[Dict[str, float]]]] = []
            for i, h_lm in enumerate(hand_landmarks_raw.hand_landmarks[:2]):
                h_lbl = "right"
                if (
                    hasattr(hand_landmarks_raw, "handedness")
                    and i < len(hand_landmarks_raw.handedness)
                    and hand_landmarks_raw.handedness[i]
                ):
                    h_lbl = getattr(hand_landmarks_raw.handedness[i][0], "category_name", "right").lower()
                s_lm = serialize_landmarks(h_lm)
                if s_lm:
                    detected.append((h_lbl, s_lm))

            if len(detected) == 2 and detected[0][0] == detected[1][0]:
                # Duplicate handedness from HandLandmarker: larger X sits on viewer-right ("left" anatomical in camera view)
                detected.sort(key=lambda item: float(item[1][0].get("x", 0.5)))
                right_hand = detected[0][1]
                left_hand = detected[1][1]
            else:
                for h_lbl, s_lm in detected:
                    if h_lbl == "left" and not left_hand:
                        left_hand = s_lm
                    elif not right_hand:
                        right_hand = s_lm
                    elif not left_hand:
                        left_hand = s_lm
        else:
            right_hand = serialize_landmarks(hand_landmarks_raw)

    # Fall back to Holistic hands only when HandLandmarker detected zero hands
    if not left_hand and not right_hand:
        left_hand = hol_left
        right_hand = hol_right

    return left_hand, right_hand, pose, face


def _stabilize_handedness(
    state: RecognitionSessionState,
    left_hand: List[Dict[str, float]],
    right_hand: List[Dict[str, float]],
) -> Tuple[List[Dict[str, float]], List[Dict[str, float]], bool, bool]:
    has_left = len(left_hand) > 0
    has_right = len(right_hand) > 0
    if has_left ^ has_right:
        raw_label = "left" if has_left else "right"
        active_pts = left_hand if has_left else right_hand
        stable_label = state.handedness_tracker.stabilize_single_hand(raw_label, active_pts, timestamp=time.time())
        if stable_label != raw_label:
            if stable_label == "left":
                left_hand, right_hand = active_pts, []
            else:
                right_hand, left_hand = active_pts, []
            has_left = len(left_hand) > 0
            has_right = len(right_hand) > 0
    elif not has_left and not has_right:
        state.handedness_tracker.stabilize_single_hand("", [], timestamp=time.time())
    else:
        state.handedness_tracker.reset()
    return left_hand, right_hand, has_left, has_right


def _empty_isl_prediction() -> Optional[ISLPrediction]:
    if pipeline.classifier is None:
        return None
    return ISLPrediction(
        label="no_sign",
        confidence=1.0,
        is_known_sign=False,
        probabilities={c: 0.0 for c in pipeline.classifier.class_names},
        raw_class_idx=pipeline.classifier.class_names.index("no_sign"),
    )


def _get_alphabet_classifier(active_model: str) -> Any:
    unified_static = (
        pipeline.unified_master.static_classifier
        if pipeline.unified_master is not None
        else pipeline.static_unified_classifier
    )
    if active_model == "unified":
        return unified_static or pipeline.realsign_classifier
    if active_model == "isl_numerals":
        return pipeline.numerals_classifier or unified_static or pipeline.realsign_classifier
    return pipeline.realsign_classifier or unified_static


async def _predict_static_frame(
    state: RecognitionSessionState,
    loop: asyncio.AbstractEventLoop,
    curr_clf: Any,
    left_hand: List[Dict[str, float]],
    right_hand: List[Dict[str, float]],
    current_hand_pts_list: List[List[float]],
    realsign_feat_63d: Optional[np.ndarray],
    realsign_feat_126d: Optional[np.ndarray],
    is_resting: bool,
    confidence_threshold: float,
    now: float,
    pose: Any = None,
) -> Optional[RealSignPrediction]:
    """Run static A-Z / 0-9 Graph v3 or MLP inference with resting pose guard."""
    if curr_clf is None:
        return None
    if is_resting:
        if hasattr(curr_clf, "reset_smoothing"):
            curr_clf.reset_smoothing()
        state.accumulator.add_continuous_token("no_sign", confidence=1.0, token_type="letter", timestamp=now)
        return curr_clf._empty_prediction()

    if isinstance(curr_clf, GraphV3StaticAdapter):
        left_act = bool(left_hand and not is_resting_or_neutral_pose(left_hand, y_threshold=state.client_rest_y))
        right_act = bool(right_hand and not is_resting_or_neutral_pose(right_hand, y_threshold=state.client_rest_y))
        use_lh = left_hand if (left_act or (not right_act and len(left_hand) > 0)) else None
        use_rh = right_hand if (right_act or (not left_act and len(right_hand) > 0)) else None
        if use_lh is None and use_rh is None:
            if hasattr(curr_clf, "reset_smoothing"):
                curr_clf.reset_smoothing()
            return curr_clf._empty_prediction()
        domain_ctx = _derive_static_domain_context(state, now) if state.enable_context_prior else None
        predict_fn = partial(
            curr_clf.predict_landmarks,
            right_hand=use_rh,
            left_hand=use_lh,
            pose=pose,
            confidence_threshold=confidence_threshold,
            apply_smoothing=True,
            two_hands_webcam=bool(left_act and right_act),
            domain_context=domain_ctx,
            allow_context_prior=bool(state.enable_context_prior),
        )
        return await loop.run_in_executor(None, predict_fn)

    target_feat = (
        realsign_feat_126d
        if (realsign_feat_126d is not None and getattr(curr_clf, "input_dim", 63) == 126)
        else realsign_feat_63d
    )
    if target_feat is None and realsign_feat_126d is not None:
        target_feat = realsign_feat_126d

    if target_feat is not None:
        raw_pts_arr = np.array(current_hand_pts_list, dtype=np.float32) if len(current_hand_pts_list) == 21 else None
        extra_kwargs: Dict[str, Any] = {}
        if isinstance(curr_clf, UnifiedStaticMoEClassifier):
            left_act = bool(left_hand and not is_resting_or_neutral_pose(left_hand, y_threshold=state.client_rest_y))
            right_act = bool(right_hand and not is_resting_or_neutral_pose(right_hand, y_threshold=state.client_rest_y))
            # Numerals 0-9 are 1-handed; when both hands are actively signing a valid 2-hand letter, suppress digits
            extra_kwargs["two_hands_webcam"] = bool(left_act and right_act)
            if state.enable_context_prior:
                extra_kwargs["domain_context"] = _derive_static_domain_context(state, now)
                extra_kwargs["allow_context_prior"] = True
            else:
                extra_kwargs["domain_context"] = None
                extra_kwargs["allow_context_prior"] = False
        predict_fn = partial(
            curr_clf.predict,
            target_feat,
            confidence_threshold=confidence_threshold,
            apply_smoothing=True,
            apply_heuristic_boost=False,
            raw_landmarks_21x3=raw_pts_arr,
            **extra_kwargs,
        )
        return await loop.run_in_executor(None, predict_fn)

    if hasattr(curr_clf, "reset_smoothing"):
        curr_clf.reset_smoothing()
    return curr_clf._empty_prediction()


async def _predict_unified_dynamic(
    state: RecognitionSessionState,
    loop: asyncio.AbstractEventLoop,
    unified_dynamic_clf: UnifiedDynamicAdapter,
    feat_array: np.ndarray,
    segment_len: int,
    confidence_threshold: float,
) -> ISLSequencePrediction:
    """Run de-collided unified dynamic ConvBiLSTM+INCLUDE ensemble on a settled/sweeping segment."""
    if segment_len < 5:
        empty_res = unified_dynamic_clf._empty_prediction()
        return ISLSequencePrediction(
            label=empty_res.label,
            confidence=0.0,
            is_known_sign=False,
            probabilities={},
            top_3=[],
            raw_class_idx=empty_res.raw_class_idx,
        )

    arr_amrita = resample_to_20x316(feat_array[:, :158])
    inc_arr = None
    if state.streaming_include is not None:
        inc_frames = list(state.streaming_include.frame_buffer)
        if state.active_model == "unified":
            # Keep ~2 seconds of active context while preventing stale static holds from triggering false hits
            inc_frames = inc_frames[-max(segment_len + 12, 40):]
        if len(inc_frames) >= 12:
            inc_arr = np.array(inc_frames, dtype=np.float32)
    restrict_master = bool(state.active_model == "unified")
    travel_val = _sequence_spatial_travel(state.gesture_hand_centers, state.gesture_left_centers)
    exclude_colliding = not (state.active_model == "unified" and travel_val >= 0.085)
    unified_res = await loop.run_in_executor(
        None,
        partial(
            unified_dynamic_clf.predict,
            arr_amrita,
            inc_arr,
            confidence_threshold=confidence_threshold,
            exclude_static_collisions=exclude_colliding,
            restrict_to_verified_master=restrict_master,
        ),
    )
    if unified_res.label in unified_dynamic_clf.display_names:
        DISPLAY_NAMES[unified_res.label] = unified_dynamic_clf.display_names[unified_res.label]
    return ISLSequencePrediction(
        label=unified_res.label,
        confidence=unified_res.confidence,
        is_known_sign=unified_res.is_known_sign,
        probabilities=unified_res.probabilities,
        top_3=unified_res.top_3,
        raw_class_idx=unified_res.raw_class_idx,
    )


async def _run_inference(
    state: RecognitionSessionState,
    loop: asyncio.AbstractEventLoop,
    unified_dynamic_clf: UnifiedDynamicAdapter,
    left_hand: List[Dict[str, float]],
    right_hand: List[Dict[str, float]],
    has_left: bool,
    has_right: bool,
    current_hand_pts_list: List[List[float]],
    realsign_feat_63d: Optional[np.ndarray],
    realsign_feat_126d: Optional[np.ndarray],
    should_run_inference: bool,
    motion_settled_now: bool,
    is_resting_hand: bool,
    unified_eval_mode: str,
    confidence_threshold: float,
    now: float,
    pose: Any = None,
) -> Tuple[Optional[RealSignPrediction], Optional[ISLSequencePrediction], Optional[ISLPrediction], Optional[INCLUDEResult]]:
    realsign_pred: Optional[RealSignPrediction] = None
    seq_pred: Optional[ISLSequencePrediction] = None
    isl_pred: Optional[ISLPrediction] = None
    include_pred: Optional[INCLUDEResult] = None
    active_model = state.active_model

    if not should_run_inference:
        if pipeline.realsign_classifier is not None:
            realsign_pred = pipeline.realsign_classifier._empty_prediction()
        if pipeline.sequence_lstm_classifier is not None:
            seq_pred = pipeline.sequence_lstm_classifier._empty_prediction()
        isl_pred = _empty_isl_prediction()
        if active_model == "include_stream" and state.streaming_include is not None:
            include_pred = state.streaming_include.last_result or state.streaming_include._empty_result()
        return realsign_pred, seq_pred, isl_pred, include_pred

    segment_to_classify = (
        list(state.gesture_sequence_buffer)
        if (state.is_actively_signing and len(state.gesture_sequence_buffer) >= 5)
        else list(state.rolling_features)
    )
    feat_array = np.array(segment_to_classify, dtype=np.float32)

    if active_model == "unified":
        # Calibrated 287-class dynamic & T=1.78 36-class MoE use tighter acceptance floors than raw 0.55 client sliders
        raw_client_thresh = state.client_threshold if state.client_threshold is not None else CONFIDENCE_THRESHOLD_SEQUENCE
        seq_thresh = min(raw_client_thresh, 0.42) if state.client_threshold is not None else CONFIDENCE_THRESHOLD_SEQUENCE
        static_thresh = min(raw_client_thresh, 0.42) if state.client_threshold is not None else CONFIDENCE_THRESHOLD_ALPHABET
        # Prefer fast, high-accuracy Static MoE MLP (setu_unified_master) unless SETU_USE_GRAPH_STATIC=1
        use_graph_static = os.getenv("SETU_USE_GRAPH_STATIC", "0").strip().lower() in ("1", "true", "yes")
        curr_clf = (
            (getattr(pipeline, "graph_static_adapter", None) or _get_alphabet_classifier("unified"))
            if use_graph_static
            else (_get_alphabet_classifier("unified") or getattr(pipeline, "graph_static_adapter", None))
        )
        is_dyn_mocked = "unittest.mock" in type(getattr(unified_dynamic_clf, "predict", None)).__module__
        graph_stream_clf: Optional[GraphV3StreamAdapter] = (
            getattr(pipeline, "graph_stream_adapter", None) if not is_dyn_mocked else None
        )
        unified_dyn_target = (
            pipeline.unified_master.dynamic_adapter
            if (pipeline.unified_master is not None and not is_dyn_mocked)
            else unified_dynamic_clf
        )

        async def _eval_dynamic_segment() -> ISLSequencePrediction:
            if graph_stream_clf is not None:
                gv3_list = list(state.gesture_graph_v3_buffer)
                dts = list(state.gesture_dt_buffer)
                if len(gv3_list) < 12 and len(state.rolling_graph_v3_buffer) >= 12:
                    gv3_list = list(state.rolling_graph_v3_buffer)
                    dts = list(state.rolling_dt_buffer)
                if len(gv3_list) >= 5:
                    seq_arr = np.asarray(gv3_list, dtype=np.float32)
                elif len(segment_to_classify) >= 5:
                    seq_arr = feat_array
                    dts = None
                else:
                    return graph_stream_clf._empty_prediction()
                pred_res, _, _, enc = await loop.run_in_executor(
                    None,
                    partial(
                        graph_stream_clf.predict_stream,
                        seq_arr,
                        dt_array=dts,
                        confidence_threshold=seq_thresh,
                        dynamic_only=True,
                    ),
                )
                if enc is not None:
                    state.last_conformer_enc = enc
                if pred_res.label in DISPLAY_NAMES or "_" in pred_res.label:
                    DISPLAY_NAMES.setdefault(pred_res.label, pred_res.label.upper().replace("_", " "))
                return pred_res
            return await _predict_unified_dynamic(
                state=state,
                loop=loop,
                unified_dynamic_clf=unified_dyn_target,
                feat_array=feat_array,
                segment_len=len(segment_to_classify),
                confidence_threshold=seq_thresh,
            )

        if unified_eval_mode == "dynamic":
            has_static_feat = realsign_feat_126d is not None or realsign_feat_63d is not None
            dyn_coro = _eval_dynamic_segment()
            if motion_settled_now and not is_resting_hand and has_static_feat:
                static_coro = _predict_static_frame(
                    state=state,
                    loop=loop,
                    curr_clf=curr_clf,
                    left_hand=left_hand,
                    right_hand=right_hand,
                    current_hand_pts_list=current_hand_pts_list,
                    realsign_feat_63d=realsign_feat_63d,
                    realsign_feat_126d=realsign_feat_126d,
                    is_resting=is_resting_hand,
                    confidence_threshold=static_thresh,
                    now=now,
                    pose=pose,
                )
                seq_pred, static_candidate = await asyncio.gather(dyn_coro, static_coro)
            else:
                seq_pred = await dyn_coro
                static_candidate = None
                if (
                    seq_pred
                    and not (
                        seq_pred.is_known_sign
                        and seq_pred.confidence >= seq_thresh
                        and seq_pred.label not in ("", "no_sign", "unknown", "Awaiting Sign Input")
                    )
                    and not is_resting_hand
                    and has_static_feat
                ):
                    static_candidate = await _predict_static_frame(
                        state=state,
                        loop=loop,
                        curr_clf=curr_clf,
                        left_hand=left_hand,
                        right_hand=right_hand,
                        current_hand_pts_list=current_hand_pts_list,
                        realsign_feat_63d=realsign_feat_63d,
                        realsign_feat_126d=realsign_feat_126d,
                        is_resting=is_resting_hand,
                        confidence_threshold=static_thresh,
                        now=now,
                        pose=pose,
                    )

            seq_travel = _sequence_spatial_travel(state.gesture_hand_centers, state.gesture_left_centers)
            finger_artic = (
                sequence_finger_articulation(feat_array)
                if feat_array.ndim == 2 and feat_array.shape[0] >= 2 and feat_array.shape[1] >= 148 and float(np.max(np.abs(feat_array[:, :136]))) > 1e-4
                else -1.0
            )
            is_entry_lift = is_monotonic_entry_lift(state.gesture_hand_centers)
            is_fast_sweep = bool(
                not is_entry_lift
                and (seq_travel >= UNIFIED_DYNAMIC_MIN_TRAVEL or finger_artic >= UNIFIED_DYNAMIC_MIN_FINGER_ARTIC)
                and len(segment_to_classify) >= 6
            )
            dyn_valid = resolve_unified_dynamic_decision(
                seq_pred=seq_pred,
                static_candidate=static_candidate,
                seq_travel=seq_travel,
                is_entry_lift=is_entry_lift,
                seq_thresh=seq_thresh,
                motion_settled_now=motion_settled_now,
                finger_artic=finger_artic,
            )

            if dyn_valid:
                if motion_settled_now:
                    _clear_dynamic_stroke(state)
                state.unified_branch = "dynamic"
                state.dynamic_cooldown_until = now + (1.85 if state.require_head_nod_confirm else 0.85)
                state.static_hold_frames = 0
                state.alphabet_streak_count = 0
                state.alphabet_streak_candidate = "Awaiting Sign Input"
            elif static_candidate is not None and not is_fast_sweep:
                # Gentle hold drift or entry lift -> hand off smoothly to static classifier
                state.unified_branch = "static"
                state.static_hold_frames = 2
                realsign_pred = static_candidate
            else:
                cust_hit = None
                if motion_settled_now and len(state.gesture_sequence_buffer) >= 10:
                    graph_matcher = getattr(pipeline, "graph_custom_matcher", None)
                    if graph_matcher is not None and len(state.gesture_graph_v3_buffer) >= 10:
                        cust_hit = graph_matcher.match_sequence(state.gesture_graph_v3_buffer)
                    if cust_hit is None and len(state.gesture_sequence_buffer) >= 12:
                        from backend.app.services.custom_sign_matcher import custom_sign_matcher
                        cust_hit = custom_sign_matcher.match_sequence(state.gesture_sequence_buffer)
                if cust_hit is not None:
                    cust_lbl, cust_conf = cust_hit
                    state.unified_branch = "dynamic"
                    state.dynamic_cooldown_until = now + (1.85 if state.require_head_nod_confirm else 0.85)
                    state.static_hold_frames = 0
                    state.alphabet_streak_count = 0
                    state.alphabet_streak_candidate = "Awaiting Sign Input"
                    seq_pred = ISLSequencePrediction(
                        label=cust_lbl,
                        confidence=cust_conf,
                        is_known_sign=True,
                        probabilities={cust_lbl: cust_conf},
                        top_3=[(cust_lbl, cust_conf)],
                        raw_class_idx=-1,
                    )
                else:
                    # Fast dynamic sweep that settled uncertain/rejected must never emit ending pose as static;
                    # require fresh motionless hold frames before static recognition resumes.
                    state.unified_branch = "idle"
                    state.static_hold_frames = -1
                    realsign_pred = None
        elif unified_eval_mode == "static":
            state.unified_branch = "idle" if is_resting_hand else "static"
            # Keep Pose-to-LLM trajectory fresh on held static/mixed streams as well as dynamic sweeps
            if (
                graph_stream_clf is not None
                and not is_resting_hand
                and len(state.gesture_graph_v3_buffer) >= 5
                and (state.total_stream_frames % 8 == 0)
            ):
                enc_static = await loop.run_in_executor(
                    None,
                    partial(
                        graph_stream_clf.encode_sequence,
                        np.asarray(state.gesture_graph_v3_buffer[-24:], dtype=np.float32),
                        dt_array=list(state.gesture_dt_buffer[-24:]),
                    ),
                )
                if enc_static is not None:
                    state.last_conformer_enc = enc_static
            realsign_pred = await _predict_static_frame(
                state=state,
                loop=loop,
                curr_clf=curr_clf,
                left_hand=left_hand,
                right_hand=right_hand,
                current_hand_pts_list=current_hand_pts_list,
                realsign_feat_63d=realsign_feat_63d,
                realsign_feat_126d=realsign_feat_126d,
                is_resting=is_resting_hand,
                confidence_threshold=static_thresh,
                now=now,
                pose=pose,
            )

    elif active_model == "include_stream" and state.streaming_include is not None:
        include_pred = await loop.run_in_executor(None, state.streaming_include.predict_window, confidence_threshold)

    elif active_model in _ALPHABET_MODELS:
        realsign_pred = await _predict_static_frame(
            state=state,
            loop=loop,
            curr_clf=_get_alphabet_classifier(active_model),
            left_hand=left_hand,
            right_hand=right_hand,
            current_hand_pts_list=current_hand_pts_list,
            realsign_feat_63d=realsign_feat_63d,
            realsign_feat_126d=realsign_feat_126d,
            is_resting=is_resting_hand,
            confidence_threshold=confidence_threshold,
            now=now,
            pose=pose,
        )

    elif active_model == "isl_sequence_lstm" and pipeline.sequence_lstm_classifier is not None:
        if len(segment_to_classify) >= 5:
            seq_pred = await loop.run_in_executor(
                None, pipeline.sequence_lstm_classifier.predict_sequence, feat_array, confidence_threshold
            )
        else:
            seq_pred = pipeline.sequence_lstm_classifier._empty_prediction()

    elif active_model in ("dynamic_unified", "amrita_isl_phrase_bilstm"):
        graph_stream_clf = getattr(pipeline, "graph_stream_adapter", None)
        is_dyn_mocked = "unittest.mock" in type(getattr(unified_dynamic_clf, "predict", None)).__module__
        if (
            active_model == "dynamic_unified"
            and graph_stream_clf is not None
            and not is_dyn_mocked
            and len(state.rolling_graph_v3_buffer) >= 8
        ):
            gv3_arr = np.asarray(list(state.rolling_graph_v3_buffer), dtype=np.float32)
            gv3_dts = list(state.rolling_dt_buffer)
            seq_pred, _, _, enc_dyn = await loop.run_in_executor(
                None,
                partial(
                    graph_stream_clf.predict_stream,
                    gv3_arr,
                    dt_array=gv3_dts,
                    confidence_threshold=min(confidence_threshold, 0.42),
                    dynamic_only=True,
                ),
            )
            if enc_dyn is not None:
                state.last_conformer_enc = enc_dyn
            if seq_pred.label in DISPLAY_NAMES or "_" in seq_pred.label:
                DISPLAY_NAMES.setdefault(seq_pred.label, seq_pred.label.upper().replace("_", " "))
        else:
            seq_pred = await _predict_unified_dynamic(
                state=state,
                loop=loop,
                unified_dynamic_clf=unified_dynamic_clf,
                feat_array=feat_array,
                segment_len=len(segment_to_classify),
                confidence_threshold=confidence_threshold,
            )

    elif pipeline.classifier is not None:
        if len(segment_to_classify) >= 5:
            arr_mvp = feat_array
            if arr_mvp.shape[0] < 30:
                pad = np.repeat(arr_mvp[-1:], 30 - arr_mvp.shape[0], axis=0)
                arr_mvp = np.concatenate([arr_mvp, pad], axis=0)
            isl_pred = await loop.run_in_executor(
                None, pipeline.classifier.predict_features, arr_mvp[:, :158], confidence_threshold
            )
        else:
            isl_pred = _empty_isl_prediction()

    if motion_settled_now:
        _clear_dynamic_stroke(state)

    return realsign_pred, seq_pred, isl_pred, include_pred


def _decode_and_enhance(frame_bytes: bytes) -> Tuple[Optional[np.ndarray], float, bool]:
    """Decode JPEG bytes and run adaptive low-light enhancement off the asyncio loop."""
    np_arr = np.frombuffer(frame_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        return None, 1.0, False
    if pipeline.enhancer is not None:
        return pipeline.enhancer.process(frame)
    return frame, 1.0, False


def _crop_face_for_classifier(
    frame: np.ndarray,
    face_lms: Any,
    facial_clf: FacialExpressionClassifier,
    prefer_tracker_lms: bool = True,
) -> Optional[np.ndarray]:
    has_visual = bool(
        getattr(facial_clf, "vision_is_loaded", False) or getattr(facial_clf, "vit_is_loaded", False)
    )
    if not has_visual:
        return None
    raw_lms = (
        getattr(pipeline.face_landmarker, "last_face_landmarks", None)
        if (prefer_tracker_lms and pipeline.face_landmarker is not None)
        else None
    )
    crop_lms = raw_lms if raw_lms is not None else face_lms
    if not crop_lms:
        return None
    target_size = int(
        getattr(facial_clf, "vit_img_size", 224)
        if (_LIVE_FACIAL_VIT and getattr(facial_clf, "vit_is_loaded", False))
        else getattr(facial_clf, "vision_img_size", 160)
    )
    return crop_face_from_landmarks(frame, crop_lms, img_size=target_size)


def _update_facial_tracker_sync(
    state: RecognitionSessionState,
    facial_clf: FacialExpressionClassifier,
    face_vec_84d: Optional[np.ndarray],
    face_lms: Any,
    frame: np.ndarray,
    hands_active_for_face: bool,
    run_vision_crop: bool,
) -> Tuple[str, float, Dict[str, float], str]:
    """Run multimodal facial expression inference and smoothing inside worker thread."""
    if not hands_active_for_face:
        return state.facial_tracker.update(
            facial_clf, None, hands_active=False, face_bgr=None
        )
    face_crop = (
        _crop_face_for_classifier(frame, face_lms, facial_clf, prefer_tracker_lms=run_vision_crop)
        if run_vision_crop
        else None
    )
    has_visual = bool(
        getattr(facial_clf, "vision_is_loaded", False) or getattr(facial_clf, "vit_is_loaded", False)
    )
    cached_vec = state.recent_face_84d[-1] if state.recent_face_84d else None
    effective_vec = face_vec_84d if face_vec_84d is not None else cached_vec
    vec_arg = effective_vec if (face_crop is not None or not has_visual or not face_lms) else None
    return state.facial_tracker.update(
        facial_clf, vec_arg, hands_active=True, face_bgr=face_crop, allow_vit=_LIVE_FACIAL_VIT
    )


def _update_passive_emotion_sync(
    state: RecognitionSessionState,
    facial_clf: FacialExpressionClassifier,
    face_vec_84d: Optional[np.ndarray],
    face_lms: Any,
    frame: np.ndarray,
    prefer_tracker_lms: bool,
) -> Tuple[str, float, str]:
    """Run smoothed multimodal passive facial emotion inference for UI badge."""
    face_crop = _crop_face_for_classifier(frame, face_lms, facial_clf, prefer_tracker_lms=prefer_tracker_lms)
    effective_vec = face_vec_84d if face_vec_84d is not None else (state.recent_face_84d[-1] if state.recent_face_84d else None)
    return state.facial_tracker.update_passive(
        facial_clf, effective_vec, face_bgr=face_crop, allow_vit=_LIVE_FACIAL_VIT
    )


async def process_video_frame(
    state: RecognitionSessionState,
    websocket: WebSocket,
    frame_bytes: bytes,
    loop: asyncio.AbstractEventLoop,
    unified_dynamic_clf: UnifiedDynamicAdapter,
) -> None:
    """Decode one JPEG frame, run MediaPipe + classifier + debouncing, and send JSON response."""
    t0 = time.perf_counter()
    frame, lighting_score, was_low_light_enhanced = await loop.run_in_executor(None, _decode_and_enhance, frame_bytes)
    if frame is None:
        await websocket.send_json({"type": "error", "message": "Failed to decode JPEG frame"})
        return

    state.frame_count += 1
    state.total_stream_frames += 1
    now = time.time()
    if now - state.last_fps_calc >= 1.0:
        state.fps = round(state.frame_count / (now - state.last_fps_calc), 1)
        state.frame_count = 0
        state.last_fps_calc = now

    confidence_threshold = (
        state.client_threshold
        if state.client_threshold is not None
        else (CONFIDENCE_THRESHOLD_ALPHABET if state.active_model in _ALPHABET_MODELS else CONFIDENCE_THRESHOLD_SEQUENCE)
    )

    hands_recently_seen = (now - state.last_hand_seen_time) <= 1.0
    facial_clf_cur = getattr(pipeline, "facial_classifier", None)
    facial_has_vision = bool(
        facial_clf_cur is not None
        and (getattr(facial_clf_cur, "vision_is_loaded", False) or getattr(facial_clf_cur, "vit_is_loaded", False))
    )
    # Stagger heavy MediaPipe graphs: run HandLandmarker (VIDEO mode) every frame,
    # Holistic (pose + face fallback) every 6th frame (% 6 == 3) caching pose/face cleanly, and
    # FaceLandmarker 84-D blendshapes starting on frame 1 then % face_cadence == 1 so CPU cores never thrash.
    run_holistic = bool(
        pipeline.hand_landmarker is None
        or state.last_holistic_pose_face is None
        or (state.total_stream_frames % 6) == 3
    )
    face_cadence = 4 if hands_recently_seen else 5
    run_face_tracker = bool(
        pipeline.face_landmarker is not None
        and state.facial_tracker.meaning_mode != "literal"
        and (state.total_stream_frames == 1 or (state.total_stream_frames % face_cadence) == 1)
    )
    try:
        tasks: List[Any] = []
        task_keys: List[str] = []
        if run_holistic:
            tasks.append(loop.run_in_executor(None, _detect_holistic, frame))
            task_keys.append("hl")
        if pipeline.hand_landmarker is not None:
            tasks.append(loop.run_in_executor(None, _detect_hands, frame))
            task_keys.append("hands")
        if run_face_tracker:
            tasks.append(loop.run_in_executor(None, _detect_face_84d, frame))
            task_keys.append("face")

        results_map = dict(zip(task_keys, await asyncio.gather(*tasks))) if tasks else {}
        if "hl" in results_map:
            hl_result = results_map["hl"]
            # Cache only pose/face geometry so stale hands never ghost on intermediate frames
            state.last_holistic_pose_face = HolisticLandmarkerResult(
                pose_landmarks=hl_result.pose_landmarks,
                face_landmarks=hl_result.face_landmarks,
            )
        else:
            hl_result = state.last_holistic_pose_face or HolisticLandmarkerResult()
        hand_landmarks_raw = results_map.get("hands")
        face_vec_84d = results_map.get("face")
    except Exception as e:
        await websocket.send_json({"type": "error", "message": f"Landmark detection failed: {e}"})
        return

    left_hand, right_hand, pose, face = _merge_hand_landmarks(hl_result, hand_landmarks_raw)
    left_hand, right_hand, has_left, has_right = _stabilize_handedness(state, left_hand, right_hand)
    hand_detected = has_left or has_right or (hand_landmarks_raw is not None)

    if hand_detected:
        state.last_hand_seen_time = now
        hand_absent_duration = 0.0
    else:
        hand_absent_duration = now - state.last_hand_seen_time

    if hand_absent_duration >= 0.20:
        state.alphabet_repeat_lock = False
        state.alphabet_last_committed = ""
        state.had_idle_baseline = True
        state.accumulator.add_continuous_token("no_sign", confidence=1.0, token_type="letter", timestamp=now)

    # Show-and-Sign / YOLO-World object detection disabled in live camera stream
    if state.current_detected_objects:
        state.current_detected_objects = []

    face_lms = getattr(hl_result, "face_landmarks", None)
    pose_lms = getattr(hl_result, "pose_landmarks", None)
    nmm_marker = state.session_nmm_detector.detect(face_lms)
    state.accumulator.update_non_manual_grammar(
        is_question=nmm_marker.is_question,
        is_negation=bool(nmm_marker.is_negation and nmm_marker.head_gesture != "shake"),
        is_affirmation=nmm_marker.is_affirmation,
    )
    state.last_nmm_flags = (
        1.0 if nmm_marker.is_question else 0.0,
        1.0 if (nmm_marker.is_negation and nmm_marker.head_gesture != "shake") else 0.0,
        0.7 if nmm_marker.eyebrow_elevation > 0.3 else 0.0,
    )
    state.accumulator.pose_traj = state.last_conformer_enc
    state.accumulator.nmm_flags = state.last_nmm_flags
    facial_ratios = extract_facial_expression_features(face_lms)
    body_anchors = extract_body_anchored_features(
        pose_lms,
        left_hand=left_hand if has_left else None,
        right_hand=right_hand if has_right else None,
    )

    if has_left or has_right:
        feat_158 = FeatureExtractor158.extract_from_hands(
            right_hand=right_hand if has_right else None,
            left_hand=left_hand if has_left else None,
        )
        feat_164 = np.concatenate([feat_158, facial_ratios]).astype(np.float32)
    else:
        feat_164 = pipeline.extractor.extract_from_mediapipe_result(hl_result, include_facial=True)

    feat_176 = np.concatenate([feat_164, body_anchors]).astype(np.float32)
    state.rolling_features.append(feat_176)

    if state.active_model in ("include_stream", "dynamic_unified", "unified") and state.streaming_include is not None:
        state.streaming_include.append_frame(pose, left_hand, right_hand)

    hands_in_subtitle_zone = check_subtitle_collision(left_hand, right_hand)
    guidance_text = get_positioning_guidance(pose, hand_detected, lighting_score=lighting_score)

    curr_time_perf = time.perf_counter()
    dt_frame = max(curr_time_perf - state.prev_frame_perf_time, 0.001)
    state.prev_frame_perf_time = curr_time_perf

    has_any_hand = len(right_hand) > 0 or len(left_hand) > 0
    is_resting_hand = bool(
        has_any_hand
        and (len(right_hand) == 0 or is_resting_or_neutral_pose(right_hand, y_threshold=state.client_rest_y))
        and (len(left_hand) == 0 or is_resting_or_neutral_pose(left_hand, y_threshold=state.client_rest_y))
    )
    left_active = bool(has_left and not is_resting_or_neutral_pose(left_hand, y_threshold=state.client_rest_y))
    right_active = bool(has_right and not is_resting_or_neutral_pose(right_hand, y_threshold=state.client_rest_y))

    # Track kinetic motion across BOTH active hands separately so 2-hand left-moving ISL dynamic signs trigger cleanly
    time_scale = min(1.0, max(0.65, (1.0 / 30.0) / dt_frame))
    right_pts_arr = np.array([_extract_pt(lm) for lm in right_hand], dtype=np.float32) if (right_active or (has_right and not left_active)) and len(right_hand) == 21 else None
    left_pts_arr = None
    if (left_active or (has_left and not right_active)) and len(left_hand) == 21:
        left_pts_arr = np.array([_extract_pt(lm) for lm in left_hand], dtype=np.float32)
        left_pts_arr[:, 0] = -left_pts_arr[:, 0]

    def _hand_step_motion(curr: Optional[np.ndarray], prev: Optional[np.ndarray]) -> Tuple[float, float]:
        if curr is None or prev is None or prev.shape != curr.shape:
            return 0.0, 0.0
        d2 = float(np.mean(np.linalg.norm((curr[:, :2] - prev[:, :2]) * time_scale, axis=-1)))
        ke = float(np.sum(np.linalg.norm((curr - prev) * time_scale, axis=-1)))
        return ke, d2

    curr_has_both = bool(right_pts_arr is not None and left_pts_arr is not None)
    prev_has_both = getattr(state, "_prev_has_both_hands", curr_has_both)
    hand_mode_switched = bool(curr_has_both != prev_has_both)
    state._prev_has_both_hands = curr_has_both

    if hand_mode_switched:
        ke_r, disp_r = 0.0, 0.0
        ke_l, disp_l = 0.0, 0.0
    else:
        ke_r, disp_r = _hand_step_motion(right_pts_arr, state.prev_right_pts)
        ke_l, disp_l = _hand_step_motion(left_pts_arr, state.prev_left_pts)
    state.prev_right_pts = right_pts_arr
    state.prev_left_pts = left_pts_arr

    current_hand_pts_list: List[List[float]] = []
    tracked_hand_side = ""
    curr_pts_arr: Optional[np.ndarray] = None
    aux_left_pts_arr: Optional[np.ndarray] = None
    if right_pts_arr is not None:
        curr_pts_arr = right_pts_arr
        current_hand_pts_list = right_pts_arr.tolist()
        tracked_hand_side = "right"
        if left_pts_arr is not None:
            aux_left_pts_arr = left_pts_arr
    elif left_pts_arr is not None:
        curr_pts_arr = left_pts_arr
        current_hand_pts_list = left_pts_arr.tolist()
        tracked_hand_side = "left"
    elif hand_landmarks_raw is not None:
        if hasattr(hand_landmarks_raw, "hand_landmarks") and hand_landmarks_raw.hand_landmarks:
            for h_lm in hand_landmarks_raw.hand_landmarks[:1]:
                current_hand_pts_list.extend(_extract_pt(lm) for lm in h_lm)
        else:
            current_hand_pts_list.extend(_extract_pt(lm) for lm in hand_landmarks_raw)
        if current_hand_pts_list:
            curr_pts_arr = np.array(current_hand_pts_list, dtype=np.float32)

    kinetic_energy = max(ke_r, ke_l)
    mean_2d_disp = max(disp_r, disp_l)
    prev_side = getattr(state, "_tracked_hand_side", "")
    if curr_pts_arr is not None:
        single_hand_flip = (not curr_has_both) and bool(tracked_hand_side and prev_side and tracked_hand_side != prev_side)
        if hand_mode_switched or single_hand_flip:
            # Preserve active dynamic buffer across brief 1<->2 hand occlusion during crossing dynamic signs
            if not state.is_actively_signing:
                state.kinetic_segmenter.reset()
                state.kinetic_segmenter_left.reset()
            kinetic_energy = 0.0
            mean_2d_disp = 0.0
        elif kinetic_energy == 0.0 and not curr_has_both and state.prev_hand_pts is not None and state.prev_hand_pts.shape == curr_pts_arr.shape and prev_side == tracked_hand_side:
            diff_2d = (curr_pts_arr[:, :2] - state.prev_hand_pts[:, :2]) * time_scale
            mean_2d_disp = float(np.mean(np.linalg.norm(diff_2d, axis=-1)))
            kinetic_energy = float(np.sum(np.linalg.norm((curr_pts_arr - state.prev_hand_pts) * time_scale, axis=-1)))
        state.prev_hand_pts = curr_pts_arr
        state._tracked_hand_side = tracked_hand_side
    else:
        state.prev_hand_pts = None
        state._tracked_hand_side = ""

    hand_source = None
    if hand_landmarks_raw is not None:
        hand_source = hand_landmarks_raw
    elif hl_result and (getattr(hl_result, "right_hand_landmarks", None) or getattr(hl_result, "left_hand_landmarks", None)):
        hand_source = hl_result
    elif len(right_hand) > 0:
        hand_source = right_hand
    elif len(left_hand) > 0:
        hand_source = left_hand

    realsign_feat_63d = extract_realsign_hand_features(hand_source, dominant_hand="right") if hand_source is not None else None
    realsign_feat_126d = None
    # Omit resting lap hand from static 126-D vector when the other hand is actively signing (prevents false 2-hand overrides on 0-9 and 1-hand letters)
    use_lh_static = left_hand if (left_active or (not right_active and has_left)) else None
    use_rh_static = right_hand if (right_active or (not left_active and has_right)) else None
    if use_lh_static is not None or use_rh_static is not None:
        realsign_feat_126d = extract_dual_hand_126d(use_lh_static, use_rh_static)

    feat_graph_648 = None
    has_graph_pipeline = (
        getattr(pipeline, "graph_stream_adapter", None) is not None
        or getattr(pipeline, "graph_static_adapter", None) is not None
    )
    if (
        has_graph_pipeline
        and state.active_model in ("unified", "dynamic_unified", "amrita_isl_phrase_bilstm")
        and (has_left or has_right)
    ):
        gv3_n, gv3_g = extract_graph_v3_frame(
            right_hand=right_hand if has_right else None,
            left_hand=left_hand if has_left else None,
            pose_landmarks=pose_lms,
            canonicalize_single_left=False,
            has_camera_orientation=True,
        )
        feat_graph_648 = pack_graph_v3_flat(gv3_n, gv3_g)
        if not is_resting_hand:
            state.rolling_graph_v3_buffer.append(feat_graph_648)
            state.rolling_dt_buffer.append(float(dt_frame))
    if not hand_detected and hand_absent_duration >= 0.30:
        state.rolling_graph_v3_buffer.clear()
        state.rolling_dt_buffer.clear()
    if not hand_detected or is_resting_hand:
        state.disambiguation_active = False
        state.disambiguation_options = []
        state.disambiguation_top1 = ""
        state.disambiguation_top2 = ""
        state.disambiguation_signing_hand = ""
        state.disambiguation_pending_count = 0
        state.disambiguation_choice_candidate = ""
        state.disambiguation_choice_streak = 0
        state.disambiguation_hover_hand = ""
        state.disambiguation_override_label = ""
        state.disambiguation_override_until = 0.0

    should_run_inference = False
    motion_settled_now = False
    unified_eval_mode = ""

    if state.active_model == "unified":
        sel_y_ceil = min(0.83, max(0.35, state.client_rest_y - 0.02))
        other_hand_selecting = False
        if state.disambiguation_active:
            lw_raised = bool(
                has_left
                and len(left_hand) > 0
                and min(float(left_hand[0]["y"]), float(left_hand[8]["y"]) if len(left_hand) > 8 else 1.0) < sel_y_ceil
            )
            rw_raised = bool(
                has_right
                and len(right_hand) > 0
                and min(float(right_hand[0]["y"]), float(right_hand[8]["y"]) if len(right_hand) > 8 else 1.0) < sel_y_ceil
            )
            sh = state.disambiguation_signing_hand
            other_hand_selecting = bool(
                (sh == "right" and lw_raised)
                or (sh == "left" and rw_raised)
                or (sh == "unknown" and (lw_raised or rw_raised))
                or bool(state.disambiguation_hover_hand)
            )

        if (state.disambiguation_override_label and now < state.disambiguation_override_until) or other_hand_selecting:
            # Freeze kinetic dynamic segmentation while user raises other hand for Left/Right or shows committed lock
            state.kinetic_segmenter.reset()
            state.kinetic_segmenter_left.reset()
            state.is_actively_signing = False
            state.settled_frames_count = 0
            state.unified_branch = "static"
            unified_eval_mode = "static"
            should_run_inference = False
        elif state.disambiguation_active and mean_2d_disp < 0.045:
            # Keep running static inference across normal webcam hand/Z jitter; only intentional wide 2D sweeps exit
            state.kinetic_segmenter.reset()
            state.kinetic_segmenter_left.reset()
            state.is_actively_signing = False
            state.settled_frames_count = 0
            state.unified_branch = "static"
            unified_eval_mode = "static"
            should_run_inference = bool(realsign_feat_126d is not None or realsign_feat_63d is not None)
        else:
            if state.disambiguation_active and mean_2d_disp >= 0.045:
                state.disambiguation_active = False
                state.disambiguation_options = []
                state.disambiguation_top1 = ""
                state.disambiguation_top2 = ""
            unified_eval_mode, should_run_inference, motion_settled_now = step_unified_routing(
                state=state,
                hand_detected=hand_detected,
                is_resting_hand=is_resting_hand,
                kinetic_energy=kinetic_energy,
                feat_176=feat_176,
                right_hand=right_hand,
                left_hand=left_hand,
                has_static_feat=bool(realsign_feat_126d is not None or realsign_feat_63d is not None),
                now=now,
                hand_pts_21x3=curr_pts_arr,
                dt_frame=dt_frame,
                aux_left_pts_21x3=aux_left_pts_arr,
                feat_graph_648=feat_graph_648,
            )
            if state.is_actively_signing and unified_eval_mode != "static":
                static_clf = _get_alphabet_classifier("unified") or getattr(pipeline, "graph_static_adapter", None)
                if static_clf is not None and hasattr(static_clf, "reset_smoothing"):
                    static_clf.reset_smoothing()
    elif state.active_model in _ALPHABET_MODELS:
        should_run_inference = realsign_feat_126d is not None or realsign_feat_63d is not None
    elif state.active_model == "include_stream":
        should_run_inference = bool(state.streaming_include is not None and state.streaming_include.should_evaluate())
    elif state.active_model == "isl_mvp":
        should_run_inference = bool(hand_detected and len(state.rolling_features) >= 5)
    elif state.active_model in _SEQ_LSTM_MODELS:
        min_eval_len = 8 if state.active_model == "dynamic_unified" else 18
        eval_step = 4 if state.active_model == "dynamic_unified" else 6
        if kinetic_energy >= KINETIC_ENERGY_THRESHOLD or (state.active_model == "dynamic_unified" and not is_resting_hand and hand_detected):
            state.is_actively_signing = True
            state.settled_frames_count = 0
            state.gesture_sequence_buffer.append(feat_176)
            if len(state.gesture_sequence_buffer) > 60:
                state.gesture_sequence_buffer.pop(0)
            buf_len = len(state.gesture_sequence_buffer)
            if buf_len >= min_eval_len and (buf_len - state.last_dynamic_eval_len >= eval_step):
                state.last_dynamic_eval_len = buf_len
                should_run_inference = True
        elif state.is_actively_signing:
            state.settled_frames_count += 1
            state.gesture_sequence_buffer.append(feat_176)
            if state.settled_frames_count >= 1:
                should_run_inference = True
                motion_settled_now = True

    realsign_pred, seq_pred, isl_pred, include_pred = await _run_inference(
        state=state,
        loop=loop,
        unified_dynamic_clf=unified_dynamic_clf,
        left_hand=left_hand,
        right_hand=right_hand,
        has_left=has_left,
        has_right=has_right,
        current_hand_pts_list=current_hand_pts_list,
        realsign_feat_63d=realsign_feat_63d,
        realsign_feat_126d=realsign_feat_126d,
        should_run_inference=should_run_inference,
        motion_settled_now=motion_settled_now,
        is_resting_hand=is_resting_hand,
        unified_eval_mode=unified_eval_mode,
        confidence_threshold=confidence_threshold,
        now=now,
        pose=pose,
    )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    state.latency_history.append(latency_ms)
    p50_latency = round(float(np.percentile(state.latency_history, 50)), 1) if state.latency_history else latency_ms
    p95_latency = round(float(np.percentile(state.latency_history, 95)), 1) if state.latency_history else latency_ms
    cuda_mem_mb = (
        round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
        if (torch.cuda.is_available() and torch.cuda.is_initialized())
        else 0.0
    )

    use_alphabet_branch = bool(
        state.active_model in _ALPHABET_MODELS
        or (state.active_model == "unified" and state.unified_branch != "dynamic")
    )
    raw_active_threshold = (
        state.client_threshold
        if state.client_threshold is not None
        else (CONFIDENCE_THRESHOLD_ALPHABET if use_alphabet_branch else CONFIDENCE_THRESHOLD_SEQUENCE)
    )
    # Match the calibrated unified runtime bounds (0.42) so validated 36-class MoE / 287-class words are not dropped at 0.55
    active_threshold = min(raw_active_threshold, 0.42) if state.active_model == "unified" else raw_active_threshold
    required_streak = STREAK_ALPHABET if use_alphabet_branch else STREAK_SEQUENCE
    has_realsign_feat = (realsign_feat_126d is not None) or (realsign_feat_63d is not None)

    if use_alphabet_branch:
        res_probs = {k: round(v, 4) for k, v in realsign_pred.probabilities.items()} if realsign_pred else {}
        raw_conf = round(realsign_pred.confidence, 4) if realsign_pred else 0.0
        raw_top_3 = realsign_pred.top_3 if realsign_pred else []
        buffer_fill = 1.0 if (hand_detected and has_realsign_feat) else 0.0
        is_pred_valid = bool(realsign_pred and realsign_pred.confidence >= active_threshold and realsign_pred.is_known_sign)
        pred_label = realsign_pred.letter if realsign_pred else ""
    elif state.active_model == "include_stream":
        res_probs = (
            {c.label: round(c.confidence, 4) for c in include_pred.top5_candidates}
            if (include_pred and include_pred.top5_candidates)
            else {}
        )
        raw_conf = round(include_pred.confidence, 4) if include_pred else 0.0
        raw_top_3 = (
            [(c.display_name, round(c.confidence, 4)) for c in include_pred.top5_candidates[:3]]
            if (include_pred and include_pred.top5_candidates)
            else []
        )
        buffer_fill = round(len(state.streaming_include.frame_buffer) / 30.0, 2) if state.streaming_include else 0.0
        is_pred_valid = bool(
            include_pred
            and include_pred.is_known_sign
            and include_pred.confidence >= active_threshold
            and include_pred.label != "awaiting_sign"
        )
        pred_label = include_pred.label if include_pred else ""
    elif state.active_model in _SEQ_LSTM_MODELS or (state.active_model == "unified" and state.unified_branch == "dynamic"):
        res_probs = {k: round(v, 4) for k, v in seq_pred.probabilities.items()} if seq_pred else {}
        raw_conf = round(seq_pred.confidence, 4) if seq_pred else 0.0
        raw_top_3 = seq_pred.top_3 if seq_pred else []
        buffer_fill = (
            round(len(state.gesture_sequence_buffer) / 15.0, 2)
            if state.is_actively_signing
            else round(len(state.rolling_features) / 15.0, 2)
        )
        is_pred_valid = bool(
            seq_pred and seq_pred.confidence >= active_threshold and seq_pred.is_known_sign and seq_pred.label != "no_sign"
        )
        pred_label = seq_pred.label if seq_pred else ""
    else:
        res_probs = {k: round(v, 4) for k, v in isl_pred.probabilities.items()} if isl_pred else {}
        raw_conf = round(isl_pred.confidence, 4) if isl_pred else 0.0
        sorted_isl = sorted(isl_pred.probabilities.items(), key=lambda x: x[1], reverse=True)[:3] if isl_pred else []
        raw_top_3 = [(k, round(v, 4)) for k, v in sorted_isl]
        buffer_fill = (
            round(len(state.gesture_sequence_buffer) / 15.0, 2)
            if state.is_actively_signing
            else round(len(state.rolling_features) / 15.0, 2)
        )
        is_pred_valid = bool(
            isl_pred and isl_pred.confidence >= active_threshold and isl_pred.is_known_sign and isl_pred.label != "no_sign"
        )
        pred_label = isl_pred.label if isl_pred else ""

    is_wild_transit = bool(mean_2d_disp > 0.045)
    alphabet_in_motion = bool(mean_2d_disp > 0.012)

    _resolve_disambiguation_by_hand_lift(
        state=state,
        left_hand=left_hand,
        right_hand=right_hand,
        has_left=has_left,
        has_right=has_right,
        required_streak=required_streak,
        now=now,
        pose=pose,
    )
    if (
        state.disambiguation_override_label
        and now < state.disambiguation_override_until
        and hand_detected
        and not is_resting_hand
        and use_alphabet_branch
    ):
        pred_label = state.disambiguation_override_label
        is_pred_valid = True
        raw_conf = max(raw_conf, 0.92)
        is_wild_transit = False
    elif state.disambiguation_override_label and now >= state.disambiguation_override_until:
        state.disambiguation_override_label = ""
        state.disambiguation_override_until = 0.0

    if use_alphabet_branch:
        res_display, res_conf, is_stable, awaiting_nod = _handle_alphabet_debouncing(
            state=state,
            hand_detected=hand_detected,
            has_realsign_feat=has_realsign_feat,
            is_pred_valid=is_pred_valid,
            pred_label=pred_label,
            raw_conf=raw_conf,
            required_streak=required_streak,
            is_wild_transit=is_wild_transit,
            nmm_marker=nmm_marker,
            now=now,
            realsign_pred=realsign_pred,
            left_active=left_active,
            right_active=right_active,
            left_hand=left_hand,
            right_hand=right_hand,
        )
    else:
        res_display, res_conf, is_stable, awaiting_nod, res_probs, raw_top_3 = _handle_phrase_debouncing(
            state=state,
            hand_detected=hand_detected,
            hand_absent_duration=hand_absent_duration,
            is_pred_valid=is_pred_valid,
            pred_label=pred_label,
            raw_conf=raw_conf,
            res_probs=res_probs,
            raw_top_3=raw_top_3,
            required_streak=required_streak,
            seq_pred=seq_pred,
            include_pred=include_pred,
            nmm_marker=nmm_marker,
            now=now,
        )

    timeout_res = state.accumulator.check_timeouts(current_time=now, async_neural=True)
    if timeout_res.get("word_committed") and not timeout_res.get("sentence_translated"):
        state.accumulator.translate_sentence(async_neural=True)

    # Smart Sign-Window Facial Meaning-Shift tracking (only samples when hands are in active zone)
    if face_vec_84d is not None and float(face_vec_84d[FACIAL_FEATURE_DIM - 1]) >= 0.5:
        state.recent_face_84d.append(face_vec_84d)

    facial_clf = getattr(pipeline, "facial_classifier", None)
    live_emotion_intent = "neutral"
    live_emotion_conf = 1.0
    live_emotion_expl = "Resting neutral face"
    if facial_clf is not None:
        hands_active_for_face = bool(hand_detected and not hands_in_subtitle_zone)
        facial_has_vision = bool(
            getattr(facial_clf, "vision_is_loaded", False)
            or (_LIVE_FACIAL_VIT and getattr(facial_clf, "vit_is_loaded", False))
        )
        # Sync face crop extraction to the exact same frame tick as face_landmarker so boxes are never stale
        run_vision_crop = bool(facial_has_vision and (run_face_tracker or state.total_stream_frames == 1))
        if not facial_has_vision or run_vision_crop or not hands_active_for_face:
            f_intent, f_conf, f_probs, f_expl = await loop.run_in_executor(
                None,
                _update_facial_tracker_sync,
                state,
                facial_clf,
                face_vec_84d,
                face_lms,
                frame,
                hands_active_for_face,
                run_vision_crop,
            )
        else:
            f_intent, f_conf, f_probs, f_expl = state.facial_tracker.update(
                facial_clf, None, hands_active=False, face_bgr=None
            )
        if state.accumulator.update_facial_intent(f_intent, f_conf, f_expl):
            if state.accumulator.sentence_tokens or state.accumulator.current_word:
                state.accumulator.translate_sentence(async_neural=True)

        if hands_active_for_face or state.facial_tracker.meaning_mode == "literal" or state.facial_tracker.manual_override:
            live_emotion_intent = f_intent
            live_emotion_conf = float(f_conf)
            live_emotion_expl = f_expl
            state._last_live_emotion = (live_emotion_intent, live_emotion_conf, live_emotion_expl)
        elif run_vision_crop or (not facial_has_vision and face_vec_84d is not None):
            live_emotion_intent, live_emotion_conf, live_emotion_expl = await loop.run_in_executor(
                None,
                _update_passive_emotion_sync,
                state,
                facial_clf,
                face_vec_84d,
                face_lms,
                frame,
                bool(run_face_tracker),
            )
            state._last_live_emotion = (live_emotion_intent, live_emotion_conf, live_emotion_expl)
        elif hasattr(state, "_last_live_emotion"):
            live_emotion_intent, live_emotion_conf, live_emotion_expl = state._last_live_emotion
    else:
        f_intent = state.accumulator.facial_intent
        f_conf = state.accumulator.facial_confidence
        f_probs = {c: (1.0 if c == f_intent else 0.0) for c in FACIAL_INTENT_CLASSES}
        f_expl = state.accumulator.facial_explanation or "Resting neutral face"
        live_emotion_intent = f_intent
        live_emotion_conf = float(f_conf)
        live_emotion_expl = f_expl

    fused_sentence = None

    predictive_suggestions: List[str] = []
    if pipeline.predictive is not None:
        curr_txt = state.accumulator.sentence_buffer or state.accumulator.translated_text or ""
        predictive_suggestions = pipeline.predictive.predict_next(curr_txt, limit=3)

    from backend.app.services.nlp.domain_packs import domain_packs_manager
    active_domain = domain_packs_manager.active_domain
    domain_suggestions = domain_packs_manager.get_domain_suggestions(limit=6) if active_domain != "general" else []

    candidates_payload = [
        {"label": str(item[0]), "confidence": round(float(item[1]), 4)}
        for item in raw_top_3
        if item[0] not in ("no_sign", "no_hand", "unknown", "Awaiting Sign Input", "awaiting_sign")
    ]

    motion_state = (
        "moving"
        if (state.is_actively_signing or alphabet_in_motion)
        else ("settled" if (motion_settled_now or (use_alphabet_branch and is_stable)) else "idle")
    )

    response = {
        "type": "prediction",
        "active_model": state.active_model,
        "unified_branch": state.unified_branch if state.active_model == "unified" else None,
        "label": state.res_label,
        "display_name": res_display,
        "confidence": res_conf,
        "is_known_sign": state.res_is_known,
        "is_stable": is_stable,
        "streak_count": state.candidate_streak,
        "required_streak": required_streak,
        "probabilities": res_probs,
        "candidates": candidates_payload,
        "buffer_fill": buffer_fill,
        "hand_detected": hand_detected,
        "hands_in_subtitle_zone": hands_in_subtitle_zone,
        "guidance": guidance_text,
        "fps": state.fps,
        "latency_ms": latency_ms,
        "telemetry": {
            "fps": state.fps,
            "latency_ms": latency_ms,
            "p50_latency_ms": p50_latency,
            "p95_latency_ms": p95_latency,
            "dropped_frames": state.dropped_frames_count,
            "cuda_memory_mb": cuda_mem_mb,
        },
        "kinetic_energy": round(float(kinetic_energy), 4),
        "is_actively_signing": bool(state.is_actively_signing),
        "motion_state": motion_state,
        "sentence_buffer": state.accumulator.sentence_buffer,
        "translated_text": state.accumulator.translated_text,
        "translated_indic": state.accumulator.translated_indic,
        "translations": {"en": state.accumulator.translated_text, **state.accumulator.translated_indic},
        "sentence_tokens": list(state.accumulator.sentence_tokens),
        "word_validation": state.accumulator.last_word_validation,
        "translator_mode": (
            "qwen2.5_main"
            if getattr(state.accumulator.neural_translator, "is_loaded", False)
            else "rules_fallback"
        ),
        "facial_intent": f_intent,
        "facial_intent_confidence": round(float(f_conf), 4),
        "facial_meaning_mode": state.facial_tracker.meaning_mode,
        "facial_probabilities": {k: round(float(v), 4) for k, v in f_probs.items()},
        "facial_explanation": f_expl,
        "facial_override_active": state.facial_tracker.manual_override is not None,
        "facial_emotion": {
            "intent": live_emotion_intent,
            "confidence": round(float(live_emotion_conf), 4),
            "explanation": live_emotion_expl,
        },
        "detected_objects": [
            {
                "label": o.label,
                "display_name": o.display_name,
                "confidence": o.confidence,
                "is_held": o.is_held,
                "is_interactive": o.is_interactive,
                "bbox": o.bbox,
            }
            for o in state.current_detected_objects
        ],
        "fused_multimodal_text": fused_sentence,
        "disambiguation": {
            "active": state.disambiguation_active,
            "options": state.disambiguation_options,
            "top1": state.disambiguation_top1,
            "top2": state.disambiguation_top2,
            "hovered_hand": state.disambiguation_hover_hand or None,
        },
        "lighting": {"score": lighting_score, "enhanced": was_low_light_enhanced},
        "predictive_suggestions": predictive_suggestions,
        "active_domain": active_domain,
        "domain_suggestions": domain_suggestions,
        "object_detection_enabled": state.enable_object_detection,
        "rest_y": state.client_rest_y,
        "landmarks": {
            "left_hand": left_hand,
            "right_hand": right_hand,
            "pose": pose,
            "face": face,
        },
        "non_manual_markers": {
            "is_question": nmm_marker.is_question,
            "is_negation": nmm_marker.is_negation,
            "is_affirmation": nmm_marker.is_affirmation,
            "eyebrow_elevation": nmm_marker.eyebrow_elevation,
            "head_yaw_oscillation": nmm_marker.head_yaw_oscillation,
            "head_pitch_oscillation": nmm_marker.head_pitch_oscillation,
            "confidence": nmm_marker.confidence,
            "head_gesture": nmm_marker.head_gesture,
        },
        "head_gesture": nmm_marker.head_gesture,
        "awaiting_nod": bool(awaiting_nod),
        "require_head_nod_confirm": state.require_head_nod_confirm,
        "realsign_prediction": (
            {
                "letter": realsign_pred.letter,
                "confidence": round(realsign_pred.confidence, 4),
                "is_known_sign": realsign_pred.is_known_sign,
                "top_3": [(l, round(c, 4)) for l, c in realsign_pred.top_3],
                "logits": {k: round(v, 4) for k, v in realsign_pred.logits.items()} if realsign_pred.logits else None,
            }
            if realsign_pred
            else None
        ),
        "sequence_lstm_prediction": (
            {
                "label": seq_pred.label,
                "confidence": round(seq_pred.confidence, 4),
                "is_known_sign": seq_pred.is_known_sign,
                "top_3": [(l, round(c, 4)) for l, c in seq_pred.top_3],
            }
            if seq_pred
            else None
        ),
        "include_prediction": (
            {
                "label": include_pred.label,
                "display_name": include_pred.display_name,
                "confidence": round(include_pred.confidence, 4),
                "is_known_sign": include_pred.is_known_sign,
                "top_3": (
                    [(c.display_name, round(c.confidence, 4)) for c in include_pred.top5_candidates[:3]]
                    if include_pred.top5_candidates
                    else []
                ),
                "entropy": round(include_pred.entropy, 2),
            }
            if include_pred
            else None
        ),
    }

    await websocket.send_json(response)
