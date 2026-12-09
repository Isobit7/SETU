"""
SETU — WebSocket shared constants, model-alias helpers, and session state container.
Extracted from recognize.py to keep WebSocket routing slim and eliminate duplicate reset/alias code.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.app.services.nlp import SentenceAccumulator
from backend.app.services.vision.kinetic_segmenter import KineticEnergySegmenter
from backend.app.services.vision.landmarks import HandednessTracker
from backend.app.services.vision.non_manual_markers import NonManualMarkerDetector
from models.adapters.facial_nmm import FacialMeaningTracker


DISPLAY_NAMES: Dict[str, str] = {
    "hello": "HELLO",
    "thank_you": "THANK YOU",
    "good_morning": "GOOD MORNING",
    "i": "I (ME)",
    "you": "YOU",
    "namaste": "NAMASTE",
    "no_sign": "Waiting for a sign...",
    "unknown": "UNKNOWN / UNCLEAR",
}

FACE_KEYPOINT_INDICES = [
    # Face oval
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
    # Lips outer & inner
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409,
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
    # Left eye
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
    # Right eye
    362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398,
    # Eyebrows
    70, 63, 105, 66, 107, 336, 296, 334, 293, 300,
    # Nose
    1, 2, 98, 327,
]

# Canonical model names accepted by the WebSocket
VALID_MODELS = frozenset({
    "unified",
    "realsign",
    "isl_numerals",
    "dynamic_unified",
    "isl_mvp",
    "isl_sequence_lstm",
    "include_stream",
    "amrita_isl_phrase_bilstm",
})

# Map of user-facing aliases -> canonical model name
_MODEL_ALIASES: Dict[str, str] = {
    "unified": "unified",
    "continuous": "unified",
    "auto": "unified",
    "unified_continuous": "unified",
    "static_dynamic": "unified",
    "include": "include_stream",
    "include_stream": "include_stream",
    "isl_mvp": "isl_mvp",
    "mvp": "isl_mvp",
    "isl_sequence_lstm": "isl_sequence_lstm",
    "sequence_lstm": "isl_sequence_lstm",
    "amrita": "amrita_isl_phrase_bilstm",
    "amrita_phrase": "amrita_isl_phrase_bilstm",
    "amrita_isl_phrase_bilstm": "amrita_isl_phrase_bilstm",
    "phrases_49": "amrita_isl_phrase_bilstm",
    "numerals": "isl_numerals",
    "isl_numerals": "isl_numerals",
    "digits": "isl_numerals",
    "dynamic_unified": "dynamic_unified",
    "isl_dynamic_unified_287": "dynamic_unified",
    "unified_dynamic": "dynamic_unified",
    "isl_dynamic_master_bilstm": "dynamic_unified",
    "dynamic_master": "dynamic_unified",
    "realsign": "realsign",
    "realsign_multisigner": "realsign",
    "realsign_alphabet": "realsign",
}


def normalize_model_name(raw: str, fallback: str = "unified") -> str:
    """Canonicalize a user-supplied model name to a valid internal name."""
    return _MODEL_ALIASES.get(raw.lower(), fallback)


def _make_kinetic_segmenter() -> KineticEnergySegmenter:
    return KineticEnergySegmenter(
        energy_threshold=0.0092,
        settle_window_frames=2,
        max_gesture_frames=45,
        min_gesture_frames=5,
        alpha_smooth=0.65,
    )


@dataclass
class RecognitionSessionState:
    """Mutable per-WebSocket recognition state shared across frame and control handlers."""

    active_model: str = "unified"
    streaming_include: Optional[Any] = None
    client_threshold: Optional[float] = None
    client_rest_y: float = 0.82

    # Rolling buffers & FPS counters
    rolling_features: deque = field(default_factory=lambda: deque(maxlen=15))
    rolling_graph_v3_buffer: deque = field(default_factory=lambda: deque(maxlen=24))
    rolling_dt_buffer: deque = field(default_factory=lambda: deque(maxlen=24))
    recent_face_84d: deque = field(default_factory=lambda: deque(maxlen=30))
    gesture_sequence_buffer: List[np.ndarray] = field(default_factory=list)
    gesture_graph_v3_buffer: List[np.ndarray] = field(default_factory=list)
    gesture_dt_buffer: List[float] = field(default_factory=list)
    gesture_hand_centers: List[Tuple[float, float]] = field(default_factory=list)
    gesture_left_centers: List[Tuple[float, float]] = field(default_factory=list)
    last_conformer_enc: Optional[np.ndarray] = None
    last_nmm_flags: Optional[Tuple[float, float, float]] = None
    last_holistic_pose_face: Optional[Any] = None
    frame_count: int = 0
    total_stream_frames: int = 0
    last_fps_calc: float = field(default_factory=time.time)
    fps: float = 0.0

    # Temporal debouncing & confidence hysteresis
    candidate_label: str = ""
    candidate_streak: int = 0
    last_committed_sign: str = ""
    last_committed_time: float = 0.0
    had_idle_baseline: bool = True

    # RealSign alphabet debouncer
    alphabet_streak_candidate: str = ""
    alphabet_streak_count: int = 0
    alphabet_last_committed: str = ""
    last_settled_candidate: str = ""
    last_settled_time: float = 0.0
    alphabet_nod_committed: bool = False
    alphabet_last_committed_time: float = 0.0
    alphabet_had_baseline: bool = True
    alphabet_repeat_lock: bool = False
    last_hand_seen_time: float = field(default_factory=time.time)

    # Word / phrase latching
    phrase_nod_committed: bool = False
    last_word_label: str = ""
    last_word_display: str = ""
    last_word_conf: float = 0.0
    last_word_is_known: bool = False
    last_word_probs: Dict[str, float] = field(default_factory=dict)
    last_word_top3: List[Tuple[str, float]] = field(default_factory=list)
    last_word_pred_time: float = 0.0
    last_settled_phrase: str = ""
    last_settled_phrase_time: float = 0.0

    # Kinetic segmentation & continuous static/dynamic routing
    prev_hand_pts: Optional[np.ndarray] = None
    prev_right_pts: Optional[np.ndarray] = None
    prev_left_pts: Optional[np.ndarray] = None
    prev_frame_perf_time: float = field(default_factory=time.perf_counter)
    is_actively_signing: bool = False
    settled_frames_count: int = 0
    peak_kinetic_energy: float = 0.0
    static_hold_frames: int = 0
    dynamic_cooldown_until: float = 0.0
    last_dynamic_eval_len: int = 0
    unified_branch: str = "idle"
    kinetic_segmenter: KineticEnergySegmenter = field(default_factory=_make_kinetic_segmenter)
    kinetic_segmenter_left: KineticEnergySegmenter = field(default_factory=_make_kinetic_segmenter)

    # Show-and-sign & telemetry
    enable_object_detection: bool = False
    current_detected_objects: List[Any] = field(default_factory=list)
    object_detect_task: Optional[Any] = None
    fused_sentence: Optional[str] = None
    lighting_score: float = 1.0
    was_low_light_enhanced: bool = False
    latency_history: deque = field(default_factory=lambda: deque(maxlen=60))
    dropped_frames_count: int = 0

    # Disambiguation HUD
    disambiguation_active: bool = False
    disambiguation_top1: str = ""
    disambiguation_top2: str = ""
    disambiguation_options: List[Dict[str, Any]] = field(default_factory=list)
    disambiguation_start_time: float = 0.0
    disambiguation_signing_hand: str = ""
    disambiguation_ref_wrist_y: float = 0.5
    disambiguation_pending_pair: Tuple[str, str] = ("", "")
    disambiguation_pending_count: int = 0
    disambiguation_choice_candidate: str = ""
    disambiguation_choice_streak: int = 0
    disambiguation_hover_hand: str = ""
    disambiguation_cooldown_until: float = 0.0
    disambiguation_override_label: str = ""
    disambiguation_override_until: float = 0.0
    client_mirrored: bool = True

    # Intentional head-gesture confirmation & smooth transition
    require_head_nod_confirm: bool = True
    enable_context_prior: bool = False
    smoothed_confidence_ema: float = 0.0
    transition_grace_frames: int = 0
    res_label: str = "Awaiting Sign Input"
    res_is_known: bool = False

    # Stateful collaborators
    session_nmm_detector: NonManualMarkerDetector = field(default_factory=NonManualMarkerDetector)
    facial_tracker: FacialMeaningTracker = field(default_factory=FacialMeaningTracker)
    accumulator: SentenceAccumulator = field(default_factory=SentenceAccumulator)
    handedness_tracker: HandednessTracker = field(
        default_factory=lambda: HandednessTracker(hysteresis_frames=4, max_distance=0.25)
    )

    def reset_detection_buffers(self, pipeline: Any, clear_sentence: bool = False) -> None:
        """Reset transient frame buffers, debouncers, and vision smoothers cleanly."""
        self.rolling_features.clear()
        self.rolling_graph_v3_buffer.clear()
        self.rolling_dt_buffer.clear()
        self.gesture_sequence_buffer.clear()
        self.gesture_graph_v3_buffer.clear()
        self.gesture_dt_buffer.clear()
        self.gesture_hand_centers.clear()
        self.gesture_left_centers.clear()
        self.last_conformer_enc = None
        self.last_nmm_flags = None
        self.last_holistic_pose_face = None
        if clear_sentence:
            self.accumulator.reset()
            self.facial_tracker.reset_sentence()
            self.handedness_tracker.reset()
            self.session_nmm_detector.reset()
        elif self.streaming_include is not None:
            self.streaming_include.reset()

        self.is_actively_signing = False
        self.settled_frames_count = 0
        self.prev_hand_pts = None
        self.prev_right_pts = None
        self.prev_left_pts = None
        self.peak_kinetic_energy = 0.0
        self.static_hold_frames = 0
        self.dynamic_cooldown_until = 0.0
        self.last_dynamic_eval_len = 0
        self.unified_branch = "idle"
        self.kinetic_segmenter.reset()
        self.kinetic_segmenter_left.reset()
        self.candidate_label = ""
        self.candidate_streak = 0
        self.last_committed_sign = ""
        self.last_committed_time = 0.0
        self.had_idle_baseline = True
        self.alphabet_streak_candidate = ""
        self.alphabet_streak_count = 0
        self.alphabet_last_committed = ""
        self.alphabet_last_committed_time = 0.0
        self.alphabet_had_baseline = True
        self.last_word_label = ""
        self.last_word_display = ""
        self.last_word_conf = 0.0
        self.last_word_is_known = False
        self.last_word_probs.clear()
        self.last_word_top3.clear()
        self.last_word_pred_time = 0.0
        self.last_settled_phrase = ""
        self.last_settled_phrase_time = 0.0
        self.disambiguation_active = False
        self.disambiguation_top1 = ""
        self.disambiguation_top2 = ""
        self.disambiguation_options = []
        self.disambiguation_start_time = 0.0
        self.disambiguation_signing_hand = ""
        self.disambiguation_ref_wrist_y = 0.5
        self.disambiguation_pending_pair = ("", "")
        self.disambiguation_pending_count = 0
        self.disambiguation_choice_candidate = ""
        self.disambiguation_choice_streak = 0
        self.disambiguation_hover_hand = ""
        self.disambiguation_cooldown_until = 0.0
        self.disambiguation_override_label = ""
        self.disambiguation_override_until = 0.0

        for attr in ("landmarker", "hand_landmarker", "realsign_classifier", "static_unified_classifier", "graph_static_adapter"):
            comp = getattr(pipeline, attr, None)
            if comp is not None and hasattr(comp, "reset_smoothing"):
                comp.reset_smoothing()
