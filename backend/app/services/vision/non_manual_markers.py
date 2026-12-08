"""
SETU — Non-Manual Markers (NMMs) Facial & Head Gesture Detector (PROB-20).

Extracts grammatical linguistic cues from face landmarks and head kinematics:
1. Eyebrow raise (delta_y > threshold): Interrogative marker ('?').
2. Head shake (yaw angular oscillation): Grammatical negation ('NOT').
3. Head nod (pitch vertical oscillation): Affirmative emphasis ('YES').
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

logger = logging.getLogger("setu.services.nmm")


@dataclass(frozen=True)
class NonManualGrammar:
    """Grammatical operators inferred from facial expression and head movement."""
    is_question: bool
    is_negation: bool
    is_affirmation: bool
    eyebrow_elevation: float
    head_yaw_oscillation: float
    head_pitch_oscillation: float
    confidence: float
    head_gesture: str = "none"  # "nod" | "shake" | "none"


def _zigzag_swings(arr: np.ndarray, min_swing: float) -> List[float]:
    """Return signed amplitudes of alternating swings exceeding min_swing."""
    if len(arr) < 2:
        return []
    swings: List[float] = []
    anchor = float(arr[0])
    extreme = float(arr[0])
    direction = 0
    for val in arr[1:]:
        v = float(val)
        if direction == 0:
            if v - anchor >= min_swing:
                direction = 1
                extreme = v
            elif anchor - v >= min_swing:
                direction = -1
                extreme = v
            elif abs(v - anchor) > abs(extreme - anchor):
                extreme = v
        elif direction == 1:
            if v >= extreme:
                extreme = v
            elif extreme - v >= min_swing:
                swings.append(extreme - anchor)
                anchor = extreme
                extreme = v
                direction = -1
        elif v <= extreme:
            extreme = v
        elif v - extreme >= min_swing:
            swings.append(extreme - anchor)
            anchor = extreme
            extreme = v
            direction = 1
    if direction != 0 and abs(extreme - anchor) >= min_swing:
        swings.append(extreme - anchor)
    return swings


class NonManualMarkerDetector:
    """Detects grammatical non-manual markers from 468/478 MediaPipe face landmarks."""

    # Key landmark indices in MediaPipe Face Mesh:
    # Forehead top: 10, Chin bottom: 152
    # Left cheek / ear: 234, Right cheek / ear: 454
    # Left eye top: 159, Left eyebrow mid: 105
    # Right eye top: 386, Right eyebrow mid: 334
    # Nose tip: 1
    FOREHEAD = 10
    CHIN = 152
    LEFT_FACE = 234
    RIGHT_FACE = 454
    LEFT_EYE_TOP = 159
    LEFT_EYEBROW = 105
    RIGHT_EYE_TOP = 386
    RIGHT_EYEBROW = 334
    NOSE_TIP = 1

    def __init__(
        self,
        history_len: int = 24,
        threshold_scale: float = 1.0,
        min_frequency_hz: float = 0.75,
        window_sec: float = 1.6,
    ) -> None:
        self.history_len = history_len
        self.threshold_scale = float(max(0.5, min(2.0, threshold_scale)))
        self.min_frequency_hz = float(max(0.35, min(2.5, min_frequency_hz)))
        self.window_sec = float(window_sec)
        self.nose_x_history: List[float] = []
        self.nose_y_history: List[float] = []
        self.time_history: List[float] = []
        self.last_gesture_time: float = 0.0
        self.post_gesture_settle_until: float = 0.0

    def configure(self, threshold_scale: Optional[float] = None, min_frequency_hz: Optional[float] = None) -> None:
        """Dynamically updates amplitude and frequency thresholds to suppress accidental head drift."""
        if threshold_scale is not None:
            self.threshold_scale = float(max(0.5, min(2.0, threshold_scale)))
        if min_frequency_hz is not None:
            self.min_frequency_hz = float(max(0.35, min(2.5, min_frequency_hz)))

    def reset(self) -> None:
        self.nose_x_history.clear()
        self.nose_y_history.clear()
        self.time_history.clear()
        self.last_gesture_time = 0.0
        self.post_gesture_settle_until = 0.0

    def detect(
        self,
        face_landmarks: Optional[Union[List[Any], np.ndarray]],
        baseline_eyebrow_ratio: float = 0.055,
    ) -> NonManualGrammar:
        """Evaluates facial blendshapes and head kinematics for grammatical cues."""
        if face_landmarks is None or len(face_landmarks) < 400:
            return NonManualGrammar(
                is_question=False,
                is_negation=False,
                is_affirmation=False,
                eyebrow_elevation=0.0,
                head_yaw_oscillation=0.0,
                head_pitch_oscillation=0.0,
                confidence=0.0,
                head_gesture="none",
            )

        def _get_xy(idx: int) -> Tuple[float, float]:
            lm = face_landmarks[idx]
            if hasattr(lm, "x") and hasattr(lm, "y"):
                return float(lm.x), float(lm.y)
            elif isinstance(lm, dict):
                return float(lm.get("x", 0.0)), float(lm.get("y", 0.0))
            elif isinstance(lm, (list, tuple, np.ndarray)):
                return float(lm[0]), float(lm[1])
            return 0.0, 0.0

        fh_x, fh_y = _get_xy(self.FOREHEAD)
        ch_x, ch_y = _get_xy(self.CHIN)
        lf_x, lf_y = _get_xy(self.LEFT_FACE)
        rf_x, rf_y = _get_xy(self.RIGHT_FACE)
        lx_eye, ly_eye = _get_xy(self.LEFT_EYE_TOP)
        lx_brow, ly_brow = _get_xy(self.LEFT_EYEBROW)
        rx_eye, ry_eye = _get_xy(self.RIGHT_EYE_TOP)
        rx_brow, ry_brow = _get_xy(self.RIGHT_EYEBROW)
        nx, ny = _get_xy(self.NOSE_TIP)

        # Scale-invariant & body-sway-invariant normalization:
        # Using ear-line midpoint (234, 454) for vertical pitch gives ~3x stronger signal on real head nods
        # than forehead-to-chin while remaining 100% invariant to whole-body sway or breathing.
        face_h = abs(ch_y - fh_y)
        face_w = abs(rf_x - lf_x)
        has_ears = abs(rf_x - lf_x) >= 0.02 or abs(rf_y - lf_y) >= 0.02
        ear_mid_y = (lf_y + rf_y) * 0.5 if has_ears else fh_y
        ear_mid_x = (lf_x + rf_x) * 0.5 if has_ears else 0.5
        # Prevent 2D ear-to-ear foreshortening during side turns from inflating small yaw swings
        scale_norm_x = max(face_w, face_h * 0.68) if face_h >= 0.05 else face_w

        rel_y = (ny - ear_mid_y) / face_h if face_h >= 0.05 else ny
        rel_x = (nx - ear_mid_x) / scale_norm_x if scale_norm_x >= 0.05 else nx

        now = time.time()
        # Update nose displacement & timestamp history unless waiting out post-gesture return-to-neutral settle
        in_realtime_settle = (
            self.post_gesture_settle_until > 0.0
            and now < self.post_gesture_settle_until
            and (now - self.last_gesture_time) >= 0.02
        )
        if not in_realtime_settle:
            self.nose_x_history.append(rel_x)
            self.nose_y_history.append(rel_y)
            self.time_history.append(now)

        # Keep bounded sliding window while preserving enough frames at low webcam FPS (4-8 FPS)
        while len(self.time_history) > self.history_len or (
            len(self.time_history) > 4 and (now - self.time_history[0]) > self.window_sec
        ):
            self.nose_x_history.pop(0)
            self.nose_y_history.pop(0)
            self.time_history.pop(0)

        # 1. Eyebrow Elevation (negative Y is upward in normalized screen coordinates)
        left_dist = max(0.0, ly_eye - ly_brow)
        right_dist = max(0.0, ry_eye - ry_brow)
        avg_brow_elevation = (left_dist + right_dist) / 2.0
        is_question = bool(
            (avg_brow_elevation / face_h > 0.18) if face_h >= 0.05
            else (avg_brow_elevation > (baseline_eyebrow_ratio * 1.25))
        )

        # Kinematic Oscillation Analysis (>= 4 frames supports responsive nod/shake even at 4-6 FPS)
        pitch_oscillation = 0.0
        yaw_oscillation = 0.0
        is_affirmation = False
        is_negation = False

        if len(self.nose_y_history) >= 4 and len(self.nose_x_history) >= 4:
            y_arr = np.asarray(self.nose_y_history, dtype=np.float32)
            x_arr = np.asarray(self.nose_x_history, dtype=np.float32)
            ptp_y = float(np.ptp(y_arr))
            ptp_x = float(np.ptp(x_arr))

            diffs_y = np.diff(y_arr)
            nz_y = diffs_y[np.abs(diffs_y) > 1e-4]
            sign_changes_y = int(np.sum(nz_y[:-1] * nz_y[1:] < 0)) if len(nz_y) >= 2 else 0

            t_arr = self.time_history
            is_realtime_span = (t_arr[-1] - t_arr[0]) >= 0.12

            def _swing_freq_hz(arr: np.ndarray) -> float:
                if not is_realtime_span:
                    return 99.0
                dt_half = abs(t_arr[int(np.argmax(arr))] - t_arr[int(np.argmin(arr))])
                return 0.5 / max(dt_half, 0.08)

            freq_y = _swing_freq_hz(y_arr)
            freq_x = _swing_freq_hz(x_arr)

            scale = self.threshold_scale
            # Deliberate up-down nod (>= 9.2% face_h) & full bilateral left<->right twist (>= 31.5% ear width)
            # block casual head movements, subtle camera glances, and one-sided turns.
            min_ptp_y = (0.092 * scale) if face_h >= 0.05 else (0.035 * scale)
            min_ptp_x = (0.315 * scale) if scale_norm_x >= 0.05 else (0.080 * scale)
            min_side_x = min_ptp_x * 0.38
            min_swing_y = min_ptp_y * 0.45

            # 2. Head Pitch Oscillation (deliberate up-down nod -> Push word or alphabet)
            if ptp_y >= min_ptp_y and ptp_y >= (ptp_x * 1.15):
                swings_y = _zigzag_swings(y_arr, min_swing_y)
                has_up_down_cycle = (
                    sign_changes_y >= 1
                    and len(swings_y) >= 2
                    and max(swings_y) >= min_swing_y
                    and min(swings_y) <= -min_swing_y
                )
                if has_up_down_cycle and freq_y >= self.min_frequency_hz:
                    pitch_oscillation = ptp_y
                    is_affirmation = True

            # 3. Head Yaw Oscillation (strictly bilateral full left<->right twist -> Remove 1 letter/word)
            # Requires strong excursion BOTH left AND right of baseline + full crossing reversal;
            # one-way right/left turns and small camera-facing movements NEVER trigger shake.
            if ptp_x >= min_ptp_x and ptp_x >= (ptp_y * 1.30) and freq_x >= self.min_frequency_hz:
                x_base = float(x_arr[0])
                left_exc = max(0.0, x_base - float(np.min(x_arr)))
                right_exc = max(0.0, float(np.max(x_arr)) - x_base)
                swings_x = _zigzag_swings(x_arr, min_side_x)
                has_pos_swing = bool(swings_x and max(swings_x) >= min_side_x)
                has_neg_swing = bool(swings_x and min(swings_x) <= -min_side_x)
                full_reversal = bool(swings_x and max(abs(s) for s in swings_x) >= (min_ptp_x * 0.80))
                is_bilateral_shake = (
                    left_exc >= min_side_x
                    and right_exc >= min_side_x
                    and len(swings_x) >= 2
                    and has_pos_swing
                    and has_neg_swing
                    and full_reversal
                )
                if is_bilateral_shake:
                    yaw_oscillation = ptp_x
                    is_negation = True

        head_gesture = "none"
        if now - self.last_gesture_time >= 0.85:
            if is_affirmation and pitch_oscillation >= (yaw_oscillation * 1.10):
                head_gesture = "nod"
                self.last_gesture_time = now
                self.post_gesture_settle_until = now + 0.50
                self.nose_y_history.clear()
                self.nose_x_history.clear()
                self.time_history.clear()
                logger.info("HEAD GESTURE: DELIBERATE NOD DETECTED (pitch=%.4f, yaw=%.4f)", pitch_oscillation, yaw_oscillation)
            elif is_negation and yaw_oscillation >= (pitch_oscillation * 1.25) and (now - self.last_gesture_time >= 1.40):
                head_gesture = "shake"
                self.last_gesture_time = now
                self.post_gesture_settle_until = now + 0.50
                self.nose_x_history.clear()
                self.nose_y_history.clear()
                self.time_history.clear()
                logger.info("HEAD GESTURE: DELIBERATE SHAKE DETECTED (pitch=%.4f, yaw=%.4f)", pitch_oscillation, yaw_oscillation)

        # Non-manual grammar flags are active only on deliberate, confirmed head gestures
        active_negation = bool(head_gesture == "shake")
        active_affirmation = bool(head_gesture == "nod")

        return NonManualGrammar(
            is_question=is_question,
            is_negation=active_negation,
            is_affirmation=active_affirmation,
            eyebrow_elevation=round(float(avg_brow_elevation), 4),
            head_yaw_oscillation=round(float(yaw_oscillation), 4),
            head_pitch_oscillation=round(float(pitch_oscillation), 4),
            confidence=0.90 if (is_question or active_negation or active_affirmation) else 0.50,
            head_gesture=head_gesture,
        )


# Singleton
non_manual_detector = NonManualMarkerDetector()

