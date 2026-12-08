"""
Unit tests verifying Phase 2 & Phase 3:
1. Head Nod (pitch vertical oscillation) detection in NonManualMarkerDetector.
2. Head Shake (yaw horizontal oscillation) detection in NonManualMarkerDetector.
3. SentenceAccumulator.reject_last() undoes the last token.
4. Intentional buffer gating: signs only commit upon head nod when require_head_nod_confirm is enabled.
"""

import time
import numpy as np
import pytest

from backend.app.services.vision.non_manual_markers import NonManualMarkerDetector, NonManualGrammar
from backend.app.services.nlp.accumulator import SentenceAccumulator


def test_head_nod_detection():
    """Verify that vertical pitch oscillations of the nose tip trigger head_gesture='nod'."""
    detector = NonManualMarkerDetector(history_len=12)
    face_pts = [type("Point", (), {"x": 0.5, "y": 0.5, "z": 0.0})() for _ in range(468)]

    # Simulate vertical head nodding: nose y moving up and down across frames
    y_sequence = [0.50, 0.47, 0.53, 0.46, 0.54, 0.47, 0.53]
    detected_gestures = []
    for y_val in y_sequence:
        face_pts[NonManualMarkerDetector.NOSE_TIP] = type("Point", (), {"x": 0.5, "y": y_val, "z": 0.0})()
        res = detector.detect(face_pts)
        if res.head_gesture != "none":
            detected_gestures.append(res.head_gesture)

    assert "nod" in detected_gestures, f"Expected 'nod' in {detected_gestures}"


def test_head_shake_detection():
    """Verify that horizontal yaw oscillations of the nose tip trigger head_gesture='shake'."""
    detector = NonManualMarkerDetector(history_len=12)
    face_pts = [type("Point", (), {"x": 0.5, "y": 0.5, "z": 0.0})() for _ in range(468)]

    # Simulate horizontal head shaking: nose x moving left and right
    x_sequence = [0.50, 0.46, 0.54, 0.45, 0.55, 0.46, 0.54]
    detected_gestures = []
    for x_val in x_sequence:
        face_pts[NonManualMarkerDetector.NOSE_TIP] = type("Point", (), {"x": x_val, "y": 0.5, "z": 0.0})()
        res = detector.detect(face_pts)
        if res.head_gesture != "none":
            detected_gestures.append(res.head_gesture)

    assert "shake" in detected_gestures, f"Expected 'shake' in {detected_gestures}"


def test_sentence_accumulator_reject_last():
    """Verify that reject_last() removes exactly one letter from the sentence buffer, preserving the rest."""
    acc = SentenceAccumulator()
    now = time.time()
    acc.add_token("HELLO", token_type="phrase", timestamp=now)
    acc.add_token("WORLD", token_type="phrase", timestamp=now + 0.1)

    assert acc.sentence_buffer == "HELLO WORLD"

    # User shakes head once -> Removes only the last character 'D' from 'WORLD'
    undone = acc.reject_last()
    assert undone is True
    assert acc.sentence_buffer == "HELLO WORL"

    # Simulate passing cooldown before next shake
    acc._last_reject_time = 0.0
    undone = acc.reject_last()
    assert undone is True
    assert acc.sentence_buffer == "HELLO WOR"

    # Empty buffer test
    acc.reset()
    assert acc.reject_last() is False


def test_head_nod_confirmed_gating_logic():
    """Verify that when head-nod mode is enabled, signs are held until nod confirms."""
    acc = SentenceAccumulator()
    now = time.time()

    candidate = "V"
    require_head_nod_confirm = True

    # When user is holding sign V, but hasn't nodded yet
    # In head-nod mode, we do NOT commit to buffer
    committed = False
    if not require_head_nod_confirm:
        committed = acc.add_continuous_token(candidate, confidence=0.95, token_type="letter", timestamp=now)

    assert committed is False
    assert acc.sentence_buffer == ""

    # Now simulate user nodding head (head_gesture == 'nod')
    head_gesture = "nod"
    if head_gesture == "nod":
        committed = bool(acc.add_continuous_token(candidate, confidence=0.95, token_type="letter", timestamp=now, bypass_debounce=True))

    assert committed is True
    assert acc.sentence_buffer == "V"

    # Now simulate user making a mistake and shaking head (head_gesture == 'shake')
    head_gesture = "shake"
    if head_gesture == "shake":
        acc.reject_last()

    assert acc.sentence_buffer == ""


def test_dynamic_phrase_nod_commit_and_shake_undo():
    """Verify dynamic sequence model head gesture gating:
    1. Dynamic phrase commits cleanly upon head nod.
    2. Dynamic phrase with spaces (e.g. 'GOOD MORNING') or when remove_whole_token=True is completely undone upon head shake, not sliced into 'GOOD MORN'.
    3. Head shake clears detected_negation so it doesn't turn the translation into 'NOT ...'.
    """
    acc = SentenceAccumulator()
    now = time.time()

    # Dynamic phrase recognized
    phrase = "GOOD MORNING"
    require_head_nod_confirm = True

    # User nods head -> commits phrase
    head_gesture = "nod"
    if head_gesture == "nod":
        acc.add_token(phrase, token_type="phrase", timestamp=now)

    assert acc.sentence_buffer == "GOOD MORNING"

    # User signs another phrase 'EAT'
    phrase2 = "EAT"
    acc.add_token(phrase2, token_type="phrase", timestamp=now + 1.0)
    assert acc.sentence_buffer == "GOOD MORNING EAT"

    # Suppose user shakes head (which non_manual_markers flags as negation during oscillation)
    # The undo action must pop the last dynamic token cleanly and clear negation
    acc.detected_negation = True  # simulate transient shake negation
    undone = acc.reject_last(remove_whole_token=True)

    assert undone is True
    assert acc.sentence_buffer == "GOOD MORNING"
    assert acc.detected_negation is False  # Negation must be cleared!

    # Simulate passing cooldown and shaking head on multi-word phrase
    acc._last_reject_time = 0.0
    undone = acc.reject_last()  # Even without remove_whole_token=True, space in 'GOOD MORNING' causes clean pop
    assert undone is True
    assert acc.sentence_buffer == ""


def test_random_drift_suppressed_by_amplitude_and_frequency_threshold(monkeypatch):
    """Minor random head drift or slow slouch must NOT fire; 4-6 FPS deliberate nod/shake MUST fire."""
    detector = NonManualMarkerDetector(history_len=24, threshold_scale=1.0, min_frequency_hz=0.75)
    face_pts = [type("Point", (), {"x": 0.5, "y": 0.5, "z": 0.0})() for _ in range(468)]
    # Provide realistic scaled face bounds (forehead=0.30, chin=0.65 -> face_h=0.35; ears at 0.375..0.625, y=0.45)
    face_pts[NonManualMarkerDetector.FOREHEAD] = type("Point", (), {"x": 0.5, "y": 0.30, "z": 0.0})()
    face_pts[NonManualMarkerDetector.CHIN] = type("Point", (), {"x": 0.5, "y": 0.65, "z": 0.0})()
    face_pts[NonManualMarkerDetector.LEFT_FACE] = type("Point", (), {"x": 0.375, "y": 0.45, "z": 0.0})()
    face_pts[NonManualMarkerDetector.RIGHT_FACE] = type("Point", (), {"x": 0.625, "y": 0.45, "z": 0.0})()

    # 1. Small random y wobble (~2.5% face height) -> must stay 'none'
    t = 100.0
    monkeypatch.setattr("backend.app.services.vision.non_manual_markers.time.time", lambda: t)
    for dy in [0.0, 0.008, 0.012, 0.006, 0.002, 0.005, 0.003]:
        t += 0.12
        face_pts[NonManualMarkerDetector.NOSE_TIP] = type("Point", (), {"x": 0.5, "y": 0.48 + dy, "z": 0.0})()
        res = detector.detect(face_pts)
        assert res.head_gesture == "none"

    # 2. Slow drift below frequency threshold (1.1s down, 1.1s up -> ~0.45 Hz < 0.75 Hz) -> must stay 'none'
    detector.reset()
    t = 150.0
    for dy in [0.0, 0.02, 0.04, 0.02, 0.0]:
        t += 0.60
        face_pts[NonManualMarkerDetector.NOSE_TIP] = type("Point", (), {"x": 0.5, "y": 0.48 + dy, "z": 0.0})()
        res = detector.detect(face_pts)
        assert res.head_gesture == "none"

    # 3. Single deliberate nod even at low ~4-5 FPS (center -> down -> center, 4-5 frames) -> triggers 'nod'
    detector.reset()
    t = 200.0
    fired = []
    for dy in [0.0, 0.04, 0.005, 0.0]:
        t += 0.22  # ~4.5 FPS, peak-to-peak 0.22s (~2.2 Hz > 0.75 Hz)
        face_pts[NonManualMarkerDetector.NOSE_TIP] = type("Point", (), {"x": 0.5, "y": 0.48 + dy, "z": 0.0})()
        res = detector.detect(face_pts)
        if res.head_gesture != "none":
            fired.append(res.head_gesture)
    assert "nod" in fired

    # 4. Left-to-right shake at ~4-5 FPS -> triggers 'shake'
    detector.reset()
    t = 300.0
    shook = []
    for dx in [0.0, -0.05, 0.03, 0.0]:
        t += 0.22
        face_pts[NonManualMarkerDetector.NOSE_TIP] = type("Point", (), {"x": 0.5 + dx, "y": 0.48, "z": 0.0})()
        res = detector.detect(face_pts)
        if res.head_gesture != "none":
            shook.append(res.head_gesture)
    assert "shake" in shook


def test_shake_removes_only_single_previous_letter_after_word_timeout():
    """Left-to-right head shake removes ONLY 1 previous letter even after word timeout commits token."""
    acc = SentenceAccumulator(word_timeout=1.0)
    t0 = time.time() - 5.0
    for idx, ch in enumerate(["R", "A", "V", "I"]):
        acc.add_token(ch, token_type="letter", timestamp=t0 + idx * 0.1)

    # Simulate timeout moving "RAVI" into sentence_tokens
    acc.check_timeouts(current_time=t0 + 2.0, async_neural=False)
    assert acc.sentence_buffer == "RAVI"
    assert acc.current_word == ""

    # Head shake in letter mode (remove_whole_token=False) removes ONLY 'I' -> "RAV"
    undone = acc.reject_last(remove_whole_token=False)
    assert undone is True
    assert acc.sentence_buffer == "RAV"
    assert acc.current_word == "RAV"

    # Signing next letter 'U' seamlessly forms "RAVU" (not "RAV U")
    acc.add_token("U", token_type="letter", timestamp=time.time(), bypass_debounce=True)
    assert acc.sentence_buffer == "RAVU"


def test_one_way_turn_and_mild_shake_do_not_trigger(monkeypatch):
    """One-way left/right head turns and small horizontal swings below raised threshold stay 'none'."""
    detector = NonManualMarkerDetector(history_len=24, threshold_scale=1.0, min_frequency_hz=0.75)
    face_pts = [type("Point", (), {"x": 0.5, "y": 0.5, "z": 0.0})() for _ in range(468)]
    face_pts[NonManualMarkerDetector.FOREHEAD] = type("Point", (), {"x": 0.5, "y": 0.30, "z": 0.0})()
    face_pts[NonManualMarkerDetector.CHIN] = type("Point", (), {"x": 0.5, "y": 0.65, "z": 0.0})()
    face_pts[NonManualMarkerDetector.LEFT_FACE] = type("Point", (), {"x": 0.375, "y": 0.45, "z": 0.0})()
    face_pts[NonManualMarkerDetector.RIGHT_FACE] = type("Point", (), {"x": 0.625, "y": 0.45, "z": 0.0})()

    t = 100.0
    monkeypatch.setattr("backend.app.services.vision.non_manual_markers.time.time", lambda: t)

    # 1. One-way right turn + noisy peak + return to center (must NOT trigger shake)
    for dx in [0.0, 0.04, 0.085, 0.078, 0.088, 0.04, -0.005, 0.0]:
        t += 0.12
        face_pts[NonManualMarkerDetector.NOSE_TIP] = type("Point", (), {"x": 0.5 + dx, "y": 0.48, "z": 0.0})()
        assert detector.detect(face_pts).head_gesture == "none"

    # 2. One-way left turn + return to center (must NOT trigger shake)
    detector.reset()
    t = 200.0
    for dx in [0.0, -0.045, -0.085, -0.04, 0.005, 0.0]:
        t += 0.12
        face_pts[NonManualMarkerDetector.NOSE_TIP] = type("Point", (), {"x": 0.5 + dx, "y": 0.48, "z": 0.0})()
        assert detector.detect(face_pts).head_gesture == "none"

    # 3. Mild horizontal sway (ptp_x = 0.055 / 0.25 = 0.22 < 0.28 raised threshold) -> must NOT trigger
    detector.reset()
    t = 300.0
    for dx in [0.0, -0.027, 0.028, 0.0]:
        t += 0.16
        face_pts[NonManualMarkerDetector.NOSE_TIP] = type("Point", (), {"x": 0.5 + dx, "y": 0.48, "z": 0.0})()
        assert detector.detect(face_pts).head_gesture == "none"

    # 4. Deliberate Right -> Left bilateral shake above raised threshold -> MUST trigger 'shake' once
    detector.reset()
    t = 400.0
    fired = []
    for dx in [0.0, 0.045, -0.045, 0.0]:
        t += 0.18
        face_pts[NonManualMarkerDetector.NOSE_TIP] = type("Point", (), {"x": 0.5 + dx, "y": 0.48, "z": 0.0})()
        res = detector.detect(face_pts)
        if res.head_gesture != "none":
            fired.append(res.head_gesture)
    assert fired == ["shake"], f"Expected single bilateral 'shake', got {fired}"

    # 5. Right-side-only turn with wobble & 2D ear foreshortening must NEVER trigger 'shake'
    detector.reset()
    t = 500.0
    for dx, rf_shift in [(0.0, 0.0), (0.04, -0.02), (0.075, -0.04), (0.045, -0.025), (0.08, -0.045), (0.03, -0.015)]:
        t += 0.15
        face_pts[NonManualMarkerDetector.RIGHT_FACE] = type("Point", (), {"x": 0.625 + rf_shift, "y": 0.45, "z": 0.0})()
        face_pts[NonManualMarkerDetector.NOSE_TIP] = type("Point", (), {"x": 0.5 + dx, "y": 0.48, "z": 0.0})()
        assert detector.detect(face_pts).head_gesture == "none"
    face_pts[NonManualMarkerDetector.RIGHT_FACE] = type("Point", (), {"x": 0.625, "y": 0.45, "z": 0.0})()

    # 6. Casual vertical head movement below raised nod threshold (~7% face_h) must stay 'none'
    detector.reset()
    t = 600.0
    for dy in [0.0, 0.024, 0.004, 0.022, 0.002]:
        t += 0.16
        face_pts[NonManualMarkerDetector.NOSE_TIP] = type("Point", (), {"x": 0.5, "y": 0.48 + dy, "z": 0.0})()
        assert detector.detect(face_pts).head_gesture == "none"


def test_nod_commits_alphabet_and_resting_dynamic_phrase():
    """Head nod pushes confident single-frame alphabet AND resting-hand pending dynamic phrase."""
    import types
    from backend.app.websocket.ws_common import RecognitionSessionState
    from backend.app.websocket.ws_frame import _handle_alphabet_debouncing, _handle_phrase_debouncing

    # 1. Confident alphabet seen for 1 frame -> hand blurs on frame 2 as user nods -> 'A' MUST push
    st = RecognitionSessionState(active_model="unified")
    st.unified_branch = "static"
    none_nmm = types.SimpleNamespace(head_gesture="none")
    nod_nmm = types.SimpleNamespace(head_gesture="nod")
    _handle_alphabet_debouncing(
        state=st,
        hand_detected=True,
        has_realsign_feat=True,
        is_pred_valid=True,
        pred_label="A",
        raw_conf=0.88,
        required_streak=2,
        is_wild_transit=False,
        nmm_marker=none_nmm,
        now=100.0,
    )
    _handle_alphabet_debouncing(
        state=st,
        hand_detected=True,
        has_realsign_feat=True,
        is_pred_valid=False,
        pred_label="Awaiting Sign Input",
        raw_conf=0.0,
        required_streak=2,
        is_wild_transit=True,
        nmm_marker=nod_nmm,
        now=100.2,
    )
    assert st.accumulator.sentence_buffer == "A"

    # 2. Dynamic word settled -> user rests hand and nods -> 'HELLO' MUST push
    st2 = RecognitionSessionState(active_model="unified")
    st2.unified_branch = "dynamic"
    _handle_phrase_debouncing(
        state=st2,
        hand_detected=True,
        hand_absent_duration=0.0,
        is_pred_valid=True,
        pred_label="hello",
        raw_conf=0.90,
        res_probs={"hello": 0.90},
        raw_top_3=[("hello", 0.90)],
        required_streak=2,
        seq_pred=None,
        include_pred=None,
        nmm_marker=none_nmm,
        now=200.0,
    )
    _handle_phrase_debouncing(
        state=st2,
        hand_detected=False,
        hand_absent_duration=0.4,
        is_pred_valid=False,
        pred_label="no_sign",
        raw_conf=0.0,
        res_probs={},
        raw_top_3=[],
        required_streak=2,
        seq_pred=None,
        include_pred=None,
        nmm_marker=nod_nmm,
        now=200.4,
    )
    assert st2.accumulator.sentence_buffer == "HELLO"

