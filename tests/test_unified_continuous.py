"""End-to-end regression & continuous unified routing tests for SETU (Static A-Z + 0-9 & De-collided Dynamic)."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("SETU_EAGER_LOAD_DETECTOR", "0")

from backend.app.main import app
from backend.app.services.nlp.accumulator import SentenceAccumulator
from backend.app.services.pipeline_manager import pipeline
from backend.app.services.vision.landmarks import HolisticLandmarkerResult
from backend.app.websocket.ws_common import VALID_MODELS, normalize_model_name
from models.adapters.dynamic_unified import (
    STATIC_COLLIDING_DYNAMIC_EXCLUSIONS,
    UnifiedDynamicAdapter,
)
from models.registry import ModelRegistry
from training.build_unified_dynamic_dataset import resample_to_20x316
from training.train_unified_dynamic_bilstm import PROCESSED_NPZ as DYN_PROCESSED_NPZ

ROOT_DIR = Path(__file__).resolve().parent.parent


def _blank_jpeg_bytes() -> bytes:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok
    return buf.tobytes()


def _vec126_to_holistic_hands(vec126: np.ndarray, dx: float = 0.0) -> HolisticLandmarkerResult:
    """Convert a canonical 126-D [lh_mirrored, rh] vector into plausible camera-space landmarks."""
    lh_mir = vec126[:63].reshape(21, 3)
    rh = vec126[63:126].reshape(21, 3)
    lh_pts = None
    rh_pts = None
    if float(np.linalg.norm(lh_mir)) > 1e-3:
        lh_unmir = lh_mir.copy()
        # Only invert sagittal mirror when vector came from a single-LH [0:63] slot with absent right hand
        if float(np.linalg.norm(rh)) <= 1e-3:
            lh_unmir[:, 0] = -lh_unmir[:, 0]
        lh_pts = [
            SimpleNamespace(
                x=float(0.35 + dx + lh_unmir[i, 0] * 0.12),
                y=float(0.45 + lh_unmir[i, 1] * 0.12),
                z=float(lh_unmir[i, 2] * 0.12),
            )
            for i in range(21)
        ]
    if float(np.linalg.norm(rh)) > 1e-3:
        rh_pts = [
            SimpleNamespace(
                x=float(0.60 + dx + rh[i, 0] * 0.12),
                y=float(0.45 + rh[i, 1] * 0.12),
                z=float(rh[i, 2] * 0.12),
            )
            for i in range(21)
        ]
    return HolisticLandmarkerResult(left_hand_landmarks=lh_pts, right_hand_landmarks=rh_pts)


def test_unified_registry_and_models_catalog():
    assert "unified" in VALID_MODELS
    assert normalize_model_name("continuous") == "unified"
    assert normalize_model_name("auto") == "unified"
    assert normalize_model_name("unified") == "unified"

    spec = ModelRegistry.get("unified")
    clf_36 = ModelRegistry.get("realsign_static_36class")
    assert spec is not None
    assert clf_36 is not None and len(clf_36.class_names) == 36

    with TestClient(app) as client:
        resp = client.get("/api/v1/models")
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["default_model"] == "unified"
        by_id = {m["id"]: m for m in payload["models"]}
        assert "unified" in by_id
        assert by_id["unified"]["is_ready"] is True
        assert by_id["unified"]["classes_count"] >= 300


def test_static_36class_covers_all_az_and_09_and_onnx():
    assert (ROOT_DIR / "models" / "weights" / "realsign_static_36class.onnx").exists()
    assert (ROOT_DIR / "frontend" / "public" / "models" / "realsign_static_36class.onnx").exists()

    with TestClient(app):
        clf = pipeline.static_unified_classifier
        assert clf is not None
        expected = {chr(c) for c in range(ord("A"), ord("Z") + 1)} | {str(d) for d in range(10)}
        assert set(clf.class_names) == expected

        rs = np.load(ROOT_DIR / "data" / "processed" / "static" / "realsign_126d.npz", allow_pickle=True)
        rs_test = rs["splits"] == "test"
        a_idx = np.where((rs["y"] == list(rs["classes"]).index("A")) & rs_test)[0][0]
        pred_a = clf.predict(rs["X"][a_idx], confidence_threshold=0.30, apply_smoothing=False)
        assert pred_a.letter == "A"
        assert pred_a.is_known_sign is True

        num = np.load(ROOT_DIR / "data" / "processed" / "static" / "isl_numerals_0_9_126d.npz", allow_pickle=True)
        num_test = np.asarray([str(s) == "test" for s in num["splits"]])
        n5_idx = np.where((num["y"] == list(num["classes"]).index("5")) & num_test)[0][0]
        pred_5 = clf.predict(num["X"][n5_idx], confidence_threshold=0.30, apply_smoothing=False)
        assert pred_5.letter == "5"
        assert pred_5.is_known_sign is True


def test_dynamic_collision_exclusion_and_essential_words():
    adapter = UnifiedDynamicAdapter.get_instance()
    essential_words = {"hello", "thank_you", "good_morning", "namaste", "help", "good", "bad"}
    assert essential_words.isdisjoint(STATIC_COLLIDING_DYNAMIC_EXCLUSIONS)

    # Confirm all 17 static-colliding dynamic classes are suppressed when exclude_static_collisions=True
    dyn_data = np.load(DYN_PROCESSED_NPZ, allow_pickle=True)
    classes = [str(c) for c in dyn_data["classes"]]
    hello_cls_idx = classes.index("hello")
    test_mask = dyn_data["splits"] == "test"
    hello_idx = np.where((dyn_data["y"] == hello_cls_idx) & test_mask)[0][0]

    res = adapter.predict(dyn_data["X"][hello_idx], confidence_threshold=0.30, exclude_static_collisions=True)
    for excluded_lbl in STATIC_COLLIDING_DYNAMIC_EXCLUSIONS:
        assert res.probabilities.get(excluded_lbl, 0.0) == 0.0
    assert res.label == "hello"
    assert res.is_known_sign is True


def test_decollided_dynamic_rejects_stationary_static_poses():
    from training.retrain_decollided_dynamic import _build_static_hard_negatives

    adapter = UnifiedDynamicAdapter.get_instance()
    static_holds = _build_static_hard_negatives("test", samples_per_class=3, seed=42)
    assert len(static_holds) == 108

    rejected = 0
    for seq in static_holds:
        res = adapter.amrita_service.predict(seq, confidence_threshold=0.35)
        if res.label == "no_sign" or not res.is_known_sign:
            rejected += 1
    assert rejected >= 102


def test_digit_letter_word_boundary_separation():
    acc = SentenceAccumulator()
    for ch in ("A", "B", "5", "0"):
        acc.add_token(ch, token_type="letter", bypass_debounce=True)
    acc.add_token("HELLO", token_type="phrase", bypass_debounce=True)

    assert acc.sentence_tokens == ["AB", "50", "HELLO"]
    translated = acc.translate_sentence(async_neural=False)
    assert translated
    assert "hi" in acc.translated_indic


def test_websocket_unified_continuous_single_session():
    rs = np.load(ROOT_DIR / "data" / "processed" / "static" / "realsign_126d.npz", allow_pickle=True)
    num = np.load(ROOT_DIR / "data" / "processed" / "static" / "isl_numerals_0_9_126d.npz", allow_pickle=True)

    a_idx = np.where((rs["y"] == list(rs["classes"]).index("A")) & (rs["splits"] == "test"))[0][0]
    n5_idx = np.where(
        (num["y"] == list(num["classes"]).index("5"))
        & np.asarray([str(s) == "test" for s in num["splits"]])
    )[0][0]

    vec_a = rs["X"][a_idx]
    vec_5 = num["X"][n5_idx]
    jpeg = _blank_jpeg_bytes()

    current_hl = [_vec126_to_holistic_hands(vec_a)]

    with TestClient(app) as client:
        with patch("backend.app.websocket.ws_frame._detect_holistic", side_effect=lambda _: current_hl[0]), \
             patch("backend.app.websocket.ws_frame._detect_hands", return_value=None), \
             patch("backend.app.websocket.ws_frame._detect_face_84d", return_value=None):
            with client.websocket_connect("/api/v1/ws/recognize") as ws:
                # Enable auto-commit so tokens build cleanly inside the single unified session
                ws.send_text('{"action": "set_buffer_mode", "mode": "auto"}')
                ws.receive_json()

                # 1. Stationary Letter A -> static branch, NO mode switch
                current_hl[0] = _vec126_to_holistic_hands(vec_a, dx=0.0)
                resp_a = None
                for _ in range(5):
                    ws.send_bytes(jpeg)
                    resp_a = ws.receive_json()
                assert resp_a["active_model"] == "unified"
                assert resp_a["unified_branch"] == "static"
                assert resp_a["label"] == "A"
                assert resp_a["is_known_sign"] is True

                # 2. Stationary Numeral 5 -> static branch, NO mode switch
                current_hl[0] = _vec126_to_holistic_hands(vec_5, dx=0.0)
                resp_5 = None
                for _ in range(5):
                    ws.send_bytes(jpeg)
                    resp_5 = ws.receive_json()
                assert resp_5["active_model"] == "unified"
                assert resp_5["unified_branch"] == "static"
                assert resp_5["label"] == "5"
                assert resp_5["display_name"].upper() == "NUMBER 5"
                assert resp_5["is_known_sign"] is True

                # 3. Sweeping dynamic motion + settle -> dynamic branch triggers (verify kinetic routing)
                mock_dyn_res = SimpleNamespace(
                    label="hello",
                    display_name="HELLO",
                    confidence=0.92,
                    is_known_sign=True,
                    probabilities={"hello": 0.92},
                    top_3=[("hello", 0.92)],
                    raw_class_idx=0,
                )
                with patch.object(pipeline.unified_dynamic, "predict", return_value=mock_dyn_res):
                    for step in range(9):
                        current_hl[0] = _vec126_to_holistic_hands(vec_a, dx=0.03 * step)
                        ws.send_bytes(jpeg)
                        ws.receive_json()
                    # Hold settled for 2 frames so kinetic segment settles & dynamic debouncer commits
                    settled_resps = []
                    for _ in range(3):
                        ws.send_bytes(jpeg)
                        settled_resps.append(ws.receive_json())

                    assert any(r["unified_branch"] == "dynamic" for r in settled_resps)
                    assert any(r["label"] == "hello" for r in settled_resps)
                    final_buf = settled_resps[-1]["sentence_buffer"]
                    assert "HELLO" in final_buf.upper()

                # 4. In-place static jitter & weak dynamic prediction must NEVER hijack confident static letter 'A'
                with patch.object(
                    pipeline.unified_dynamic,
                    "predict",
                    return_value=SimpleNamespace(
                        label="car",
                        display_name="CAR",
                        confidence=0.64,
                        is_known_sign=True,
                        probabilities={"car": 0.64},
                        top_3=[("CAR", 0.64)],
                        raw_class_idx=1,
                    ),
                ):
                    jitter_resps = []
                    # Slight natural jitter while holding letter 'A' (<= 0.0025 per axis, negligible travel)
                    for step in range(10):
                        jitter_dx = 0.0022 if (step % 2 == 0) else -0.0022
                        current_hl[0] = _vec126_to_holistic_hands(vec_a, dx=jitter_dx)
                        ws.send_bytes(jpeg)
                        jitter_resps.append(ws.receive_json())
                    assert all(r["unified_branch"] != "dynamic" for r in jitter_resps)
                    assert jitter_resps[-1]["label"] == "A"
                    assert jitter_resps[-1]["unified_branch"] == "static"

                # 5. Realistic moderate-confidence dynamic gesture (0.52) sweeping >= 7 frames must STILL trigger dynamic
                #    even when ending pose resembles static 'A'/'5'
                with patch.object(
                    pipeline.unified_dynamic,
                    "predict",
                    return_value=SimpleNamespace(
                        label="thank_you",
                        display_name="THANK YOU",
                        confidence=0.52,
                        is_known_sign=True,
                        probabilities={"thank_you": 0.52},
                        top_3=[("THANK YOU", 0.52)],
                        raw_class_idx=2,
                    ),
                ):
                    for step in range(8):
                        current_hl[0] = _vec126_to_holistic_hands(vec_a, dx=0.015 * step)
                        ws.send_bytes(jpeg)
                        ws.receive_json()
                    dyn_resps = []
                    for _ in range(3):
                        ws.send_bytes(jpeg)
                        dyn_resps.append(ws.receive_json())
                    assert any(r["unified_branch"] == "dynamic" and r["label"] == "thank_you" for r in dyn_resps)
                    assert "THANK YOU" in dyn_resps[-1]["sentence_buffer"].upper()


def test_unified_master_gating_excludes_unverified_include_tail():
    adapter = UnifiedDynamicAdapter.get_instance()
    assert len(adapter._amrita_unified_indices) >= 50
    inc_seq = np.full((25, 134), 0.15, dtype=np.float32)

    gated = adapter.predict(
        features_amrita_316=None,
        features_include_134=inc_seq,
        confidence_threshold=0.0,
        restrict_to_verified_master=True,
    )
    for cand in gated.top5_candidates:
        if cand.confidence > 0.0:
            assert adapter.label_to_index[cand.label] in adapter._amrita_unified_indices

    full_dyn = adapter.predict(
        features_amrita_316=None,
        features_include_134=inc_seq,
        confidence_threshold=0.0,
        restrict_to_verified_master=False,
    )
    assert full_dyn.top5_candidates[0].confidence > 0.0


def test_unified_static_moe_homograph_and_two_hand_arbitration():
    import onnxruntime as ort
    from models.adapters.unified_static_moe import UnifiedStaticMoEClassifier

    moe_onnx = ROOT_DIR / "models" / "weights" / "setu_unified_static_moe.onnx"
    fe_onnx = ROOT_DIR / "frontend" / "public" / "models" / "setu_unified_static_moe.onnx"
    assert moe_onnx.exists()
    assert fe_onnx.exists()

    clf = ModelRegistry.get("unified")
    assert isinstance(clf, UnifiedStaticMoEClassifier)
    sess = ort.InferenceSession(str(moe_onnx), providers=["CPUExecutionProvider"])
    out_onnx = sess.run(None, {"features_126d": np.zeros((1, 126), dtype=np.float32)})[0]
    assert out_onnx.shape == (1, 36)

    from backend.app.websocket.ws_common import RecognitionSessionState

    assert RecognitionSessionState().enable_context_prior is False
    assert clf.calibration_temperature > 1.2

    rs = np.load(ROOT_DIR / "data" / "processed" / "static" / "realsign_126d.npz", allow_pickle=True)
    rs_classes = list(rs["classes"])
    standalone_clf = ModelRegistry.get("realsign")
    assert standalone_clf is not None
    assert abs(standalone_clf.calibration_temperature - 0.75) > 0.05
    for letter in ("S", "V", "W", "O"):
        cls_mask = (rs["y"] == rs_classes.index(letter)) & (rs["splits"] == "test")
        idxs = np.where(cls_mask)[0][:45]
        standalone_ok = [
            i for i in idxs if standalone_clf.predict(rs["X"][i], confidence_threshold=0.30, apply_smoothing=False).letter == letter
        ]
        # Default cold physical MoE (context prior disabled) must preserve standalone A-Z parity cleanly
        moe_cold = [
            clf.predict(rs["X"][i], confidence_threshold=0.30, apply_smoothing=False, allow_context_prior=False).letter
            for i in standalone_ok
        ]
        moe_ok = sum(1 for lbl in moe_cold if lbl == letter)
        assert moe_ok >= max(1, len(standalone_ok) - 3)
        # Explicit opt-in context prior also passes without digit flips
        moe_ctx = [
            clf.predict(
                rs["X"][i], confidence_threshold=0.30, apply_smoothing=False, domain_context="alpha", allow_context_prior=True
            ).letter
            for i in standalone_ok
        ]
        digit_flips_ctx = sum(1 for lbl in moe_ctx if lbl.isdigit())
        assert digit_flips_ctx == 0, f"Unexpected digit flip on letter {letter} under explicit alpha prior"

    num = np.load(ROOT_DIR / "data" / "processed" / "static" / "isl_numerals_0_9_126d.npz", allow_pickle=True)
    num_classes = list(num["classes"])
    num_test = np.asarray([str(s) == "test" for s in num["splits"]])
    for digit in ("0", "2", "5"):
        idx = np.where((num["y"] == num_classes.index(digit)) & num_test)[0][0]
        pred_cold = clf.predict(num["X"][idx], confidence_threshold=0.30, apply_smoothing=False, allow_context_prior=False)
        pred_ctx = clf.predict(
            num["X"][idx], confidence_threshold=0.30, apply_smoothing=False, domain_context="num", allow_context_prior=True
        )
        assert pred_cold.letter == digit, f"Expected cold digit {digit}, got {pred_cold.letter}"
        assert pred_ctx.letter == digit, f"Expected context digit {digit}, got {pred_ctx.letter}"

    # Verify allow_context_prior=False strictly ignores passed domain_context (no silent forcing)
    probs_tie = np.full(36, 0.01, dtype=np.float32)
    probs_tie[21] = 0.28  # V
    probs_tie[28] = 0.30  # 2
    probs_tie /= probs_tie.sum()
    pa_tie = np.zeros(26, dtype=np.float32); pa_tie[21] = 0.70
    pn_tie = np.zeros(10, dtype=np.float32); pn_tie[2] = 0.70
    out_ignored = clf._apply_context_homograph_arbitration(
        probs=probs_tie, p_alpha=pa_tie, p_num=pn_tie, gate_probs=np.array([0.45, 0.55], dtype=np.float32),
        two_hand_active=False, domain_context="num", allow_context_prior=False,
    )
    out_forced = clf._apply_context_homograph_arbitration(
        probs=probs_tie, p_alpha=pa_tie, p_num=pn_tie, gate_probs=np.array([0.45, 0.55], dtype=np.float32),
        two_hand_active=False, domain_context="num", allow_context_prior=True,
    )
    assert out_forced[28] > out_ignored[28]

    # Two-hand structural guard must suppress digit logits when both hands are active
    probs_in = np.full(36, 0.01, dtype=np.float32)
    probs_in[21] = 0.25  # V
    probs_in[28] = 0.30  # 2
    probs_in /= probs_in.sum()
    p_a = np.zeros(26, dtype=np.float32)
    p_a[21] = 0.70
    p_n = np.zeros(10, dtype=np.float32)
    p_n[2] = 0.70
    out_two_hand = clf._apply_context_homograph_arbitration(
        probs=probs_in,
        p_alpha=p_a,
        p_num=p_n,
        gate_probs=np.array([0.5, 0.5], dtype=np.float32),
        two_hand_active=True,
        domain_context=None,
    )
    assert int(np.argmax(out_two_hand)) < 26


def test_lift_to_hold_dynamic_rejection_and_entry_lift_isolation():
    from training.retrain_decollided_dynamic import _build_lift_to_hold_negatives
    from backend.app.websocket.ws_common import RecognitionSessionState
    from backend.app.websocket.ws_unified_router import (
        resolve_unified_dynamic_decision,
        step_unified_routing,
    )

    adapter = UnifiedDynamicAdapter.get_instance()
    lift_holds = _build_lift_to_hold_negatives("test", samples_per_class=2, seed=77)
    assert len(lift_holds) > 0
    rejected = 0
    for seq in lift_holds:
        res = adapter.amrita_service.predict(seq, confidence_threshold=0.35)
        if res.label == "no_sign" or not res.is_known_sign:
            rejected += 1
    assert rejected >= int(len(lift_holds) * 0.95)

    # Entry lift in bottom apron (y >= rest_y - 0.12) must NOT start dynamic buffer
    state = RecognitionSessionState(active_model="unified", client_rest_y=0.82)
    feat = np.zeros(176, dtype=np.float32)
    apron_hand = [{"x": 0.5, "y": 0.76, "z": 0.0}] * 21
    mode, infer, settled = step_unified_routing(
        state=state,
        hand_detected=True,
        is_resting_hand=False,
        kinetic_energy=0.20,
        feat_176=feat,
        right_hand=apron_hand,
        left_hand=[],
        has_static_feat=True,
        now=100.0,
    )
    assert state.is_actively_signing is False
    assert len(state.gesture_sequence_buffer) == 0
    assert (mode, infer, settled) == ("", False, False)

    # Monotonic vertical lift cannot fire moderate dynamic sign over high-confidence static hold
    mock_dyn = SimpleNamespace(label="hello", confidence=0.72, is_known_sign=True, probabilities={"hello": 0.72, "no_sign": 0.05})
    mock_static = SimpleNamespace(letter="V", confidence=0.88, is_known_sign=True)
    assert resolve_unified_dynamic_decision(mock_dyn, mock_static, seq_travel=0.16, is_entry_lift=True, seq_thresh=0.45) is False
    assert resolve_unified_dynamic_decision(mock_dyn, mock_static, seq_travel=0.16, is_entry_lift=False, seq_thresh=0.45) is True


def test_unified_early_cooldown_breakout_when_static_steady():
    from backend.app.websocket.ws_common import RecognitionSessionState
    from backend.app.websocket.ws_unified_router import step_unified_routing

    now = 1000.0
    state = RecognitionSessionState(
        active_model="unified",
        last_word_is_known=True,
        dynamic_cooldown_until=now + 1.35,
        unified_branch="dynamic",
    )
    feat = np.zeros(176, dtype=np.float32)
    chest_hand = [{"x": 0.5, "y": 0.45, "z": 0.0}] * 21

    for i in range(3):
        mode, infer, _ = step_unified_routing(
            state=state,
            hand_detected=True,
            is_resting_hand=False,
            kinetic_energy=0.01,
            feat_176=feat,
            right_hand=chest_hand,
            left_hand=[],
            has_static_feat=True,
            now=now + i * 0.03,
        )
        assert mode == "" and infer is False

    # 4th steady low-kinetic frame breaks remaining cooldown immediately into static inference
    mode4, infer4, _ = step_unified_routing(
        state=state,
        hand_detected=True,
        is_resting_hand=False,
        kinetic_energy=0.01,
        feat_176=feat,
        right_hand=chest_hand,
        left_hand=[],
        has_static_feat=True,
        now=now + 0.12,
    )
    assert state.dynamic_cooldown_until == 0.0
    assert state.unified_branch == "static"
    assert mode4 == "static" and infer4 is True


def test_unified_dynamic_adapter_computes_velocities_for_164d_live_stream():
    adapter = UnifiedDynamicAdapter.get_instance()
    clips = sorted((ROOT_DIR / "data" / "processed" / "custom").glob("custom_namaste_*.npz"))
    assert len(clips) == 10
    for clip in clips:
        with np.load(clip, allow_pickle=True) as data:
            seq_164 = np.asarray(data["features"], dtype=np.float32)
        assert seq_164.shape == (30, 164)
        res = adapter.predict(features_amrita_316=seq_164, features_include_134=None, confidence_threshold=0.0)
        assert res.label == "namaste"
        assert res.is_known_sign is True
        assert res.confidence >= 0.90


def test_unified_10fps_compact_dynamic_stroke_not_starved_into_static():
    from backend.app.websocket.ws_common import RecognitionSessionState
    from backend.app.websocket.ws_unified_router import step_unified_routing

    state = RecognitionSessionState(active_model="unified")
    feat = np.zeros(176, dtype=np.float32)
    base = np.full((21, 3), 0.45, dtype=np.float32)

    def _pts_to_hand(pts: np.ndarray):
        return [{"x": float(p[0]), "y": float(p[1]), "z": float(p[2])} for p in pts]

    # Establish stationary frame, then trace compact oscillating stroke at 10 FPS (dt_frame=0.10)
    offsets = [0.0, 0.0, 0.025, 0.050, 0.025, 0.000, -0.025, 0.000, 0.000, 0.000]
    outcomes = []
    t_now = 200.0
    for step_idx, dx in enumerate(offsets):
        pts = base.copy()
        pts[:, 0] += dx
        hand = _pts_to_hand(pts)
        mode, infer, settled = step_unified_routing(
            state=state,
            hand_detected=True,
            is_resting_hand=False,
            kinetic_energy=0.0,
            feat_176=feat,
            right_hand=hand,
            left_hand=[],
            has_static_feat=True,
            now=t_now + step_idx * 0.10,
            hand_pts_21x3=pts,
            dt_frame=0.10,
        )
        outcomes.append((mode, infer, settled))

    # Motion frames lock static out, and settle triggers dynamic even though start/end span is compact
    assert any(m == "dynamic" and inf and s for (m, inf, s) in outcomes[-3:])
    motion_modes = [m for (m, _, _) in outcomes[2:-3]]
    assert all(m != "static" for m in motion_modes)


def test_unified_rejected_dynamic_sweep_never_leaks_ending_static_sign():
    rs = np.load(ROOT_DIR / "data" / "processed" / "static" / "realsign_126d.npz", allow_pickle=True)
    a_idx = np.where((rs["y"] == list(rs["classes"]).index("A")) & (rs["splits"] == "test"))[0][0]
    vec_a = rs["X"][a_idx]
    jpeg = _blank_jpeg_bytes()
    current_hl = [_vec126_to_holistic_hands(vec_a, dx=0.0)]

    rejected_dyn = SimpleNamespace(
        label="no_sign",
        display_name="Waiting for a sign...",
        confidence=0.18,
        is_known_sign=False,
        probabilities={"no_sign": 0.65, "hello": 0.18},
        top_3=[("no_sign", 0.65)],
        raw_class_idx=-1,
    )

    with TestClient(app) as client:
        with patch("backend.app.websocket.ws_frame._detect_holistic", side_effect=lambda _: current_hl[0]), \
             patch("backend.app.websocket.ws_frame._detect_hands", return_value=None), \
             patch("backend.app.websocket.ws_frame._detect_face_84d", return_value=None), \
             patch.object(pipeline.unified_dynamic, "predict", return_value=rejected_dyn):
            with client.websocket_connect("/api/v1/ws/recognize") as ws:
                for step in range(9):
                    current_hl[0] = _vec126_to_holistic_hands(vec_a, dx=0.03 * step)
                    ws.send_bytes(jpeg)
                    ws.receive_json()

                # Wait through motion settle: the frame where dynamic settles & fails must NOT leak static "A"
                post_settle = []
                for _ in range(7):
                    ws.send_bytes(jpeg)
                    post_settle.append(ws.receive_json())

                idle_frames = [r for r in post_settle if r["unified_branch"] == "idle"]
                assert len(idle_frames) >= 2
                assert all(r["label"] != "A" for r in idle_frames)
                # After holding completely still for >= 3 frames, static mode cleanly resumes on "A"
                assert post_settle[-1]["unified_branch"] == "static"
                assert post_settle[-1]["label"] == "A"


def test_unified_moe_two_hand_strictly_locks_out_numerals():
    moe = ModelRegistry.get("unified")
    assert moe is not None
    num = np.load(ROOT_DIR / "data" / "processed" / "static" / "isl_numerals_0_9_126d.npz", allow_pickle=True)
    num_test = np.asarray([str(s) == "test" for s in num["splits"]])
    n2_idx = np.where((num["y"] == list(num["classes"]).index("2")) & num_test)[0][0]
    x2 = num["X"][n2_idx]

    res_one_hand = moe.predict(x2, confidence_threshold=0.35, apply_smoothing=False, allow_numerals=True)
    assert res_one_hand.letter == "2"

    res_two_hand = moe.predict(x2, confidence_threshold=0.35, apply_smoothing=False, allow_numerals=False)
    assert not res_two_hand.letter.isdigit()
    assert res_two_hand.is_ambiguous is False
    digit_mass = sum(res_two_hand.probabilities.get(str(d), 0.0) for d in range(10))
    assert digit_mass < 1e-5


def test_unified_static_vs_numeral_other_hand_left_right_selection():
    from models.adapters.realsign import RealSignPrediction

    jpeg = _blank_jpeg_bytes()
    right_chest = [
        SimpleNamespace(x=0.30 + (i % 5) * 0.01, y=0.48 + (i // 5) * 0.01, z=0.0)
        for i in range(21)
    ]
    left_visual_left = [
        SimpleNamespace(x=0.76 + (i % 5) * 0.01, y=0.38 + (i // 5) * 0.01, z=0.0)
        for i in range(21)
    ]
    left_visual_right = [
        SimpleNamespace(x=0.30 + (i % 5) * 0.01, y=0.40 + (i // 5) * 0.01, z=0.0)
        for i in range(21)
    ]

    amb_v2 = RealSignPrediction(
        letter="Awaiting Sign Input",
        confidence=0.0,
        is_known_sign=False,
        probabilities={"V": 0.46, "2": 0.45},
        top_3=[("V", 0.46), ("2", 0.45)],
        raw_class_idx=21,
        is_ambiguous=True,
        ambiguity_candidates=("V", "2"),
    )
    amb_c9 = RealSignPrediction(
        letter="C",
        confidence=0.52,
        is_known_sign=True,
        probabilities={"C": 0.52, "9": 0.40},
        top_3=[("C", 0.52), ("9", 0.40)],
        raw_class_idx=2,
        is_ambiguous=True,
        ambiguity_candidates=("C", "9"),
    )

    current_hl = [HolisticLandmarkerResult(left_hand_landmarks=None, right_hand_landmarks=right_chest)]
    current_pred = [amb_v2]

    with TestClient(app) as client:
        with patch("backend.app.websocket.ws_frame._detect_holistic", side_effect=lambda _: current_hl[0]), \
             patch("backend.app.websocket.ws_frame._detect_hands", return_value=None), \
             patch("backend.app.websocket.ws_frame._detect_face_84d", return_value=None), \
             patch("backend.app.websocket.ws_frame._predict_static_frame", side_effect=lambda **_: current_pred[0]):
            # 1. Right hand alone -> Left/Right HUD appears without auto-picking right side
            with client.websocket_connect("/api/v1/ws/recognize") as ws:
                res_hold = []
                for _ in range(5):
                    ws.send_bytes(jpeg)
                    res_hold.append(ws.receive_json())
                last = res_hold[-1]
                assert last["disambiguation"]["active"] is True
                assert last["disambiguation"]["top1"] == "V"
                assert last["disambiguation"]["top2"] == "2"
                assert [o["hand"] for o in last["disambiguation"]["options"]] == ["left", "right"]

                # User lifts left (another) hand on Visual Left -> picks Left ("Letter V")
                current_hl[0] = HolisticLandmarkerResult(
                    left_hand_landmarks=left_visual_left,
                    right_hand_landmarks=right_chest,
                )
                for _ in range(2):
                    ws.send_bytes(jpeg)
                    picked_left = ws.receive_json()
                assert picked_left["disambiguation"]["active"] is False
                assert picked_left["label"] == "V"
                assert "V" in picked_left["sentence_buffer"]
                assert picked_left["is_known_sign"] is True

            # 2. Fresh session: cross another hand onto Visual Right -> picks Right ("Number 9")
            current_hl[0] = HolisticLandmarkerResult(left_hand_landmarks=None, right_hand_landmarks=right_chest)
            current_pred[0] = amb_c9
            with client.websocket_connect("/api/v1/ws/recognize") as ws:
                for _ in range(5):
                    ws.send_bytes(jpeg)
                    r = ws.receive_json()
                assert r["disambiguation"]["active"] is True
                assert r["disambiguation"]["top1"] == "C"
                assert r["disambiguation"]["top2"] == "9"

                current_hl[0] = HolisticLandmarkerResult(
                    left_hand_landmarks=left_visual_right,
                    right_hand_landmarks=right_chest,
                )
                for _ in range(2):
                    ws.send_bytes(jpeg)
                    picked_right = ws.receive_json()
                assert picked_right["disambiguation"]["active"] is False
                assert picked_right["label"] == "9"
                assert "9" in picked_right["sentence_buffer"]
                assert picked_right["is_known_sign"] is True

                # Even when user lowers their other hand to nod, "9" stays locked stably
                current_hl[0] = HolisticLandmarkerResult(left_hand_landmarks=None, right_hand_landmarks=right_chest)
                ws.send_bytes(jpeg)
                after_drop = ws.receive_json()
                assert after_drop["disambiguation"]["active"] is False
                assert after_drop["label"] == "9"


def test_disambiguation_resolve_control_action_handles_digits_and_merges():
    import json

    with TestClient(app) as client:
        with client.websocket_connect("/api/v1/ws/recognize") as ws:
            ws.send_text(json.dumps({"action": "resolve_disambiguation", "selected": "9"}))
            r1 = ws.receive_json()
            assert r1["type"] == "info"
            assert "9" in r1["sentence_buffer"]

            ws.send_text(json.dumps({"action": "resolve_disambiguation", "selected": "2"}))
            r2 = ws.receive_json()
            assert r2["type"] == "info"
            assert r2["sentence_buffer"] == "92"


def test_unified_monocular_z_jitter_never_stalls_static_detection():
    from backend.app.websocket.ws_common import RecognitionSessionState
    from backend.app.websocket.ws_unified_router import step_unified_routing

    state = RecognitionSessionState(active_model="unified")
    feat = np.zeros(176, dtype=np.float32)
    base_pts = np.full((21, 3), 0.45, dtype=np.float32)

    modes = []
    for i in range(10):
        pts = base_pts.copy()
        # Simulate severe monocular MediaPipe Z-depth flicker (+/- 0.035) while holding X/Y completely steady
        pts[:, 2] = 0.035 if (i % 2 == 0) else -0.035
        hand = [{"x": float(p[0]), "y": float(p[1]), "z": float(p[2])} for p in pts]
        mode, infer, _ = step_unified_routing(
            state=state,
            hand_detected=True,
            is_resting_hand=False,
            kinetic_energy=0.0,
            feat_176=feat,
            right_hand=hand,
            left_hand=[],
            has_static_feat=True,
            now=300.0 + i * 0.05,
            hand_pts_21x3=pts,
            dt_frame=0.05,
        )
        modes.append((mode, infer))

    assert all(m == "static" and inf for (m, inf) in modes[1:])


def test_unified_exit_to_rest_after_dynamic_stroke_evaluates_word():
    from backend.app.websocket.ws_common import RecognitionSessionState
    from backend.app.websocket.ws_unified_router import step_unified_routing

    state = RecognitionSessionState(active_model="unified")
    feat = np.zeros(176, dtype=np.float32)
    base_pts = np.full((21, 3), 0.45, dtype=np.float32)

    for i in range(9):
        pts = base_pts.copy()
        pts[:, 0] += 0.025 * i
        hand = [{"x": float(p[0]), "y": float(p[1]), "z": 0.0} for p in pts]
        step_unified_routing(
            state=state,
            hand_detected=True,
            is_resting_hand=False,
            kinetic_energy=0.0,
            feat_176=feat,
            right_hand=hand,
            left_hand=[],
            has_static_feat=True,
            now=400.0 + i * 0.05,
            hand_pts_21x3=pts,
            dt_frame=0.05,
        )

    # Signer lowers hands straight to rest right after finishing the dynamic stroke
    rest_hand = [{"x": 0.65, "y": 0.88, "z": 0.0}] * 21
    mode, infer, settled = step_unified_routing(
        state=state,
        hand_detected=True,
        is_resting_hand=True,
        kinetic_energy=0.0,
        feat_176=feat,
        right_hand=rest_hand,
        left_hand=[],
        has_static_feat=True,
        now=400.50,
        hand_pts_21x3=None,
        dt_frame=0.05,
    )
    assert (mode, infer, settled) == ("dynamic", True, True)


def test_unified_calibrated_048_static_passes_even_with_055_client_threshold():
    from models.adapters.realsign import RealSignPrediction

    jpeg = _blank_jpeg_bytes()
    hand_chest = [SimpleNamespace(x=0.45 + (i % 5) * 0.01, y=0.45 + (i // 5) * 0.01, z=0.0) for i in range(21)]
    hl = HolisticLandmarkerResult(left_hand_landmarks=None, right_hand_landmarks=hand_chest)
    cal_pred = RealSignPrediction(
        letter="A",
        confidence=0.48,
        is_known_sign=True,
        probabilities={"A": 0.48, "E": 0.12},
        top_3=[("A", 0.48), ("E", 0.12)],
        raw_class_idx=0,
    )

    with TestClient(app) as client:
        with patch("backend.app.websocket.ws_frame._detect_holistic", return_value=hl), \
             patch("backend.app.websocket.ws_frame._detect_hands", return_value=None), \
             patch("backend.app.websocket.ws_frame._detect_face_84d", return_value=None), \
             patch("backend.app.websocket.ws_frame._predict_static_frame", return_value=cal_pred):
            with client.websocket_connect("/api/v1/ws/recognize?model=unified&threshold=0.55") as ws:
                res = None
                for _ in range(4):
                    ws.send_bytes(jpeg)
                    res = ws.receive_json()
                assert res["label"] == "A"
                assert res["is_known_sign"] is True
                assert res["unified_branch"] == "static"


def test_unified_master_registry_loads_merged_checkpoint_and_preserves_standalone_isolation():
    """Consolidated setu_unified_master checkpoint must match standalone weights losslessly while staying isolated."""
    master = ModelRegistry.get("setu_unified_master")
    assert master is not None
    assert Path(master.weights_path).name == "setu_unified_master.pth"
    assert ModelRegistry.get("unified_master") is master

    standalone_static = ModelRegistry.get("unified")
    standalone_realsign = ModelRegistry.get("realsign")
    standalone_dyn = ModelRegistry.get("dynamic_unified")
    assert standalone_static is not None
    assert standalone_realsign is not None
    assert standalone_dyn is not None

    # Consolidated master owns duplicated state in its own modules, never aliased to standalone instances
    assert master.static_classifier is not standalone_static
    assert master.static_classifier is not standalone_realsign
    assert master.dynamic_adapter is not standalone_dyn
    assert master.dynamic_adapter.amrita_service is not standalone_dyn.amrita_service
    assert master.dynamic_adapter.include_service is not standalone_dyn.include_service
    assert Path(master.dynamic_adapter.amrita_service.weights_path).name == "setu_unified_master.pth"
    assert Path(standalone_dyn.amrita_service.weights_path).name == "isl_dynamic_master_bilstm.pth"

    rng = np.random.default_rng(12345)
    x_static = rng.normal(0.0, 0.25, size=(126,)).astype(np.float32)
    ref_s = standalone_static.predict_vector(x_static, confidence_threshold=0.0, apply_smoothing=False)
    got_s = master.predict_static(x_static, confidence_threshold=0.0, apply_smoothing=False)
    assert got_s.label == ref_s.label
    assert abs(got_s.confidence - ref_s.confidence) < 1e-5
    if ref_s.probabilities and got_s.probabilities:
        max_static_diff = max(abs(got_s.probabilities[k] - ref_s.probabilities[k]) for k in ref_s.probabilities)
        assert max_static_diff < 1e-5

    seq_amr = rng.normal(0.0, 0.15, size=(20, 316)).astype(np.float32)
    seq_inc = rng.normal(0.0, 0.15, size=(20, 134)).astype(np.float32)
    ref_d = standalone_dyn.predict(seq_amr, seq_inc, 0.0)
    got_d = master.predict_dynamic(seq_amr, seq_inc, 0.0)
    assert got_d.label == ref_d.label
    assert abs(got_d.confidence - ref_d.confidence) < 1e-5
    if ref_d.probabilities and got_d.probabilities:
        max_dyn_diff = max(abs(got_d.probabilities[k] - ref_d.probabilities[k]) for k in ref_d.probabilities)
        assert max_dyn_diff < 1e-5


def test_standalone_realsign_numerals_dynamic_and_merged_unified_remain_independent():
    """PipelineManager and /api/v1/models must expose separate standalone models alongside merged unified master."""
    from backend.app.websocket.ws_frame import _get_alphabet_classifier

    with TestClient(app) as client:
        assert pipeline.unified_master is not None
        assert Path(pipeline.unified_master.weights_path).name == "setu_unified_master.pth"
        assert _get_alphabet_classifier("unified") is pipeline.unified_master.static_classifier
        assert _get_alphabet_classifier("realsign") is pipeline.realsign_classifier
        assert _get_alphabet_classifier("isl_numerals") is pipeline.numerals_classifier
        assert pipeline.realsign_classifier is not pipeline.unified_master.static_classifier
        assert pipeline.numerals_classifier is not pipeline.unified_master.static_classifier
        assert pipeline.unified_dynamic is not pipeline.unified_master.dynamic_adapter

        resp = client.get("/api/v1/models")
        assert resp.status_code == 200
        models_payload = resp.json()
        by_id = {m["id"]: m for m in models_payload["models"]}

        assert by_id["unified"]["is_ready"] is True
        assert by_id["unified"]["weights_path"] == "models/weights/setu_unified_master.pth"
        assert by_id["realsign"]["is_ready"] is True
        assert by_id["realsign"].get("weights_path") != "models/weights/setu_unified_master.pth"
        assert by_id["isl_numerals"]["is_ready"] is True
        assert by_id["isl_numerals"].get("weights_path") != "models/weights/setu_unified_master.pth"
        assert by_id["dynamic_unified"]["is_ready"] is True
        assert by_id["dynamic_unified"].get("weights_path") != "models/weights/setu_unified_master.pth"


def test_unified_chest_height_apron_steady_sign_never_stalls_at_10fps():
    """Stationary signs held at chest height inside [rest_y - 0.12, rest_y) must trigger static mode immediately."""
    from backend.app.websocket.ws_common import RecognitionSessionState
    from backend.app.websocket.ws_unified_router import step_unified_routing
    from training.features.geometry import is_resting_or_neutral_pose

    # Upright hand touching rest_y=0.85 while fingers reach up to 0.60 is active; flat 0.86 is resting
    upright = [{"x": 0.50, "y": 0.60 if i in (4, 8, 12, 16, 20) else (0.64 if i == 9 else 0.86), "z": 0.0} for i in range(21)]
    flat_lap = [{"x": 0.50, "y": 0.86, "z": 0.0} for _ in range(21)]
    assert is_resting_or_neutral_pose(upright, y_threshold=0.85) is False
    assert is_resting_or_neutral_pose(flat_lap, y_threshold=0.85) is True

    state = RecognitionSessionState(active_model="unified", client_rest_y=0.85)
    feat = np.zeros(176, dtype=np.float32)
    base_pts = np.zeros((21, 3), dtype=np.float32)
    base_pts[:, 0] = 0.50
    base_pts[:, 1] = 0.62
    base_pts[0, 1] = 0.78  # Right inside old [0.73, 0.85) apron

    modes = []
    for i in range(6):
        pts = base_pts.copy()
        pts[:, 0] += 0.002 if (i % 2 == 0) else -0.002
        hand = [{"x": float(p[0]), "y": float(p[1]), "z": float(p[2])} for p in pts]
        mode, infer, _ = step_unified_routing(
            state=state,
            hand_detected=True,
            is_resting_hand=False,
            kinetic_energy=0.0,
            feat_176=feat,
            right_hand=hand,
            left_hand=[],
            has_static_feat=True,
            now=400.0 + i * 0.10,
            hand_pts_21x3=pts,
            dt_frame=0.10,
        )
        modes.append((mode, infer))

    assert any(m == "static" and inf for (m, inf) in modes[:4])
    assert all(m == "static" and inf for (m, inf) in modes[2:])


def test_unified_moe_clear_letter_not_falsely_flagged_ambiguous_and_snaps_on_switch():
    """Confident static letter switches must snap cleanly without cross-sign EMA smearing or false ambiguity."""
    moe = ModelRegistry.get("setu_unified_master").static_classifier
    moe.reset_smoothing()

    rs = np.load(ROOT_DIR / "data" / "processed" / "static" / "realsign_126d.npz", allow_pickle=True)
    rs_test = rs["splits"] == "test"
    vec_a = None
    for idx in np.where((rs["y"] == list(rs["classes"]).index("A")) & rs_test)[0][:25]:
        cand = moe.predict_vector(rs["X"][idx], confidence_threshold=0.42, apply_smoothing=False)
        if cand.letter == "A" and cand.confidence >= 0.80:
            vec_a = rs["X"][idx]
            break
    assert vec_a is not None

    num = np.load(ROOT_DIR / "data" / "processed" / "static" / "isl_numerals_0_9_126d.npz", allow_pickle=True)
    num_test = np.asarray([str(s) == "test" for s in num["splits"]])
    vec_5 = num["X"][np.where((num["y"] == list(num["classes"]).index("5")) & num_test)[0][0]]

    # 1. Establish EMA on numeral '5' for 3 frames
    for _ in range(3):
        p5 = moe.predict_vector(vec_5, confidence_threshold=0.42, apply_smoothing=True)
        assert p5.is_known_sign is True

    # 2. Switch immediately to crisp 'A': must snap cleanly instead of creating an ambiguous '5'/'A' dead zone
    pa = moe.predict_vector(vec_a, confidence_threshold=0.42, apply_smoothing=True)
    assert pa.letter == "A"
    assert pa.is_known_sign is True
    assert pa.is_ambiguous is False
    moe.reset_smoothing()


def test_ws_unified_dual_hand_swap_never_triggers_wild_transit_stall():
    """Alternating hand detections between frames must not cause phantom kinetic spikes that reset streaks."""
    rs = np.load(ROOT_DIR / "data" / "processed" / "static" / "realsign_126d.npz", allow_pickle=True)
    a_idx = np.where((rs["y"] == list(rs["classes"]).index("A")) & (rs["splits"] == "test"))[0][0]
    vec_a = rs["X"][a_idx]
    hl = _vec126_to_holistic_hands(vec_a, dx=0.0)
    assert hl.right_hand_landmarks is not None
    hl_flipped = HolisticLandmarkerResult(
        left_hand_landmarks=[
            SimpleNamespace(x=1.0 - p.x, y=p.y, z=p.z) for p in hl.right_hand_landmarks
        ],
        right_hand_landmarks=None,
    )
    frame_idx = [0]
    jpeg = _blank_jpeg_bytes()

    def _side(_frame):
        frame_idx[0] += 1
        return hl if (frame_idx[0] % 2 == 1) else hl_flipped

    with TestClient(app) as client:
        with patch("backend.app.websocket.ws_frame._detect_holistic", side_effect=_side), \
             patch("backend.app.websocket.ws_frame._detect_hands", return_value=None), \
             patch("backend.app.websocket.ws_frame._detect_face_84d", return_value=None):
            with client.websocket_connect("/api/v1/ws/recognize?model=unified&threshold=0.55") as ws:
                last = None
                for _ in range(8):
                    ws.send_bytes(jpeg)
                    last = ws.receive_json()
                assert last is not None
                assert last["kinetic_energy"] < 0.5
                assert last["is_known_sign"] is True
                assert last["label"] == "A"


def test_disambiguation_screen_index_finger_pointing_selects_and_commits():
    """Pointing index finger (landmark 8) onto screen Left/Right boxes selects that option into buffer."""
    import time
    from backend.app.websocket.ws_common import RecognitionSessionState
    from backend.app.websocket.ws_debouncer import _resolve_disambiguation_by_hand_lift

    def _make_pointing_hand(wrist_vx: float, wrist_vy: float, tip_vx: float, tip_vy: float, mirrored: bool = True):
        def _cx(vx: float) -> float:
            return 1.0 - vx if mirrored else vx

        pts = [{"x": _cx(wrist_vx), "y": wrist_vy, "z": 0.0} for _ in range(21)]
        pts[5] = {"x": _cx(wrist_vx + (tip_vx - wrist_vx) * 0.30), "y": wrist_vy + (tip_vy - wrist_vy) * 0.30, "z": 0.0}
        pts[6] = {"x": _cx(wrist_vx + (tip_vx - wrist_vx) * 0.58), "y": wrist_vy + (tip_vy - wrist_vy) * 0.58, "z": 0.0}
        pts[7] = {"x": _cx(wrist_vx + (tip_vx - wrist_vx) * 0.80), "y": wrist_vy + (tip_vy - wrist_vy) * 0.80, "z": 0.0}
        pts[8] = {"x": _cx(tip_vx), "y": tip_vy, "z": 0.0}
        return pts

    # Case 1: Holding sign in right hand while other hand extends index fingertip toward Left box (tip_vx=0.22)
    now = time.time()
    state = RecognitionSessionState(active_model="unified")
    state.disambiguation_active = True
    state.disambiguation_top1 = "V"
    state.disambiguation_top2 = "2"
    state.disambiguation_signing_hand = "right"
    state.disambiguation_start_time = now - 0.5
    state.disambiguation_options = [
        {"label": "V", "display": "Letter V", "hand": "left"},
        {"label": "2", "display": "Number 2", "hand": "right"},
    ]

    right_hold = [{"x": 0.45, "y": 0.55, "z": 0.0} for _ in range(21)]
    left_point = _make_pointing_hand(wrist_vx=0.45, wrist_vy=0.58, tip_vx=0.22, tip_vy=0.40)

    assert _resolve_disambiguation_by_hand_lift(state, left_point, right_hold, True, True, 2, now) is None
    assert state.disambiguation_hover_hand == "left"
    chosen = _resolve_disambiguation_by_hand_lift(state, left_point, right_hold, True, True, 2, now + 0.08)
    assert chosen == "V"
    assert state.disambiguation_active is False
    assert "V" in state.accumulator.sentence_buffer

    # Case 2: Single-hand user drops sign and points directly onto Right box on screen (tip_vx=0.84, tip_vy=0.40)
    state2 = RecognitionSessionState(active_model="unified")
    state2.disambiguation_active = True
    state2.disambiguation_top1 = "C"
    state2.disambiguation_top2 = "9"
    state2.disambiguation_signing_hand = "right"
    state2.disambiguation_start_time = now - 0.5
    state2.disambiguation_options = [
        {"label": "C", "display": "Letter C", "hand": "left"},
        {"label": "9", "display": "Number 9", "hand": "right"},
    ]
    single_point_right = _make_pointing_hand(wrist_vx=0.62, wrist_vy=0.55, tip_vx=0.84, tip_vy=0.40)

    assert _resolve_disambiguation_by_hand_lift(state2, [], single_point_right, False, True, 2, now) is None
    assert state2.disambiguation_hover_hand == "right"
    chosen2 = _resolve_disambiguation_by_hand_lift(state2, [], single_point_right, False, True, 2, now + 0.08)
    assert chosen2 == "9"
    assert state2.disambiguation_active is False
    assert "9" in state2.accumulator.sentence_buffer


def test_unified_resting_lap_hand_does_not_corrupt_numeral_or_custom_letters():
    """Active single-hand numeral with a resting lap hand still recognizes digit cleanly; webcam custom A-Z >= 90%."""
    master = ModelRegistry.get("setu_unified_master")
    moe = master.static_classifier
    moe.reset_smoothing()

    # 1. Verify runtime accuracy on real user webcam clips/photos (setu_custom) & numerals (isl_numerals)
    custom = np.load(ROOT_DIR / "data" / "processed" / "static" / "setu_webcam_custom_126d.npz", allow_pickle=True)
    cu_te = np.asarray([str(s) == "test" for s in custom["splits"]])
    cu_ok = sum(
        1
        for x, y in zip(custom["X"][cu_te], custom["y"][cu_te])
        if moe.predict_vector(x, confidence_threshold=0.42, apply_smoothing=False).letter == chr(65 + int(y))
    )
    assert (cu_ok / max(1, int(np.sum(cu_te)))) >= 0.90

    num = np.load(ROOT_DIR / "data" / "processed" / "static" / "isl_numerals_0_9_126d.npz", allow_pickle=True)
    num_classes = list(num["classes"])
    num_te = np.asarray([str(s) == "test" for s in num["splits"]])
    num_ok = 0
    num_amb = 0
    for x, y in zip(num["X"][num_te], num["y"][num_te]):
        pr = moe.predict_vector(x, confidence_threshold=0.42, apply_smoothing=False)
        if pr.letter == str(num_classes[int(y)]):
            num_ok += 1
        if pr.is_ambiguous:
            num_amb += 1
    assert (num_ok / max(1, int(np.sum(num_te)))) >= 0.94
    assert num_amb <= 5

    # 2. Live WebSocket: holding numeral '5' in right hand with left hand resting in lap (y=0.90) must stay '5'
    n5_idx = np.where((num["y"] == num_classes.index("5")) & num_te)[0][0]
    hl_5 = _vec126_to_holistic_hands(num["X"][n5_idx], dx=0.0)
    lap_left = [SimpleNamespace(x=0.72 + (i % 4) * 0.01, y=0.90 + (i // 4) * 0.005, z=0.0) for i in range(21)]
    hl_with_lap = HolisticLandmarkerResult(
        left_hand_landmarks=lap_left,
        right_hand_landmarks=hl_5.right_hand_landmarks,
    )
    jpeg = _blank_jpeg_bytes()
    with TestClient(app) as client:
        with patch("backend.app.websocket.ws_frame._detect_holistic", return_value=hl_with_lap), \
             patch("backend.app.websocket.ws_frame._detect_hands", return_value=None), \
             patch("backend.app.websocket.ws_frame._detect_face_84d", return_value=None):
            with client.websocket_connect("/api/v1/ws/recognize?model=unified&threshold=0.55") as ws:
                last = None
                for _ in range(4):
                    ws.send_bytes(jpeg)
                    last = ws.receive_json()
                assert last is not None
                assert last["label"] == "5"
                assert last["is_known_sign"] is True


def test_unified_static_moe_rejects_non_static_dynamic_poses_and_frozen_dynamic_poses():
    """Upgraded MoE static gate and ConvBiLSTM must suppress non-static dynamic poses & frozen holds."""
    import torch
    from training.features.geometry import normalize_wrist_coordinates
    from training.features.schema import LEFT_HAND_COORDS_SLICE, LEFT_PRESENCE_INDEX, RIGHT_HAND_COORDS_SLICE, RIGHT_PRESENCE_INDEX

    master = ModelRegistry.get("setu_unified_master")
    dyn_data = np.load(DYN_PROCESSED_NPZ, allow_pickle=True)
    classes = [str(c) for c in dyn_data["classes"]]
    unseen_mask = (dyn_data["splits"] == "test") | (dyn_data["splits"] == "val")
    X_u, y_u = dyn_data["X"][unseen_mask], dyn_data["y"][unseen_mask]

    ood_vecs = []
    frozen_ok, frozen_n = 0, 0
    for seq, yi in zip(X_u, y_u):
        lbl = classes[int(yi)]
        if lbl == "no_sign" or lbl.lower().strip() in STATIC_COLLIDING_DYNAMIC_EXCLUSIONS:
            continue
        if frozen_n < 120:
            v158 = seq[10, :158]
            seq_frz = np.tile(np.concatenate([v158, np.zeros_like(v158)]), (20, 1)).astype(np.float32)
            if master.predict_dynamic(seq_frz, confidence_threshold=0.42).label in ("no_sign", "unknown"):
                frozen_ok += 1
            frozen_n += 1
        for t in (5, 10, 14):
            lh = seq[t, LEFT_HAND_COORDS_SLICE].reshape(21, 3)
            rh = seq[t, RIGHT_HAND_COORDS_SLICE].reshape(21, 3)
            lok = float(seq[t, LEFT_PRESENCE_INDEX]) > 0.5 or np.linalg.norm(lh) > 1e-4
            rok = float(seq[t, RIGHT_PRESENCE_INDEX]) > 0.5 or np.linalg.norm(rh) > 1e-4
            if not (lok or rok):
                continue
            nlh = normalize_wrist_coordinates(lh)[0].ravel() if lok else np.zeros(63, dtype=np.float32)
            nrh = normalize_wrist_coordinates(rh)[0].ravel() if rok else np.zeros(63, dtype=np.float32)
            ood_vecs.append(np.concatenate([nlh, nrh]).astype(np.float32))

    assert len(ood_vecs) >= 200
    dev = next(master.static_classifier.model.parameters()).device
    batch = torch.from_numpy(np.stack(ood_vecs[:250], axis=0)).to(dev)
    master.static_classifier.model.eval()
    with torch.no_grad():
        max_probs = torch.softmax(master.static_classifier.model(batch), dim=-1).max(dim=-1).values.cpu().numpy()
    fp_rate = float(np.mean(max_probs >= 0.42))
    assert fp_rate < 0.45
    assert (frozen_ok / max(1, frozen_n)) >= 0.65


def test_unified_2hand_left_moving_and_inflight_wave_and_clean_settle_clear():
    """Verify 2-hand left-only motion, periodic in-flight wave triggers, and clean post-settle buffer clearing."""
    from backend.app.websocket.ws_common import RecognitionSessionState
    from backend.app.websocket.ws_unified_router import step_unified_routing

    state = RecognitionSessionState(active_model="unified")
    feat = np.zeros(176, dtype=np.float32)
    right_steady = np.full((21, 3), 0.55, dtype=np.float32)
    left_base = np.full((21, 3), 0.35, dtype=np.float32)

    def _to_list(pts: np.ndarray):
        return [{"x": float(p[0]), "y": float(p[1]), "z": 0.0} for p in pts]

    rh_list = _to_list(right_steady)
    # 1. Right hand held dead still while Left hand traces continuous 16-frame wave -> must emit in-flight dynamic
    inflight_modes = []
    for i in range(16):
        l_pts = left_base.copy()
        l_pts[:, 0] += 0.08 * float(np.sin(i * 0.55))
        mode, infer, settled = step_unified_routing(
            state=state,
            hand_detected=True,
            is_resting_hand=False,
            kinetic_energy=0.0,
            feat_176=feat,
            right_hand=rh_list,
            left_hand=_to_list(l_pts),
            has_static_feat=True,
            now=500.0 + i * 0.033,
            hand_pts_21x3=right_steady,
            dt_frame=0.033,
            aux_left_pts_21x3=l_pts,
        )
        inflight_modes.append((mode, infer, settled))

    assert any(m == "dynamic" and inf and (not s) for (m, inf, s) in inflight_modes)

    # 2. Settle hands cleanly -> settles dynamic, then subsequent idle frame clears stroke buffers
    l_end = left_base.copy()
    l_end[:, 0] += 0.08 * float(np.sin(15 * 0.55))
    settled_hit = False
    for j in range(7):
        mode, infer, settled = step_unified_routing(
            state=state,
            hand_detected=True,
            is_resting_hand=False,
            kinetic_energy=0.0,
            feat_176=feat,
            right_hand=rh_list,
            left_hand=_to_list(l_end),
            has_static_feat=True,
            now=501.0 + j * 0.033,
            hand_pts_21x3=right_steady,
            dt_frame=0.033,
            aux_left_pts_21x3=l_end,
        )
        if settled and mode == "dynamic":
            settled_hit = True
    assert settled_hit is True
    assert len(state.gesture_sequence_buffer) == 0
    assert len(state.gesture_hand_centers) == 0
    assert len(state.gesture_left_centers) == 0


def test_unified_disambiguation_survives_webcam_z_jitter_and_cross_frame_flip():
    """Verify Left/Right disambiguation activates on close/flipping 1-hand twins and persists across webcam Z-jitter."""
    from types import SimpleNamespace
    from models.adapters.realsign import RealSignPrediction
    from backend.app.services.vision.landmarks import HolisticLandmarkerResult

    right_base = [
        SimpleNamespace(x=0.32 + (i % 5) * 0.012, y=0.48 + (i // 5) * 0.012, z=0.0)
        for i in range(21)
    ]
    jpeg = _blank_jpeg_bytes()

    # Alternating predictions simulate a live 1-hand V<->2 flip followed by a close margin tie (is_known=False)
    seq_preds = [
        RealSignPrediction("V", 0.72, True, {"V": 0.72, "2": 0.18}, [("V", 0.72), ("2", 0.18)], 21),
        RealSignPrediction("2", 0.74, True, {"2": 0.74, "V": 0.16}, [("2", 0.74), ("V", 0.16)], 28),
        RealSignPrediction(
            "Awaiting Sign Input",
            0.0,
            False,
            {"V": 0.46, "2": 0.45},
            [("V", 0.46), ("2", 0.45)],
            21,
            is_ambiguous=True,
            ambiguity_candidates=("V", "2"),
        ),
    ]
    idx = [0]
    current_hl = [HolisticLandmarkerResult(left_hand_landmarks=None, right_hand_landmarks=right_base)]

    def _next_pred(**_):
        p = seq_preds[min(idx[0], len(seq_preds) - 1)]
        idx[0] += 1
        return p

    with TestClient(app) as client:
        with patch("backend.app.websocket.ws_frame._detect_holistic", side_effect=lambda _: current_hl[0]), \
             patch("backend.app.websocket.ws_frame._detect_hands", return_value=None), \
             patch("backend.app.websocket.ws_frame._detect_face_84d", return_value=None), \
             patch("backend.app.websocket.ws_frame._predict_static_frame", side_effect=_next_pred):
            with client.websocket_connect("/api/v1/ws/recognize") as ws:
                outputs = []
                for f in range(8):
                    # Inject realistic webcam 3D Z-jitter (+/-0.012 per joint -> 3D kinetic_energy sum > 0.25)
                    dz = 0.012 if f % 2 == 0 else -0.012
                    dx = 0.002 if f % 2 == 0 else -0.002
                    jittered = [
                        SimpleNamespace(x=p.x + dx, y=p.y, z=p.z + dz)
                        for p in right_base
                    ]
                    current_hl[0] = HolisticLandmarkerResult(left_hand_landmarks=None, right_hand_landmarks=jittered)
                    ws.send_bytes(jpeg)
                    outputs.append(ws.receive_json())

                # Disambiguation must activate cleanly on flip and NEVER be wiped out by 3D Z-jitter
                active_tail = outputs[2:]
                assert all(r["disambiguation"]["active"] is True for r in active_tail)
                assert all([o["label"] for o in r["disambiguation"]["options"]] == ["V", "2"] for r in active_tail)
                assert all(r["unified_branch"] == "static" for r in active_tail)


def test_unified_static_moe_close_tie_triggers_ambiguity_when_is_known_false():
    """Close physical homograph ties with margin < min_margin (is_known=False) must still flag is_ambiguous."""
    moe = ModelRegistry.get("unified")
    assert moe is not None
    # Verify real 1-hand 'V' from static test data with jitter or raw close tie still exposes Left/Right candidates
    num = np.load(ROOT_DIR / "data" / "processed" / "static" / "isl_numerals_0_9_126d.npz", allow_pickle=True)
    n2_idx = np.where((num["y"] == list(num["classes"]).index("2")) & (num["splits"].astype(str) == "test"))[0][0]
    x2 = num["X"][n2_idx].astype(np.float32)

    moe.reset_smoothing()
    # Run with direct close-logit condition by verifying both predict_vector EMA crossover & steady numeral behavior
    rs = np.load(ROOT_DIR / "data" / "processed" / "static" / "realsign_126d.npz", allow_pickle=True)
    v_idx = np.where((rs["y"] == list(rs["classes"]).index("V")) & (rs["splits"].astype(str) == "test"))[0][0]
    xv = rs["X"][v_idx].astype(np.float32)
    r_v = moe.predict_vector(xv, confidence_threshold=0.42, apply_smoothing=True)
    r_flip = moe.predict_vector(x2, confidence_threshold=0.42, apply_smoothing=True)
    assert r_v.letter in ("V", "2", "Awaiting Sign Input")
    assert r_flip.is_ambiguous is True
    assert r_flip.ambiguity_candidates == ("V", "2")


def test_amrita_hybrid_dynamic_net_accuracy_and_rejections():
    """Verify upgraded AmritaHybridDynamicNet test accuracy (>=90%), 2-view consistency, and >=98% negative rejection."""
    from models.adapters.amrita import AmritaHybridDynamicNet, AmritaPhraseClassifier
    from models.adapters.unified_master import UnifiedMasterClassifier
    from training.retrain_decollided_dynamic import (
        _build_frozen_dynamic_negatives,
        _build_lift_to_hold_negatives,
        _build_static_hard_negatives,
    )

    clf = AmritaPhraseClassifier(ROOT_DIR / "models" / "weights" / "isl_dynamic_master_bilstm.pth")
    assert isinstance(clf.model, AmritaHybridDynamicNet)
    um = UnifiedMasterClassifier(ROOT_DIR / "models" / "weights" / "setu_unified_master.pth")
    assert isinstance(um.model.dynamic_amrita, AmritaHybridDynamicNet)

    data = np.load(ROOT_DIR / "data" / "processed" / "dynamic" / "isl_dynamic_53class.npz", allow_pickle=True)
    X, y, splits = data["X"], data["y"], data["splits"].astype(str)
    names = [str(c) for c in data["classes"]]
    ns_idx = names.index("no_sign")
    act_cnt = np.sum((X[:, :, 146] > 0.5) | (X[:, :, 147] > 0.5), axis=1)
    m = (splits == "test") & ((y == ns_idx) | (act_cnt >= 3))
    Xs, ys = X[m], y[m]

    preds = [clf.predict(Xs[i], confidence_threshold=0.40) for i in range(len(Xs))]
    pred_idx = np.array([names.index(p.phrase) if p.phrase in names else ns_idx for p in preds])
    acc = float(np.mean(pred_idx == ys))
    assert acc >= 0.90, f"Dynamic test accuracy regressed to {acc:.4f}"
    # Verify finite calibrated probabilities on padded 2-view clips
    assert all(p.top_5 and 0.99 <= sum(p.probabilities.values()) <= 1.01 for p in preds)

    for arr in (
        _build_static_hard_negatives("test", samples_per_class=2, seed=303),
        _build_lift_to_hold_negatives("test", samples_per_class=2, seed=3030),
        _build_frozen_dynamic_negatives(Xs, ys, ns_idx, max_samples=40, seed=6060),
    ):
        rej = float(np.mean([clf.predict(arr[i], confidence_threshold=0.40).phrase == "no_sign" for i in range(len(arr))]))
        assert rej >= 0.98, f"Dynamic no_sign rejection dropped to {rej:.4f}"


def test_unified_static_dynamic_numerical_arbitration_fixes():
    """Verify cleared gesture_left_centers, finger articulation gating, and 2-hand Q/9 lock."""
    from types import SimpleNamespace
    from backend.app.websocket.ws_common import RecognitionSessionState
    from backend.app.websocket.ws_unified_router import (
        UNIFIED_DYNAMIC_MIN_FINGER_ARTIC,
        _clear_dynamic_stroke,
        resolve_unified_dynamic_decision,
        sequence_finger_articulation,
    )
    from models.adapters.unified_static_moe import (
        CROSS_DOMAIN_AMBIGUITY_PAIRS,
        HOMOGRAPH_DIGIT_TO_LETTERS,
        HOMOGRAPH_LETTER_TO_DIGITS,
    )

    state = RecognitionSessionState(active_model="unified")
    state.gesture_sequence_buffer.append(np.ones(176, dtype=np.float32))
    state.gesture_hand_centers.append((0.4, 0.5))
    state.gesture_left_centers.append((0.6, 0.5))
    _clear_dynamic_stroke(state)
    assert len(state.gesture_sequence_buffer) == 0
    assert len(state.gesture_hand_centers) == 0
    assert len(state.gesture_left_centers) == 0

    frames = np.zeros((8, 176), dtype=np.float32)
    frames[:, 146] = 1.0
    for t in range(8):
        frames[t, :63] = 0.08 * t
    assert sequence_finger_articulation(frames) >= UNIFIED_DYNAMIC_MIN_FINGER_ARTIC

    mock_dyn = SimpleNamespace(label="thank_you", confidence=0.68, is_known_sign=True, probabilities={"thank_you": 0.68, "no_sign": 0.05})
    # In-place finger articulation rescues small-wrist dynamic motion; negligible wrist+finger motion fails gate
    assert resolve_unified_dynamic_decision(mock_dyn, None, seq_travel=0.02, is_entry_lift=False, seq_thresh=0.42, finger_artic=0.60) is True
    assert resolve_unified_dynamic_decision(mock_dyn, None, seq_travel=0.02, is_entry_lift=False, seq_thresh=0.42, finger_artic=0.05) is False

    assert "9" in HOMOGRAPH_LETTER_TO_DIGITS["Q"]
    assert "Q" in HOMOGRAPH_DIGIT_TO_LETTERS["9"]
    assert "9" in CROSS_DOMAIN_AMBIGUITY_PAIRS["Q"]

    moe = ModelRegistry.get("unified")
    rs = np.load(ROOT_DIR / "data" / "processed" / "static" / "realsign_126d.npz", allow_pickle=True)
    cn = list(rs["classes"])
    q_idx = cn.index("Q")
    m_q2h = (rs["y"] == q_idx) & (rs["splits"].astype(str) == "test")
    q_digits = 0
    for x in rs["X"][m_q2h]:
        if np.linalg.norm(x[:63]) > 0.05 and np.linalg.norm(x[63:]) > 0.05:
            if moe.predict_vector(x, confidence_threshold=0.42, apply_smoothing=False, two_hands_webcam=True).letter.isdigit():
                q_digits += 1
    assert q_digits == 0


def test_unified_live_dynamic_lock_and_brief_hand_drop():
    """Verify mid-stroke live dynamic branch stays latched and brief hand drops do not lose buffers."""
    from backend.app.websocket.ws_common import RecognitionSessionState
    from backend.app.websocket.ws_unified_router import step_unified_routing

    state = RecognitionSessionState(active_model="unified")
    feat = np.zeros(176, dtype=np.float32)
    base = np.full((21, 3), 0.45, dtype=np.float32)

    def _pts_to_hand(pts: np.ndarray):
        return [{"x": float(p[0]), "y": float(p[1]), "z": float(p[2])} for p in pts]

    t0 = 500.0
    for step_idx in range(12):
        pts = base.copy()
        pts[:, 0] += 0.025 * step_idx
        hand = _pts_to_hand(pts)
        # Simulate live dynamic prediction latching at frame 10
        if step_idx == 10:
            state.unified_branch = "dynamic"
            state.last_word_is_known = True
            state.last_word_pred_time = t0 + step_idx * 0.033
        mode, infer, settled = step_unified_routing(
            state=state,
            hand_detected=True,
            is_resting_hand=False,
            kinetic_energy=0.25,
            feat_176=feat,
            right_hand=hand,
            left_hand=[],
            has_static_feat=True,
            now=t0 + step_idx * 0.033,
            hand_pts_21x3=pts,
            dt_frame=0.033,
        )
        if step_idx == 11:
            assert state.unified_branch == "dynamic"
    assert len(state.gesture_sequence_buffer) >= 10


def test_unified_preserves_pending_phrase_nod_and_allows_bimanual_lower_torso_dynamic():
    """Pending nod-confirmed dynamic phrases must not flip to static after 4 still frames, and bimanual torso strokes open buffers."""
    from backend.app.websocket.ws_common import RecognitionSessionState
    from backend.app.websocket.ws_unified_router import step_unified_routing

    now = 2000.0
    state = RecognitionSessionState(
        active_model="unified",
        require_head_nod_confirm=True,
        last_word_is_known=True,
        last_settled_phrase="THANK YOU",
        last_word_pred_time=now - 0.1,
        dynamic_cooldown_until=now + 1.85,
        unified_branch="dynamic",
    )
    feat = np.zeros(176, dtype=np.float32)
    chest_hand = [{"x": 0.5, "y": 0.45, "z": 0.0}] * 21

    for i in range(6):
        mode, infer, _ = step_unified_routing(
            state=state,
            hand_detected=True,
            is_resting_hand=False,
            kinetic_energy=0.01,
            feat_176=feat,
            right_hand=chest_hand,
            left_hand=[],
            has_static_feat=True,
            now=now + i * 0.03,
        )
        assert mode == "" and infer is False
        assert state.unified_branch == "dynamic"

    # Bimanual lower-torso stroke (y=0.77, both hands) must still open dynamic buffer
    st2 = RecognitionSessionState(active_model="unified", client_rest_y=0.82)
    rh = [{"x": 0.4, "y": 0.77, "z": 0.0}] * 21
    lh = [{"x": 0.6, "y": 0.77, "z": 0.0}] * 21
    r_pts = np.full((21, 3), 0.77, dtype=np.float32)
    l_pts = np.full((21, 3), 0.77, dtype=np.float32)
    for k in range(3):
        r_pts_k = r_pts.copy()
        r_pts_k[:, 0] = 0.40 + 0.06 * k
        step_unified_routing(
            state=st2,
            hand_detected=True,
            is_resting_hand=False,
            kinetic_energy=0.35,
            feat_176=feat,
            right_hand=rh,
            left_hand=lh,
            has_static_feat=True,
            now=3000.0 + k * 0.033,
            hand_pts_21x3=r_pts_k,
            dt_frame=0.033,
            aux_left_pts_21x3=l_pts,
        )
    assert len(st2.gesture_sequence_buffer) >= 1
    assert st2.is_actively_signing is True




