"""End-to-end verification tests for SETU's Facial Expression Meaning-Shift pipeline."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import onnxruntime as ort
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.nlp.accumulator import SentenceAccumulator
from backend.app.services.nlp.indic_transformer import indic_transformer
from backend.app.services.nlp.syntax_transformer import syntax_transformer
from models.adapters.facial_nmm import FacialExpressionClassifier, FacialMeaningTracker
from models.registry import ModelRegistry
from training.features.facial_geometry import (
    BLENDSHAPE_DIM,
    FACIAL_FEATURE_DIM,
    FACIAL_INTENT_CLASSES,
    extract_facial_84d,
    extract_facial_geometry_32d,
)


def _sample_landmarks(tilt: float = 0.0, scale: float = 1.0, offset: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    rng = np.random.default_rng(123)
    lms = rng.normal(0.5, 0.06, size=(468, 3)).astype(np.float32)
    lms[33] = [0.40, 0.40, 0.0]
    lms[263] = [0.60, 0.40, 0.0]
    lms[168] = [0.50, 0.40, 0.0]
    # Apply scale around 0.5, rotation by tilt, then shift
    c, s = float(np.cos(tilt)), float(np.sin(tilt))
    px = (lms[:, 0] - 0.5) * scale
    py = (lms[:, 1] - 0.5) * scale
    lms[:, 0] = 0.5 + (px * c - py * s) + offset[0]
    lms[:, 1] = 0.5 + (px * s + py * c) + offset[1]
    lms[:, 2] *= scale
    return lms


def test_facial_84d_invariance_and_zero_safety():
    z = extract_facial_84d(None, None)
    assert z.shape == (FACIAL_FEATURE_DIM,)
    assert np.all(z == 0.0)

    base = _sample_landmarks(tilt=0.0, scale=1.0)
    scaled_tilted = _sample_landmarks(tilt=0.18, scale=1.45, offset=(0.09, -0.05))
    mirrored = scaled_tilted.copy()
    mirrored[:, 0] = 1.0 - mirrored[:, 0]

    g_base = extract_facial_geometry_32d(base)
    g_st = extract_facial_geometry_32d(scaled_tilted)
    g_mirr = extract_facial_geometry_32d(mirrored)
    assert np.max(np.abs(g_base - g_st)) < 1e-5
    assert np.max(np.abs(g_st[:28] - g_mirr[:28])) < 1e-5

    bs1 = extract_facial_84d(base, {"mouthSmileLeft": 0.9, "mouthSmileRight": 0.1})
    bs2 = extract_facial_84d(mirrored, {"mouthSmileLeft": 0.1, "mouthSmileRight": 0.9})
    assert np.isclose(bs1[44], 0.5) and np.isclose(bs1[45], 0.8)
    assert np.max(np.abs(bs1[:BLENDSHAPE_DIM] - bs2[:BLENDSHAPE_DIM])) < 1e-6


def test_trained_checkpoint_registry_and_onnx_parity():
    pth_path = Path("models/weights/facial_expression_mlp.pth")
    onnx_path = Path("frontend/public/models/facial_expression.onnx")
    npz_path = Path("data/processed/facial/facial_nmm_84d.npz")
    assert pth_path.exists()
    assert onnx_path.exists()
    assert npz_path.exists()

    clf = ModelRegistry.get("facial_expression_nmm")
    assert isinstance(clf, FacialExpressionClassifier)
    assert clf.is_loaded
    assert clf.population_neutral_mean is not None

    data = np.load(npz_path, allow_pickle=False)
    X_sample = data["X_test"][:128].astype(np.float32)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_logits = sess.run(["logits"], {"input": X_sample})[0]
    onnx_preds = np.argmax(onnx_logits, axis=-1)

    py_preds = [clf.predict_vector(X_sample[i]).raw_class_idx for i in range(len(X_sample))]
    assert np.array_equal(onnx_preds, np.asarray(py_preds))


def test_personal_neutral_calibration_and_sign_window_gating():
    clf = FacialExpressionClassifier()
    tracker = FacialMeaningTracker(lock_threshold=0.55, min_hold_frames=4)

    # Mock a subject baseline and verify calibration keeps resting baseline classified cleanly
    data = np.load("data/processed/facial/facial_nmm_84d.npz", allow_pickle=False)
    neutral_samples = data["X_test"][data["y_test"] == 0]
    happy_samples = data["X_test"][data["y_test"] == 2]
    assert len(neutral_samples) > 0 and len(happy_samples) > 0

    base_vec = neutral_samples[0]
    tracker.set_baseline(base_vec)
    assert tracker.baseline_84d is not None

    # Hands in subtitle rest zone (hands_active=False) must NOT trigger or lock an intent
    for _ in range(8):
        intent, _, _, _ = tracker.update(clf, happy_samples[0], hands_active=False)
    assert intent == "neutral"

    # With hands active across confident happy frames, tracker locks happy_polite cleanly
    happy_strong = max(happy_samples[:30], key=lambda x: clf.predict_vector(x).probabilities.get("happy_polite", 0.0))
    for _ in range(10):
        intent, conf, _, _ = tracker.update(clf, happy_strong, hands_active=True)
    assert intent == "happy_polite"
    assert conf >= 0.55

    # Switching to Literal Only immediately yields neutral without clearing buffer
    tracker.meaning_mode = "literal"
    lit_intent, _, _, _ = tracker.update(clf, happy_strong, hands_active=True)
    assert lit_intent == "neutral"


def test_six_distinct_meanings_for_identical_glosses():
    gloss = ["ME", "WATER", "WANT"]
    en_outputs = {intent: syntax_transformer.transform(gloss, facial_intent=intent) for intent in FACIAL_INTENT_CLASSES}
    assert len(set(en_outputs.values())) == len(FACIAL_INTENT_CLASSES), en_outputs
    assert en_outputs["neutral"] == "I want some water."
    assert en_outputs["question_surprise"].endswith("?") and "want some water" in en_outputs["question_surprise"].lower()
    assert "please" in en_outputs["happy_polite"].lower()
    assert "not" not in en_outputs["angry_negation"].lower() and en_outputs["angry_negation"].endswith("!")
    assert "urgent" in en_outputs["distress_pain"].lower() and en_outputs["distress_pain"].endswith("!")
    assert "sorry" in en_outputs["sad_unwell"].lower()

    # Isolated fingerspelled/signed word like 'CAT' must NEVER have its literal meaning inverted
    for toks in (["CAT"], ["C", "A", "T"]):
        for intent in FACIAL_INTENT_CLASSES:
            word_out = syntax_transformer.transform(toks, facial_intent=intent)
            assert "cat" in word_out.lower()
            assert "not" not in word_out.lower()
            assert "not feeling well" not in word_out.lower()

    # Request sentence 'CAN I GET WATER' receives emotion tone while preserving core request
    req = ["CAN", "I", "GET", "WATER"]
    assert syntax_transformer.transform(req, facial_intent="neutral") == "Can I get some water?"
    assert syntax_transformer.transform(req, facial_intent="happy_polite") == "Please, can I get some water?"
    assert "not" not in syntax_transformer.transform(req, facial_intent="angry_negation").lower()
    sad_req = syntax_transformer.transform(req, facial_intent="sad_unwell")
    assert "can i get some water" in sad_req.lower() and "not feeling well" not in sad_req.lower()

    # Verify Indic SOV meanings also stay distinct across intents
    for lang in ("hi", "ta", "te", "kn", "ml"):
        ind_outputs = {
            intent: indic_transformer.translate(gloss, lang=lang, facial_intent=intent)
            for intent in FACIAL_INTENT_CLASSES
        }
        assert len(set(ind_outputs.values())) == len(FACIAL_INTENT_CLASSES), (lang, ind_outputs)

    # Verify Accumulator propagates facial_intent dynamically
    acc = SentenceAccumulator()
    acc.add_token("ME", token_type="phrase")
    acc.add_token("WATER", token_type="phrase")
    acc.add_token("WANT", token_type="phrase")
    acc.update_facial_intent("question_surprise", 0.91, "Raised eyebrows")
    out = acc.translate_sentence(async_neural=False)
    assert out.endswith("?")
    assert acc.translated_indic["hi"].endswith("?")


def test_nlp_translate_and_ws_facial_controls():
    client = TestClient(app)

    # HTTP /api/v1/nlp/translate respects facial_intent across all 6 modes
    seen = set()
    for intent in FACIAL_INTENT_CLASSES:
        resp = client.post(
            "/api/v1/nlp/translate",
            json={"tokens": ["ME", "WATER", "WANT"], "facial_intent": intent},
        )
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["facial_intent"] == intent
        seen.add(payload["fluent_english"])
    assert len(seen) == len(FACIAL_INTENT_CLASSES)

    # WebSocket control actions: accept_prediction -> override_facial_intent -> set_facial_meaning_mode
    with client.websocket_connect("/api/v1/ws/recognize") as ws:
        ws.send_json({"action": "accept_prediction", "phrase": "WATER"})
        ws.receive_json()

        ws.send_json({"action": "override_facial_intent", "intent": "distress_pain"})
        info = ws.receive_json()
        assert info["facial_intent"] == "distress_pain"
        assert "urgent" in info["translated_text"].lower()

        ws.send_json({"action": "set_facial_meaning_mode", "mode": "literal"})
        lit = ws.receive_json()
        assert lit["facial_meaning_mode"] == "literal"
        assert lit["facial_intent"] == "neutral"


def test_ws_passive_live_emotion_badge_updates_without_locking_sentence_grammar():
    """Passive facial emotion updates facial_emotion even with hands lowered while keeping sentence grammar neutral."""
    from unittest.mock import patch
    import cv2
    from backend.app.services.vision.landmarks import HolisticLandmarkerResult

    data = np.load(Path("data/processed/facial/facial_nmm_84d.npz"), allow_pickle=False)
    happy_idx = FACIAL_INTENT_CLASSES.index("happy_polite")
    clf = FacialExpressionClassifier()
    happy_vec = None
    for vec in data["X_test"][data["y_test"] == happy_idx][:30]:
        pred = clf.predict_vector(vec)
        if pred.intent == "happy_polite" and pred.confidence >= 0.70:
            happy_vec = np.asarray(vec, dtype=np.float32)
            break
    assert happy_vec is not None

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok

    with TestClient(app) as client:
        with patch("backend.app.websocket.ws_frame._detect_holistic", return_value=HolisticLandmarkerResult()), \
             patch("backend.app.websocket.ws_frame._detect_hands", return_value=None), \
             patch("backend.app.websocket.ws_frame._detect_face_84d", return_value=happy_vec):
            with client.websocket_connect("/api/v1/ws/recognize") as ws:
                ws.send_bytes(buf.tobytes())
                pkt = ws.receive_json()
                assert pkt["hand_detected"] is False
                assert pkt["facial_intent"] == "neutral"
                assert pkt["facial_emotion"]["intent"] == "happy_polite"
                assert pkt["facial_emotion"]["confidence"] >= 0.70

                # Even frame preserves smoothed state instead of corrupting with zero blendshapes
                ws.send_bytes(buf.tobytes())
                pkt2 = ws.receive_json()
                assert pkt2["facial_intent"] == "neutral"
                assert pkt2["facial_emotion"]["intent"] == "happy_polite"


def test_vit_vision_ensemble_and_passive_smoothing():
    """Pretrained ViT+VisionNet multimodal fusion and passive EMA smoothing block transient weak spikes."""
    from types import SimpleNamespace
    import torch
    from models.adapters.facial_nmm import crop_face_from_landmarks

    clf = FacialExpressionClassifier(device="cuda" if torch.cuda.is_available() else "cpu")
    assert clf.vit_is_loaded

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[50:190, 90:230] = (140, 175, 200)
    lms = [SimpleNamespace(x=0.35 + (i % 6) * 0.05, y=0.32 + (i // 6) * 0.08) for i in range(24)]
    crop = crop_face_from_landmarks(frame, lms, img_size=clf.vit_img_size)
    assert crop is not None and crop.shape == (clf.vit_img_size, clf.vit_img_size, 3)

    # Passive tracker suppresses brief single-frame weak non-neutral jitter
    tracker = FacialMeaningTracker()
    class _SeqClf:
        vision_is_loaded = True
        vit_is_loaded = False
        def __init__(self):
            self.seq = [
                {"neutral": 0.85, "sad_unwell": 0.15},
                {"neutral": 0.48, "sad_unwell": 0.52},
                {"neutral": 0.80, "sad_unwell": 0.20},
            ]
            self.idx = 0
        def predict_multimodal(self, vec_84d, face_bgr=None, baseline_84d=None):
            from models.adapters.facial_nmm import FacialExpressionPrediction
            p = {c: 0.0 for c in FACIAL_INTENT_CLASSES}
            p.update(self.seq[min(self.idx, len(self.seq) - 1)])
            self.idx += 1
            best = max(p, key=p.get)
            return FacialExpressionPrediction(best, p[best], p, best, FACIAL_INTENT_CLASSES.index(best), best != "neutral")

    mock_clf = _SeqClf()
    for _ in range(3):
        intent, _, _ = tracker.update_passive(mock_clf, None, face_bgr=crop)
    assert intent == "neutral"


def test_eye_aligned_crop_and_joint_fusion_onnx(tmp_path):
    """Eye-aligned 192x192 crop handles 468 tilted landmarks and FacialJointFusionNet dual-input ONNX matches PyTorch."""
    import math
    from types import SimpleNamespace
    import torch
    from models.adapters.facial_nmm import FACIAL_VISION_IMG_SIZE, FacialJointFusionNet, crop_face_from_landmarks

    assert FACIAL_VISION_IMG_SIZE == 192
    frame = np.full((280, 280, 3), 128, dtype=np.uint8)
    # Build 468 landmarks centered at (0.5, 0.5) tilted by +18 degrees
    lms = [SimpleNamespace(x=0.5, y=0.5) for _ in range(468)]
    ang = math.radians(18.0)
    dx, dy = math.cos(ang), math.sin(ang)
    # Left eye inner/outer (33, 133) and right eye inner/outer (362, 263)
    lms[33] = SimpleNamespace(x=0.5 - 0.14 * dx, y=0.45 - 0.14 * dy)
    lms[133] = SimpleNamespace(x=0.5 - 0.08 * dx, y=0.45 - 0.08 * dy)
    lms[362] = SimpleNamespace(x=0.5 + 0.08 * dx, y=0.45 + 0.08 * dy)
    lms[263] = SimpleNamespace(x=0.5 + 0.14 * dx, y=0.45 + 0.14 * dy)
    lms[1] = SimpleNamespace(x=0.5, y=0.32)
    lms[2] = SimpleNamespace(x=0.5, y=0.66)

    crop = crop_face_from_landmarks(frame, lms, img_size=FACIAL_VISION_IMG_SIZE)
    assert crop is not None and crop.shape == (192, 192, 3)

    net = FacialJointFusionNet(num_classes=6, dropout=0.0, vec_dim=84).eval()
    onnx_out = tmp_path / "joint_test.onnx"
    dummy_rgb = torch.randn(1, 3, 192, 192, dtype=torch.float32)
    dummy_vec = torch.zeros(1, 84, dtype=torch.float32)
    torch.onnx.export(
        net,
        (dummy_rgb, dummy_vec),
        str(onnx_out),
        input_names=["rgb_face", "vec_84d"],
        output_names=["logits"],
        opset_version=14,
    )

    clf = FacialExpressionClassifier(vision_model_path=onnx_out, vit_model_id="")
    assert clf.vision_is_loaded and clf._vision_is_joint

    probe_vec = np.linspace(-0.2, 0.2, 84, dtype=np.float32)
    probs_ort = clf._predict_vision_probs(crop, vec_84d=probe_vec)
    assert probs_ort is not None and abs(float(np.sum(probs_ort)) - 1.0) < 1e-4

    rgb_t = torch.from_numpy((crop[:, :, ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1)).unsqueeze(0)
    with torch.no_grad():
        logits_pt = net(rgb_t, torch.from_numpy(probe_vec).unsqueeze(0))
        probs_pt = torch.softmax(logits_pt, dim=-1).squeeze(0).numpy()
    assert float(np.max(np.abs(probs_ort - probs_pt))) < 1e-4

    pred = clf.predict_multimodal(probe_vec, face_bgr=crop)
    assert pred.intent in FACIAL_INTENT_CLASSES and 0.0 <= pred.confidence <= 1.0
