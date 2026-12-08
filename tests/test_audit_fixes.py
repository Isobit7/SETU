import inspect
import math
from typing import Dict

import numpy as np
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.nlp import indic_transformer, neural_translator, syntax_transformer
from backend.app.services.vision.non_manual_markers import NonManualMarkerDetector
from models.adapters.realsign import RealSignClassifier


def _make_face(nose_x: float, nose_y: float) -> np.ndarray:
    """Builds a neutral 468x3 MediaPipe face array with realistic ear/forehead/chin anchors."""
    face = np.zeros((468, 3), dtype=np.float32)
    face[NonManualMarkerDetector.FOREHEAD] = [0.50, 0.30, 0.0]
    face[NonManualMarkerDetector.CHIN] = [0.50, 0.70, 0.0]
    face[NonManualMarkerDetector.LEFT_FACE] = [0.40, 0.50, 0.0]
    face[NonManualMarkerDetector.RIGHT_FACE] = [0.60, 0.50, 0.0]
    face[NonManualMarkerDetector.LEFT_EYE_TOP] = [0.45, 0.44, 0.0]
    face[NonManualMarkerDetector.RIGHT_EYE_TOP] = [0.55, 0.44, 0.0]
    face[NonManualMarkerDetector.LEFT_EYEBROW] = [0.45, 0.42, 0.0]
    face[NonManualMarkerDetector.RIGHT_EYEBROW] = [0.55, 0.42, 0.0]
    face[NonManualMarkerDetector.NOSE_TIP] = [nose_x, nose_y, -0.02]
    return face


def test_nmm_single_nod_does_not_double_fire_at_realtime_fps(monkeypatch):
    """Single 0.95s real-time nod across 5/15/30 FPS fires nod exactly once (no bounce double-fire)."""
    for fps in (5, 15, 30):
        detector = NonManualMarkerDetector()
        now_box = [100.0]
        monkeypatch.setattr("backend.app.services.vision.non_manual_markers.time.time", lambda: now_box[0])

        total_frames = int(fps * 1.4)
        dt = 1.0 / fps
        gestures = []
        for idx in range(total_frames):
            t = idx * dt
            # Single clean down-then-up nod inside 0..0.95s, then still
            if t <= 0.95:
                dy = 0.065 * math.sin(math.pi * (t / 0.95))
            else:
                dy = 0.0
            face = _make_face(0.50, 0.50 + dy)
            res = detector.detect(face)
            if res.head_gesture != "none":
                gestures.append(res.head_gesture)
            now_box[0] += dt

        assert gestures.count("nod") == 1, f"Expected 1 nod at {fps} FPS, got {gestures}"
        assert gestures.count("shake") == 0


def test_nmm_single_shake_and_jitter_rejection(monkeypatch):
    """Horizontal shake triggers shake once; low-amplitude jitter triggers nothing."""
    now_box = [200.0]
    monkeypatch.setattr("backend.app.services.vision.non_manual_markers.time.time", lambda: now_box[0])
    detector = NonManualMarkerDetector()

    # Jitter test (30 frames, tiny +-0.003 noise)
    jitter_gestures = []
    for i in range(30):
        face = _make_face(0.50 + 0.002 * ((-1) ** i), 0.50 + 0.002 * ((-1) ** (i + 1)))
        res = detector.detect(face)
        if res.head_gesture != "none":
            jitter_gestures.append(res.head_gesture)
        now_box[0] += 0.05
    assert jitter_gestures == []

    # Clean left-right-center horizontal shake (~0.9s full cycle >= 0.75 Hz)
    detector.reset()
    now_box[0] = 250.0
    shake_gestures = []
    for i in range(20):
        t = i * 0.05
        dx = 0.08 * math.sin(2.0 * math.pi * t / 0.9) if t <= 0.9 else 0.0
        face = _make_face(0.50 + dx, 0.50)
        res = detector.detect(face)
        if res.head_gesture != "none":
            shake_gestures.append(res.head_gesture)
        now_box[0] += 0.05
    assert shake_gestures.count("shake") == 1


def test_indic_unicode_purity_no_double_negation_and_domain_vocab():
    """Zero cross-script chars, zero double-negation, and core domain terms translated."""
    ranges: Dict[str, tuple[int, int]] = {
        "hi": (0x0900, 0x097F),
        "ta": (0x0B80, 0x0BFF),
        "te": (0x0C00, 0x0C7F),
        "kn": (0x0C80, 0x0CFF),
        "ml": (0x0D00, 0x0D7F),
    }
    assert set(ranges.keys()).issubset(set(indic_transformer.SUPPORTED_LANGUAGES))
    # Check both negation guard and domain lexicon entries
    for lang, (lo, hi) in ranges.items():
        neg_sentence = indic_transformer.translate(["I", "WATER", "WANT", "NOT"], lang=lang)
        assert indic_transformer.has_negation(neg_sentence, lang)
        neg_markers = indic_transformer.NEGATIVE_MARKERS_BY_LANG.get(lang, ())
        marker_hits = sum(neg_sentence.count(m) for m in neg_markers)
        assert marker_hits == 1, f"Double/missing negation in {lang}: {neg_sentence}"

        for tok in ("BUY", "PAIN", "BANK"):
            out = indic_transformer.translate([tok], lang=lang)
            assert out.strip() and out.strip().upper() != tok
            bad = [
                ch for ch in out
                if ord(ch) > 127 and not (lo <= ord(ch) <= hi) and ch not in ("।", "—", "-")
            ]
            assert not bad, f"Cross-script char {bad} in {lang}:{tok} -> {out}"


def test_syntax_transformer_embedded_verb_and_neural_negation_guard(monkeypatch):
    """Embedded verbs under WANT/NEED translate cleanly, and 0.5B negation drop triggers fallback."""
    out1 = syntax_transformer.transform(["I", "WATER", "DRINK", "WANT"])
    assert "want to drink" in out1.lower() and "water" in out1.lower()

    out2 = syntax_transformer.transform(["MOTHER", "MEDICINE", "BUY", "NEED"])
    assert "need" in out2.lower() and "medicine" in out2.lower() and "buy" in out2.lower()

    # Simulate Qwen dropping negation word when decoding
    inst = neural_translator
    if hasattr(inst, "tokenizer"):
        monkeypatch.setattr(inst, "is_loaded", True)

        class _DummyTok:
            eos_token_id = 0

            def __call__(self, *a, **kw):
                class _Batch(dict):
                    def to(self, *args, **kwargs):
                        return self
                return _Batch({"input_ids": [[1, 2, 3]]})

            def decode(self, *a, **kw):
                return "I want some water."

        class _DummyModel:
            def generate(self, *a, **kw):
                return [[1, 2, 3, 4]]

        monkeypatch.setattr(inst, "tokenizer", _DummyTok())
        monkeypatch.setattr(inst, "model", _DummyModel())
        guarded = inst.translate(["I", "WATER", "WANT", "NOT"])
        assert "not" in guarded.lower() or "don't" in guarded.lower() or "no" in guarded.lower()


def test_realsign_single_left_hand_mirror_symmetry():
    """Left-hand-only 126-D input produces coherent predictions via canonical X-mirroring."""
    clf = RealSignClassifier()
    rng = np.random.default_rng(42)
    hand63 = rng.normal(0.0, 0.2, size=(63,)).astype(np.float32)

    mirrored_rh = hand63.copy()
    mirrored_rh[0::3] *= -1.0
    vec_lh_only = np.concatenate([hand63, np.zeros(63, dtype=np.float32)])
    vec_rh_mirrored = np.concatenate([np.zeros(63, dtype=np.float32), mirrored_rh])

    pred_lh = clf.predict_vector(vec_lh_only, confidence_threshold=0.0)
    pred_rh = clf.predict_vector(vec_rh_mirrored, confidence_threshold=0.0)
    assert pred_lh.letter in set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert pred_lh.confidence >= pred_rh.confidence - 1e-4


def test_models_matrices_summary_omits_heavy_layers():
    """GET /api/v1/models/matrices?summary=true omits large nested layers tensors."""
    client = TestClient(app)
    resp = client.get("/api/v1/models/matrices?summary=true")
    assert resp.status_code == 200
    payload = resp.json()
    models = payload.get("models", {})
    assert isinstance(models, dict) and len(models) > 0
    for model_id, entry in models.items():
        assert model_id
        assert isinstance(entry, dict)
        assert "layers" not in entry
        assert "architecture_type" in entry and "total_parameters" in entry
