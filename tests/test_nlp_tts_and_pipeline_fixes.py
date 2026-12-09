"""Integration & component checks for SETU unified alphabet, landmark merge, NLP fixes, and 6-language TTS."""

from __future__ import annotations

import types
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.nlp.syntax_transformer import ISLSyntaxTransformer
from backend.app.websocket.ws_frame import _merge_hand_landmarks


def _pt(x: float, y: float = 0.5, z: float = 0.0):
    return types.SimpleNamespace(x=x, y=y, z=z)


def test_merge_hand_landmarks_prefers_handlandmarker_and_resolves_duplicate_labels():
    # Holistic has distorted/false landmarks while HandLandmarker has clean dual hands both tagged "Left"
    hol = types.SimpleNamespace(
        left_hand_landmarks=[_pt(0.99)] * 21,
        right_hand_landmarks=[_pt(0.01)] * 21,
        pose_landmarks=None,
        face_landmarks=None,
    )
    h1 = [_pt(0.20)] * 21
    h2 = [_pt(0.80)] * 21
    cat_left = [types.SimpleNamespace(category_name="Left")]
    hand_raw = types.SimpleNamespace(
        hand_landmarks=[h1, h2],
        handedness=[cat_left, cat_left],
    )

    lh, rh, _, _ = _merge_hand_landmarks(hol, hand_raw)
    assert len(lh) == 21 and len(rh) == 21
    assert abs(rh[0]["x"] - 0.20) < 1e-6
    assert abs(lh[0]["x"] - 0.80) < 1e-6


def test_syntax_transformer_separated_greetings():
    tx = ISLSyntaxTransformer()
    assert tx.transform(["GOOD", "MORNING"]) == "Good morning!"
    assert tx.transform(["GOOD", "NIGHT"]) == "Good night!"
    assert tx.transform(["THANK", "YOU"]) == "Thank you very much."


def test_translate_preserves_double_letters_and_tts_all_6_languages():
    with TestClient(app) as client:
        resp = client.post("/api/v1/nlp/translate", json={"tokens": ["ALL", "SEE", "GOOD", "MORNING"]})
        assert resp.status_code == 200
        body = resp.json()
        assert body["input_tokens"][:2] == ["ALL", "SEE"]

        class _FakeComm:
            def __init__(self, text, voice, rate="+0%", pitch="+0Hz"):
                self.voice = voice

            async def stream(self):
                yield {"type": "audio", "data": f"MP3:{self.voice}".encode("utf-8")}

        with patch("edge_tts.Communicate", _FakeComm):
            expected = {
                "en-IN": "en-IN-NeerjaNeural",
                "hi-IN": "hi-IN-SwaraNeural",
                "ta-IN": "ta-IN-PallaviNeural",
                "te-IN": "te-IN-ShrutiNeural",
                "kn-IN": "kn-IN-SapnaNeural",
                "ml-IN": "ml-IN-SobhanaNeural",
            }
            for code, voice_name in expected.items():
                r = client.post(
                    "/api/v1/nlp/tts",
                    json={"text": "Hello", "language": code, "facial_intent": "question_surprise"},
                )
                assert r.status_code == 200
                assert r.headers.get("x-tts-voice") == voice_name
                assert r.content == f"MP3:{voice_name}".encode("utf-8")


def test_facial_vision_crop_and_multimodal_fusion_fallback():
    import numpy as np
    import torch
    from types import SimpleNamespace
    from models.adapters.facial_nmm import (
        FacialExpressionClassifier,
        FacialMeaningTracker,
        crop_face_from_landmarks,
    )

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    frame[60:180, 100:220] = (120, 180, 220)
    lms = [
        SimpleNamespace(x=0.35 + (i % 6) * 0.05, y=0.28 + (i // 6) * 0.08)
        for i in range(24)
    ]
    crop = crop_face_from_landmarks(frame, lms, img_size=160)
    assert crop is not None
    assert crop.shape == (160, 160, 3)

    # Classifier initialized without a vision file cleanly falls back to 84-D MLP
    clf = FacialExpressionClassifier(vision_model_path=None)
    assert clf.is_loaded
    assert not clf.vision_is_loaded

    data = np.load("data/processed/facial/facial_nmm_84d.npz", allow_pickle=False)
    sample = data["X_test"][0].astype(np.float32)
    res_vec = clf.predict_vector(sample)
    res_mm_fallback = clf.predict_multimodal(sample, face_bgr=crop)
    assert res_mm_fallback.intent == res_vec.intent
    assert abs(res_mm_fallback.confidence - res_vec.confidence) < 1e-6

    # When a vision model is attached, predict_multimodal blends probabilities cleanly
    class _MockVision(torch.nn.Module):
        def forward(self, x):
            return torch.tensor([[0.0, 6.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    clf.vision_model = _MockVision()
    clf.vision_is_loaded = True
    clf.vision_weight = 0.85
    mm_pred = clf.predict_multimodal(sample, face_bgr=crop)
    assert mm_pred.intent == "question_surprise"
    assert mm_pred.confidence > 0.70

    tracker = FacialMeaningTracker(lock_threshold=0.55, min_hold_frames=2)
    for _ in range(3):
        intent, conf, _, _ = tracker.update(clf, sample, hands_active=True, face_bgr=crop)
    assert intent == "question_surprise"
    assert conf >= 0.55


def test_merge_hand_landmarks_does_not_inject_holistic_phantom_for_single_hand():
    hol = types.SimpleNamespace(
        left_hand_landmarks=[_pt(0.85)] * 21,
        right_hand_landmarks=[_pt(0.15)] * 21,
        pose_landmarks=None,
        face_landmarks=None,
    )
    h1 = [_pt(0.25)] * 21
    cat_right = [types.SimpleNamespace(category_name="Right")]
    hand_raw = types.SimpleNamespace(hand_landmarks=[h1], handedness=[cat_right])

    lh, rh, _, _ = _merge_hand_landmarks(hol, hand_raw)
    assert len(rh) == 21
    assert lh == []


def test_ws_control_payload_tokens_and_disambiguation_translation():
    import asyncio
    import json
    from backend.app.websocket.ws_common import RecognitionSessionState
    from backend.app.websocket.ws_control import handle_control_text

    class _FakeWS:
        def __init__(self):
            self.sent = []

        async def send_json(self, data):
            self.sent.append(data)

    state = RecognitionSessionState(active_model="realsign")
    ws = _FakeWS()
    state.disambiguation_active = True
    state.disambiguation_top1 = "water"
    asyncio.run(handle_control_text(state, ws, json.dumps({"action": "resolve_disambiguation", "selected": "water"})))
    res_msg = ws.sent[-1]
    assert res_msg["sentence_tokens"] == ["WATER"]
    assert "water" in res_msg["translated_text"].lower()
    assert res_msg["translations"].get("hi")

    asyncio.run(handle_control_text(state, ws, json.dumps({"action": "clear_sentence"})))
    clr_msg = ws.sent[-1]
    assert clr_msg["sentence_tokens"] == []
    assert clr_msg["translated_text"] == ""


def test_model_matrices_include_and_no_na_latencies():
    from backend.app.services.model_matrices import MATRICES_DIR, scan_and_generate_model_matrices

    master = scan_and_generate_model_matrices()
    models = master["models"]
    assert "include_no_cnn_lstm" in models
    assert "facial_expression_vision_onnx" in models
    readme = (MATRICES_DIR / "README.md").read_text(encoding="utf-8")
    table_lines = [ln for ln in readme.splitlines() if ln.startswith("| **")]
    assert len(table_lines) >= 18
    for ln in table_lines:
        cols = [c.strip() for c in ln.split("|")]
        latency_col = cols[-3]
        assert latency_col != "`N/A`", f"Unexpected N/A latency in row: {ln}"


def test_head_shake_empty_buffer_does_not_emit_undone():
    from backend.app.websocket.ws_common import RecognitionSessionState
    from backend.app.websocket.ws_frame import _handle_alphabet_debouncing

    state = RecognitionSessionState(active_model="realsign")
    nmm = types.SimpleNamespace(head_gesture="shake")

    # Empty buffer: head shake must NOT flash a phantom undo status
    res_display, res_conf, is_stable, awaiting_nod = _handle_alphabet_debouncing(
        state=state,
        hand_detected=True,
        has_realsign_feat=True,
        is_pred_valid=False,
        pred_label="Awaiting Sign Input",
        raw_conf=0.0,
        required_streak=3,
        is_wild_transit=False,
        nmm_marker=nmm,
        now=100.0,
    )
    assert res_display == "Awaiting Sign Input"
    assert res_conf == 0.0
    assert not is_stable
    assert not awaiting_nod

    # Non-empty buffer: head shake DOES undo and emits ✕ Undone
    state.accumulator.add_continuous_token("A", confidence=0.9, token_type="letter", bypass_debounce=True)
    res_display_pop, _, _, _ = _handle_alphabet_debouncing(
        state=state,
        hand_detected=True,
        has_realsign_feat=True,
        is_pred_valid=False,
        pred_label="Awaiting Sign Input",
        raw_conf=0.0,
        required_streak=3,
        is_wild_transit=False,
        nmm_marker=nmm,
        now=102.0,
    )
    assert res_display_pop == "✕ Undone"
    assert state.accumulator.current_word == ""


def test_async_neural_translation_is_nonblocking_and_coalesced():
    import time
    from backend.app.services.nlp.accumulator import SentenceAccumulator

    calls = []

    class _SlowNeural:
        is_loaded = True
        is_loading = False

        def translate(self, tokens, facial_intent="neutral"):
            calls.append((list(tokens), facial_intent))
            time.sleep(0.12)
            return "Slow neural sentence."

    acc = SentenceAccumulator(neural_translator=_SlowNeural())
    acc.sentence_tokens = ["HELLO", "DOCTOR"]

    t0 = time.perf_counter()
    acc.translate_sentence(async_neural=True)
    acc.sentence_tokens = ["HELLO", "DOCTOR", "HELP"]
    acc.translate_sentence(async_neural=True)
    acc.reject_last(remove_whole_token=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Caller must return immediately instead of blocking on Qwen generation
    assert elapsed_ms < 50.0
    deadline = time.perf_counter() + 2.0
    while acc._neural_in_flight and time.perf_counter() < deadline:
        time.sleep(0.02)
    # Rapid calls while in-flight coalesce to first + latest pending state (at most 2 runs for 3 calls)
    assert 1 <= len(calls) <= 2


def test_indic_transformer_covers_active_conformer_aliases_and_question_guard():
    import json
    from pathlib import Path
    from backend.app.services.nlp.indic_transformer import indic_transformer

    vocab = json.loads(Path("models/weights/setu_unified_conformer_ctc.vocab.json").read_text(encoding="utf-8"))["vocab"]
    dyn_words = [w for w in vocab if len(w) > 1 and w != "<blank>"]
    for tok in dyn_words:
        trans = indic_transformer.translate_all([tok])
        for lang, text in trans.items():
            assert text.strip(), f"Empty Indic translation for {tok} ({lang})"
            assert tok.upper() not in text.upper(), f"Untranslated token leak {tok} -> {text} ({lang})"

    # Ensure question guard enforces '?' even when a generative model omits punctuation
    import torch
    from backend.app.services.nlp.neural_translator import NeuralGlossTranslator

    class _FakeTok:
        eos_token_id = 0

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return "prompt"

        def __call__(self, texts, return_tensors="pt"):
            class _B(dict):
                def __init__(self):
                    t = torch.tensor([[1, 2]])
                    super().__init__(input_ids=t)
                    self.input_ids = t

                def to(self, _dev):
                    return self

            return _B()

        def decode(self, ids, skip_special_tokens=True):
            return "You are going home."

    class _FakeModel:
        device = "cpu"

        def generate(self, **kwargs):
            return torch.tensor([[1, 2, 3, 4]])

    nt = NeuralGlossTranslator()
    nt.is_loaded = True
    nt.model = _FakeModel()
    nt.tokenizer = _FakeTok()
    out = nt.translate(["YOU", "HOME", "GO"], facial_intent="question_surprise", nmm_flags=(1.0, 0.0, 0.0))
    assert out.endswith("?"), f"Expected question mark enforcement, got: {out}"




