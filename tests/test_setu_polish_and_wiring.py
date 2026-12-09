"""Regression tests verifying translation accuracy, custom signs, Hindi vowels, and active learning fixes."""

from __future__ import annotations

import shutil
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.custom_sign_matcher import CustomSignPrototypeMatcher
from backend.app.services.nlp.accumulator import SentenceAccumulator
from backend.app.services.nlp.indic_transformer import indic_transformer
from backend.app.services.nlp.multimodal_fuser import MultimodalFuser
from backend.app.services.nlp.predictive import PredictiveTextEngine
from backend.app.services.nlp.spell_corrector import spell_corrector
from backend.app.services.nlp.syntax_transformer import syntax_transformer
from models.registry import ModelRegistry
from scripts.retrain_feedback_loop import run_active_learning_retrain


def test_indic_infinitive_na_no_longer_suppresses_negation_and_fills_gaps():
    assert indic_transformer.has_negation("भाई सोना", "hi") is False
    assert indic_transformer.has_negation("ना बोलो", "hi") is True
    pos = indic_transformer.translate(["BROTHER", "SLEEP"], "hi")
    neg = indic_transformer.translate(["BROTHER", "SLEEP", "NOT"], "hi")
    assert "नहीं" not in pos
    assert "नहीं" in neg
    assert indic_transformer.translate(["GOOD_QUESTIONS"], "hi") == "अच्छा सवाल!"
    assert indic_transformer.translate(["CHEST", "PAIN"], "hi") == "मुझे सीने में दर्द है।"
    assert "दोपहर" in indic_transformer.translate(["AFTERNOON"], "hi")
    assert "रात" in indic_transformer.translate(["NIGHT"], "hi")


def test_english_syntax_animate_subjects_verbs_currency_and_compounds():
    assert syntax_transformer.transform(["BROTHER", "SLEEP"]) == "My brother sleeps."
    assert syntax_transformer.transform(["BROTHER", "SLEEP", "NOT"]) == "My brother does not sleep."
    assert syntax_transformer.transform(["I", "DRINKING", "WATER"]) == "I drink some water."
    assert syntax_transformer.transform(["MOTHER", "WATER", "DRINK"]) == "My mother drinks some water."
    assert syntax_transformer.transform(["FATHER", "WORK", "GO"]) == "My father goes to work."
    assert syntax_transformer.transform(["DOCTOR", "COME", "WHEN"]) == "When does the doctor come?"
    assert syntax_transformer.transform(["YOU", "COME", "WHEN"]) == "When are you coming?"
    assert syntax_transformer.transform(["I", "LOVE", "YOU"]) == "I love you."
    assert syntax_transformer.transform(["I", "LOVE", "YOU", "NOT"]) == "I do not love you."
    assert syntax_transformer.transform(["RUPEES", "5", "0", "0"]) == "₹500."
    assert syntax_transformer.transform(["I", "WANT", "RUPEES", "2", "5", "0"]) == "I want ₹250."
    assert syntax_transformer.transform(["YOU_ARE_PERFECT"]) == "You are perfect!"
    assert syntax_transformer.transform(["GOOD_QUESTIONS"]) == "Good question!"
    assert syntax_transformer.transform(["CHEST", "PAIN"]) == "I have chest pain."
    assert syntax_transformer.transform(["WHERE", "HURTS"]) == "Where does it hurt?"
    assert syntax_transformer.transform(["THAMK"]) == "Thank you."


def test_accumulator_stale_async_neural_race_guard():
    class _SlowNeural:
        def translate(self, tokens, facial_intent="neutral"):
            time.sleep(0.08)
            return "Slow stale sentence."

    acc = SentenceAccumulator(neural_translator=_SlowNeural())
    acc.add_token("ME", "phrase", timestamp=1.0)
    acc.add_token("WATER", "phrase", timestamp=1.1)
    acc.add_token("DRINK", "phrase", timestamp=1.2)
    acc.translate_sentence(async_neural=True)
    acc.reset()
    time.sleep(0.15)
    assert acc.translated_text == ""
    assert acc.sentence_tokens == []


def test_predictive_fuser_spell_and_api_routes():
    pe = PredictiveTextEngine()
    res = pe.predict_next(["DOCTOR"])
    assert len(res) >= 1

    mf = MultimodalFuser()
    bottle = SimpleNamespace(label="bottle", is_held=True, is_interactive=False)
    assert not mf.fuse("PAIN", [bottle]).startswith("[")
    assert spell_corrector.correct("ADHAAR") == "AADHAAR"
    assert spell_corrector.correct("SATHWIK") == "SATHWIK"

    with TestClient(app) as client:
        neg_res = client.post(
            "/api/v1/nlp/translate",
            json={"tokens": ["I", "LOVE", "YOU"], "target_languages": ["en", "hi"], "is_negation": True},
        ).json()
        assert neg_res["translations"]["en"] == "I do not love you."
        assert indic_transformer.has_negation(neg_res["translations"]["hi"], "hi")

        gloss_neg = client.post("/api/v1/nlp/to-gloss", json={"text": "I do not want tea"}).json()
        assert gloss_neg["gloss_tokens"][-1] == "NOT"

        gloss_time = client.post("/api/v1/nlp/to-gloss", json={"text": "Tomorrow I will go to the doctor"}).json()
        assert gloss_time["gloss_tokens"][0] == "TOMORROW"
        assert gloss_time["gloss_tokens"][-1] == "GO"

        vocab_default = client.get("/api/v1/vocabulary").json()
        assert len(vocab_default["vocabulary"]) == 5
        vocab_full = client.get("/api/v1/vocabulary?include_all=true").json()
        assert vocab_full["total_classes"] >= 70


def test_custom_sign_matcher_and_safe_single_sample_retrain():
    # 1. Custom prototype matcher ignores all-zero clips and matches real valid takes
    matcher = CustomSignPrototypeMatcher()
    assert "HELLO" not in matcher.prototypes
    if "NAMASTE" in matcher.prototypes:
        sample_file = next(Path("data/processed/custom").glob("custom_namaste_*.npz"))
        feats = np.load(sample_file, allow_pickle=True)["features"]
        hit = matcher.match_sequence(list(feats), min_frames=12, threshold=0.80)
        assert hit is not None and hit[0] == "NAMASTE"

    # 2. Single-sample feedback retrain does not crash BatchNorm and preserves checkpoint metadata
    import scripts.retrain_feedback_loop as rfl

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        fb_dir = tmp_path / "feedback"
        fb_dir.mkdir()
        out_ckpt = tmp_path / "retrained.pth"
        shutil.copy("models/weights/realsign_multisigner_mlp.pth", out_ckpt)
        np.savez(
            fb_dir / "fb_test_1.npz",
            features=np.full(126, 0.15, dtype=np.float32),
            label="A",
            predicted_label="B",
        )
        orig_fb = rfl.FEEDBACK_DIR
        try:
            rfl.FEEDBACK_DIR = fb_dir
            res = run_active_learning_retrain(epochs=1, min_samples=1, output_weights=out_ckpt, hot_reload=False)
            assert res["status"] in ("success", "rejected")
            import torch
            saved = torch.load(out_ckpt, map_location="cpu", weights_only=False)
            assert "classes" in saved and len(saved["classes"]) == 26
            assert "architecture" in saved
        finally:
            rfl.FEEDBACK_DIR = orig_fb
