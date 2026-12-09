"""Unit tests for SETU Neural Gloss-to-English Translator & Accumulator Integration."""

from backend.app.services.nlp.neural_translator import NeuralGlossTranslator
from backend.app.services.nlp.accumulator import SentenceAccumulator


def test_neural_translator_fallback():
    translator = NeuralGlossTranslator(model_id="mock-model")
    assert translator.is_loaded is False

    # Empty input
    assert translator.translate([]) == ""
    assert translator.translate("") == ""

    # Heuristic fallback when model is not loaded
    res = translator.translate(["ME", "WATER", "DRINK"])
    assert "Me water drink." in res

    # String input with duplicate tokens collapsed
    res_str = translator.translate("HELLO HELLO GOOD MORNING")
    assert "Hello good morning." in res_str


def test_sentence_accumulator_with_mock_neural_translator():
    class MockNeuralTranslator:
        is_loaded = True

        def translate(self, tokens):
            return "The doctor will hurry to the hospital."

    mock_translator = MockNeuralTranslator()
    accumulator = SentenceAccumulator(neural_translator=mock_translator)

    accumulator.add_token("DOCTOR", token_type="phrase")
    accumulator.add_token("HOSPITAL", token_type="phrase")
    accumulator.add_token("HURRY", token_type="phrase")

    result = accumulator.translate_sentence()
    assert result == "The doctor will hurry to the hospital."
    assert accumulator.translated_text == "The doctor will hurry to the hospital."


def test_sentence_accumulator_fallback_to_rules():
    class OfflineTranslator:
        is_loaded = False

    offline_translator = OfflineTranslator()
    accumulator = SentenceAccumulator(neural_translator=offline_translator)

    # Standard ISL rule: ME WATER DRINK -> I want water
    accumulator.add_token("ME", token_type="phrase")
    accumulator.add_token("WATER", token_type="phrase")
    accumulator.add_token("DRINK", token_type="phrase")

    result = accumulator.translate_sentence()
    assert result == "I want water"


def test_qwen_main_priority_word_validation_and_gloss_normalization():
    """Verifies Qwen2.5 runs as main model (overriding static rules when loaded) and filters/normalizes words into gloss."""
    class MainQwenStub:
        is_loaded = True
        is_loading = False

        def word_to_gloss(self, w: str) -> str:
            if w == "HSPTL":
                return "HOSPITAL"
            return w

        def translate(self, tokens, facial_intent="neutral", pose_traj=None, nmm_flags=None):
            return f"[QWEN:{facial_intent}] {' '.join(tokens)}"

    acc = SentenceAccumulator(neural_translator=MainQwenStub(), word_timeout=0.05, sentence_timeout=0.20)

    # 1. Valid inflected fingerspelled word ("DRINKING") -> normalized to base gloss ("DRINK")
    for ch in "DRINKING":
        acc.add_token(ch, token_type="letter", timestamp=10.0)
    acc.check_timeouts(current_time=10.10, async_neural=False)
    assert acc.sentence_tokens[-1] == "DRINK"
    assert acc.last_word_validation["is_meaningful"] is True

    # 2. Misspelled fingerspelling repaired via Qwen word_to_gloss ("HSPTL" -> "HOSPITAL")
    for ch in "HSPTL":
        acc.add_token(ch, token_type="letter", timestamp=11.0)
    acc.check_timeouts(current_time=11.10, async_neural=False)
    assert acc.sentence_tokens[-1] == "HOSPITAL"

    # 3. Unintelligible zero-vowel gibberish ("XQZKP") rejected cleanly from sentence_tokens
    before_len = len(acc.sentence_tokens)
    for ch in "XQZKP":
        acc.add_token(ch, token_type="letter", timestamp=12.0)
    acc.check_timeouts(current_time=12.10, async_neural=False)
    assert len(acc.sentence_tokens) == before_len
    assert acc.last_word_validation["is_meaningful"] is False
    assert acc.last_word_validation["dropped"] is True

    # 4. Canonical phrase tokens still route through Qwen as MAIN model when loaded
    acc2 = SentenceAccumulator(neural_translator=MainQwenStub())
    acc2.add_token("WATER", token_type="phrase")
    out = acc2.translate_sentence(async_neural=False)
    assert out == "[QWEN:neutral] WATER"
    assert acc2.translated_text == "[QWEN:neutral] WATER"

