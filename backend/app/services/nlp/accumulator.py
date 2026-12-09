"""Real-time Sentence Accumulator & Word Timeout Buffer.

Buffers streaming letters into words, commits words after idle pauses,
and triggers ISL Gloss-to-English translation upon sentence boundaries.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from backend.app.services.nlp.gloss_parser import ISLGlossParser
from backend.app.services.nlp.neural_translator import neural_translator as default_neural_translator
from backend.app.services.nlp.indic_transformer import indic_transformer
from backend.app.services.nlp.domain_packs import format_tokens_with_numbers_and_currency, domain_packs_manager
from backend.app.services.nlp.spell_corrector import spell_corrector as default_spell_corrector
from models.adapters.sequence_lstm import CTCGreedyDecoder


class SentenceAccumulator:
    """Accumulates individual alphabet letters and holistic phrases into full sentences,
    handling timing buffers, CTC continuous sequence decoding, and dispatching to neural & gloss translators.
    """

    def __init__(
        self,
        parser: Optional[ISLGlossParser] = None,
        neural_translator: Optional[Any] = None,
        word_timeout: float = 1.2,
        sentence_timeout: float = 2.5,
        ctc_blank_token: str = "no_sign",
        ctc_min_confidence: float = 0.40,
        spell_corrector: Optional[Any] = None,
    ) -> None:
        self.parser: ISLGlossParser = parser or ISLGlossParser()
        self.neural_translator: Any = (
            neural_translator if neural_translator is not None else default_neural_translator
        )
        self.spell_corrector: Any = (
            spell_corrector if spell_corrector is not None else default_spell_corrector
        )
        self.word_timeout: float = word_timeout
        self.sentence_timeout: float = sentence_timeout

        self.ctc_decoder: CTCGreedyDecoder = CTCGreedyDecoder(
            blank_token=ctc_blank_token, min_confidence=ctc_min_confidence
        )

        self.current_word: str = ""
        self.sentence_tokens: List[str] = []
        self.last_token_time: float = 0.0
        self.translated_text: str = ""
        self.translated_indic: Dict[str, str] = {}
        self.target_language: str = "en"
        self._tokens_changed: bool = False
        self.detected_question: bool = False
        self.detected_negation: bool = False
        self.detected_affirmation: bool = False
        self.facial_intent: str = "neutral"
        self.facial_confidence: float = 1.0
        self.facial_explanation: str = ""
        self.pose_traj: Optional[Any] = None
        self.nmm_flags: Optional[Tuple[float, float, float]] = None
        self.last_word_validation: Dict[str, Any] = {}
        self._neural_lock = threading.Lock()
        self._neural_in_flight: bool = False
        self._pending_neural: Optional[Tuple[List[str], str]] = None

    def update_non_manual_grammar(
        self,
        is_question: bool = False,
        is_negation: bool = False,
        is_affirmation: bool = False,
    ) -> None:
        """Updates grammatical flags inferred from facial expression and head movement (PROB-20)."""
        self.detected_question = bool(is_question)
        self.detected_negation = bool(is_negation)
        self.detected_affirmation = bool(is_affirmation)

    def update_facial_intent(
        self,
        facial_intent: str = "neutral",
        confidence: float = 1.0,
        explanation: str = "",
    ) -> bool:
        """Updates the active facial meaning-shift class; returns True if intent changed."""
        norm = (facial_intent or "neutral").strip().lower()
        changed = norm != self.facial_intent
        self.facial_intent = norm
        self.facial_confidence = float(confidence)
        self.facial_explanation = str(explanation or "")
        return changed

    @property
    def sentence_buffer(self) -> str:
        """Returns the current accumulated sentence buffer as a string."""
        tokens = list(self.sentence_tokens)
        if self.current_word:
            tokens.append(self.current_word)
        return " ".join(format_tokens_with_numbers_and_currency(tokens))

    def add_token(
        self,
        token: str,
        token_type: str = "letter",
        timestamp: Optional[float] = None,
        bypass_debounce: bool = False,
    ) -> None:
        """Appends a detected sign token (letter or phrase)."""
        if timestamp is None:
            timestamp = time.time()

        clean = str(token).strip()
        if not clean:
            return

        normalized_type = str(token_type).lower().strip()

        if normalized_type == "letter":
            upper_tok = clean.upper()
            # Separate contiguous digit sequences from alphabetic words so "A B 5 0" -> ["AB", "50"]
            if self.current_word and (self.current_word.isdigit() != upper_tok.isdigit()):
                self._flush_current_word()

            # Anti-spam refractory guard: prevent identical letter repetition within 0.8s hold (unless CTC emitted)
            if not bypass_debounce and self.current_word and self.current_word.endswith(upper_tok):
                if (timestamp - self.last_token_time) < 0.8:
                    return
            self.current_word += upper_tok
            self.last_token_time = timestamp
            self._tokens_changed = True
        elif normalized_type == "phrase":
            if self.current_word:
                self._flush_current_word()

            self.sentence_tokens.append(clean.upper())
            self.last_token_time = timestamp
            self._tokens_changed = True

    def _flush_current_word(self) -> str:
        """Validate assembled letters/digits as a meaningful word and normalize into canonical ISL gloss."""
        raw = self.current_word.strip().upper()
        self.current_word = ""
        if not raw:
            return ""
        if raw.isdigit():
            self.last_word_validation = {"raw": raw, "gloss": raw, "is_meaningful": True, "reason": "digit", "dropped": False}
            self.sentence_tokens.append(raw)
            return raw

        validate_fn = getattr(self.spell_corrector, "validate_and_gloss_word", None)
        if callable(validate_fn):
            gloss, is_meaningful, reason = validate_fn(
                raw,
                prev_tokens=self.sentence_tokens,
                neural_translator=self.neural_translator,
            )
            self.last_word_validation = {
                "raw": raw,
                "gloss": gloss,
                "is_meaningful": bool(is_meaningful),
                "reason": reason,
                "dropped": not bool(is_meaningful),
            }
            if is_meaningful and gloss:
                self.sentence_tokens.append(gloss)
                return gloss
            return ""

        committed_word = self.spell_corrector.correct(raw) if self.spell_corrector is not None else raw
        self.last_word_validation = {"raw": raw, "gloss": committed_word, "is_meaningful": True, "reason": "spell_corrector", "dropped": False}
        self.sentence_tokens.append(committed_word)
        return committed_word

    def check_timeouts(self, current_time: Optional[float] = None, async_neural: bool = True) -> Dict[str, Any]:
        """Checks word and sentence timeout buffers against the current time."""
        if current_time is None:
            current_time = time.time()

        word_committed = False
        sentence_translated = False

        if self.current_word and (current_time - self.last_token_time > self.word_timeout):
            self._flush_current_word()
            self._tokens_changed = True
            word_committed = True

        if self._tokens_changed and (current_time - self.last_token_time > self.sentence_timeout):
            if self.sentence_tokens:
                self.translate_sentence(async_neural=async_neural)
                sentence_translated = True
            self._tokens_changed = False

        return {
            "word_committed": word_committed,
            "sentence_translated": sentence_translated,
            "sentence_buffer": self.sentence_buffer,
            "translated_text": self.translated_text,
            "translated_indic": self.translated_indic,
            "translations": {"en": self.translated_text, **self.translated_indic},
        }

    def translate_sentence(self, async_neural: bool = False) -> str:
        """Parses the current sentence tokens through the ISL Gloss Parser and Neural Translator."""
        active_tokens = list(self.sentence_tokens)
        if self.current_word:
            active_tokens.append(self.current_word)

        if not active_tokens:
            self.translated_indic.clear()
            self.translated_text = ""
            return ""

        # Compute Indic multilingual translations (PROB-17) + facial meaning shift
        active_intent = getattr(self, "facial_intent", "neutral") or "neutral"
        self.translated_indic = indic_transformer.translate_all(active_tokens, facial_intent=active_intent)

        from backend.app.services.nlp.syntax_transformer import syntax_transformer

        # Fallback / zero-latency interim preview while main Qwen2.5 translator loads or runs async
        rule_match = self.parser.match_rule(active_tokens)
        syntax_out = syntax_transformer.transform(active_tokens, facial_intent=active_intent)
        if rule_match is not None and active_intent == "neutral":
            preview_text = rule_match
        elif rule_match is not None:
            preview_text = syntax_out or syntax_transformer._apply_facial_intent(
                rule_match, [t.upper() for t in active_tokens], active_intent
            )
        else:
            preview_text = syntax_out or syntax_transformer._apply_facial_intent(
                self.parser.parse_gloss(active_tokens),
                [t.upper() for t in active_tokens],
                active_intent,
            )

        self.translated_text = preview_text

        # Main NLP Model: Qwen2.5-0.5B-Instruct (replaces rule-only routing whenever loaded)
        if self.neural_translator is not None:
            import os

            if (
                not getattr(self.neural_translator, "is_loaded", False)
                and not getattr(self.neural_translator, "is_loading", False)
                and os.environ.get("SETU_LAZY_LOAD_QWEN", "1").strip().lower() not in ("0", "false", "no")
            ):
                try:
                    self.neural_translator.load(async_load=True)
                except Exception:
                    pass

        if self.neural_translator is not None and getattr(self.neural_translator, "is_loaded", False):
            def _call_neural(toks: Sequence[str], intent_str: str) -> str:
                try:
                    return self.neural_translator.translate(
                        toks,
                        facial_intent=intent_str,
                        pose_traj=self.pose_traj,
                        nmm_flags=self.nmm_flags,
                    )
                except TypeError:
                    try:
                        return self.neural_translator.translate(toks, facial_intent=intent_str)
                    except TypeError:
                        return self.neural_translator.translate(toks)

            if async_neural:
                tokens_copy = list(active_tokens)
                intent_copy = active_intent
                with self._neural_lock:
                    self._pending_neural = (tokens_copy, intent_copy)
                    if self._neural_in_flight:
                        should_spawn = False
                    else:
                        self._neural_in_flight = True
                        should_spawn = True

                if should_spawn:
                    def _bg_translate():
                        while True:
                            with self._neural_lock:
                                pending = self._pending_neural
                                self._pending_neural = None
                                if pending is None:
                                    self._neural_in_flight = False
                                    return
                            toks, intent_val = pending
                            try:
                                res = _call_neural(toks, intent_val)
                                current_active = list(self.sentence_tokens) + (
                                    [self.current_word] if self.current_word else []
                                )
                                if res and current_active == list(toks) and self.facial_intent == intent_val:
                                    if self.detected_negation and intent_val != "angry_negation":
                                        if not any(n in res.lower() for n in (" not", "n't", "no ")):
                                            neg_res = syntax_transformer.transform(
                                                list(toks) + ["NOT"], facial_intent=intent_val
                                            )
                                            if neg_res:
                                                res = neg_res
                                    if (
                                        intent_val == "question_surprise"
                                        or any(t.upper() in ("WHAT", "WHERE", "WHEN", "WHY", "HOW", "WHO", "WHICH") for t in toks)
                                    ) and not res.endswith("?"):
                                        res = syntax_transformer._apply_facial_intent(res, list(toks), "question_surprise")
                                    self.translated_text = res
                            except Exception:
                                pass

                    threading.Thread(target=_bg_translate, daemon=True).start()
            else:
                try:
                    res = _call_neural(active_tokens, active_intent)
                    if res:
                        self.translated_text = res
                except Exception:
                    pass

        # Apply Non-Manual Markers (NMMs) grammatical modifiers (PROB-20)
        if self.detected_negation and active_intent != "angry_negation":
            if not any(n in self.translated_text.lower() for n in (" not", "n't", "no ")):
                neg_en = syntax_transformer.transform(
                    list(active_tokens) + ["NOT"], facial_intent=active_intent
                )
                self.translated_text = neg_en if neg_en else f"Not {self.translated_text}".strip()
            for lang, neg_suffix in [("hi", " नहीं।"), ("ta", " இல்லை."), ("te", " లేదు."), ("kn", " ಇಲ್ಲ."), ("ml", " ഇല്ല.")]:
                if lang in self.translated_indic and not indic_transformer.has_negation(self.translated_indic[lang], lang):
                    re_ind = indic_transformer.translate(
                        list(active_tokens) + ["NOT"], lang=lang, facial_intent=active_intent
                    )
                    if re_ind and indic_transformer.has_negation(re_ind, lang):
                        self.translated_indic[lang] = re_ind
                    else:
                        self.translated_indic[lang] = self.translated_indic[lang].rstrip("।.").strip() + neg_suffix

        has_wh_word = any(
            t.upper() in ("WHAT", "WHERE", "WHEN", "WHY", "HOW", "WHO", "WHICH")
            for t in active_tokens
        )
        if (self.detected_question or has_wh_word):
            if not self.translated_text.endswith("?"):
                self.translated_text = self.translated_text.rstrip(".").strip() + "?"
            for lang in self.translated_indic:
                if not self.translated_indic[lang].endswith("?"):
                    self.translated_indic[lang] = self.translated_indic[lang].rstrip("।.").strip() + "?"

        # Sentence casing: ensure initial letter is capitalized
        if self.translated_text and len(self.translated_text) > 0:
            self.translated_text = self.translated_text[0].upper() + self.translated_text[1:]

        return self.translated_text

    def add_continuous_token(
        self,
        token: str,
        confidence: float = 1.0,
        token_type: str = "phrase",
        timestamp: Optional[float] = None,
        bypass_debounce: bool = False,
    ) -> Optional[str]:
        """
        Ingests continuous streaming frame emissions using internal CTC greedy collapsing.
        Returns the committed token string if a new gesture boundary was crossed, else None.
        Enables seamless fluid co-articulation without 1.2s freeze requirements.
        """
        if bypass_debounce:
            self.add_token(token, token_type=token_type, timestamp=timestamp, bypass_debounce=True)
            return token

        emitted = self.ctc_decoder.step(token, confidence=confidence)
        if emitted:
            self.add_token(emitted, token_type=token_type, timestamp=timestamp, bypass_debounce=True)
            return emitted
        return None

    def reset(self) -> None:
        """Clears all word, sentence, translation buffers, and CTC decoder state."""
        self.current_word = ""
        self.sentence_tokens = []
        self.last_token_time = 0.0
        self.translated_text = ""
        self.translated_indic.clear()
        self._tokens_changed = False
        self.detected_question = False
        self.detected_negation = False
        self.detected_affirmation = False
        self.facial_intent = "neutral"
        self.facial_confidence = 1.0
        self.facial_explanation = ""
        self.pose_traj = None
        self.nmm_flags = None
        self.last_word_validation = {}
        self.ctc_decoder.reset()

    def clear(self) -> None:
        """Alias for reset()."""
        self.reset()

    def backspace(self, async_neural: bool = True) -> bool:
        """Removes exactly one letter from current_word, or the last token from sentence_tokens."""
        res = False
        if self.current_word:
            self.current_word = self.current_word[:-1]
            self.last_token_time = time.time()
            self._tokens_changed = True
            res = True
        elif self.sentence_tokens:
            self.sentence_tokens.pop()
            self.last_token_time = time.time()
            self._tokens_changed = True
            res = True

        if res:
            try:
                self.translate_sentence(async_neural=async_neural)
            except Exception:
                pass
        return res

    def reject_last(self, remove_whole_token: bool = False, async_neural: bool = True) -> bool:
        """Undo last committed token/letter (triggered by Head Shake). Returns True if something was removed."""
        now = time.time()
        # Cooldown guard: prevent a single continuous head shake from deleting multiple letters
        if hasattr(self, "_last_reject_time") and (now - self._last_reject_time < 1.5):
            return False

        had_content = False
        if self.current_word:
            if remove_whole_token:
                self.current_word = ""
            else:
                self.current_word = self.current_word[:-1]
            self.last_token_time = now
            self._tokens_changed = True
            had_content = True
        elif self.sentence_tokens:
            if remove_whole_token:
                self.sentence_tokens.pop()
            else:
                last_tok = self.sentence_tokens.pop()
                if len(last_tok) > 1 and " " not in last_tok:
                    # Restore trimmed word to current_word so next fingerspelled letter appends seamlessly
                    self.current_word = last_tok[:-1]
            self.last_token_time = now
            self._tokens_changed = True
            had_content = True

        if had_content:
            # Only start cooldown when a token/letter was actually removed.
            self._last_reject_time = now
            # Head shake as undo/reject must not contaminate the remaining sentence with grammatical negation
            self.detected_negation = False
            try:
                self.translate_sentence(async_neural=async_neural)
            except Exception:
                pass
        return had_content
