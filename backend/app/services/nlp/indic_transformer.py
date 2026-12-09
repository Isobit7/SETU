"""
SETU — Multilingual Indic Language Translation Transformer (PROB-17).

Translates Indian Sign Language (ISL) gloss sequences directly into major
Indian languages:
- Hindi (hi)
- Tamil (ta)
- Telugu (te)
- Kannada (kn)
- Malayalam (ml)

Linguistic Alignment:
Unlike English (SVO), Indian Sign Language and Indic languages naturally share
Subject-Object-Verb (SOV) structure with dative experiencer subjects, modal
negation folding, and clause-final question particles.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence

_DATA_PATH = Path(__file__).resolve().parent / "data" / "indic_lexicon.json"


def _load_indic_tables() -> tuple[
    Dict[str, Dict[str, str]],
    Dict[str, Dict[str, str]],
    Dict[str, Dict[str, str]],
]:
    with open(_DATA_PATH, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return (
        payload["canonical_idioms"],
        payload["lexicon"],
        payload.get("modal_negation_endings", {}),
    )


CANONICAL_INDIC_IDIOMS, INDIC_LEXICON, MODAL_NEGATION_ENDINGS = _load_indic_tables()

_EXPERIENCER_PREDICATES = frozenset({"WANT", "NEED", "LIKE", "HUNGRY", "THIRSTY", "PAIN", "FEVER"})
_WH_TOKENS = frozenset({"WHAT", "WHERE", "WHEN", "WHY", "HOW", "WHO", "WHICH"})
_NEGATION_TOKENS = frozenset({"NOT", "NO", "NEVER", "DONT", "DON'T"})
_CONTRACTED_NEGATIONS = {
    "CANNOT": ["CAN", "NOT"],
    "CANT": ["CAN", "NOT"],
    "CAN'T": ["CAN", "NOT"],
    "DONT": ["NOT"],
    "DON'T": ["NOT"],
}


class IndicTransformer:
    """Transforms ISL gloss sequences into fluent Hindi, Tamil, Telugu, Kannada, and Malayalam."""

    SUPPORTED_LANGUAGES = ("hi", "ta", "te", "kn", "ml")

    NEGATIVE_MARKERS_BY_LANG = {
        "hi": ("नहीं", "मत"),
        "ta": ("இல்லை", "பிடிக்காது", "வேண்டாம்", "அல்ல", "கூடாது", "தெரியாது", "புரியவில்லை", "முடியாது"),
        "te": ("లేదు", "కాదు", "వద్దు", "తెలియదు", "చేయలేను", "కూడదు"),
        "kn": ("ಇಲ್ಲ", "ಇಷ್ಟವಿಲ್ಲ", "ಬೇಡ", "ಅಲ್ಲ", "ಅಗತ್ಯವಿಲ್ಲ", "ಗೊತ್ತಿಲ್ಲ", "ಅರ್ಥವಾಗಲಿಲ್ಲ", "ಸಾಧ್ಯವಿಲ್ಲ", "ಬಾರದು"),
        "ml": ("ഇല്ല", "ഇഷ്ടമല്ല", "വേണ്ട", "അല്ല", "ആവശ്യമില്ല", "അറിയില്ല", "മനസ്സിലായില്ല", "കഴിയില്ല", "പാടില്ല"),
    }

    LETTER_PREFIX = {
        "hi": "अक्षर",
        "ta": "எழுத்து",
        "te": "అక్షరం",
        "kn": "ಅಕ್ಷರ",
        "ml": "അക്ഷരം",
    }

    _POLITE_PREFIX = {
        "hi": "कृपया ",
        "ta": "தயவுசெய்து ",
        "te": "దయచేసి ",
        "kn": "ದಯವಿಟ್ಟು ",
        "ml": "ദയവായി ",
    }
    _URGENT_PREFIX = {
        "hi": "तुरंत ",
        "ta": "உடனடியாக ",
        "te": "వెంటనే ",
        "kn": "ತಕ್ಷಣ ",
        "ml": "ഉടൻ തന്നെ ",
    }
    _FIRM_PREFIX = {
        "hi": "अभी ",
        "ta": "இப்போது ",
        "te": "ఇప్పుడే ",
        "kn": "ಈಗಲೇ ",
        "ml": "ഇപ്പോൾ ",
    }
    _SAD_PREFIX = {
        "hi": "माफ़ कीजिए... ",
        "ta": "மன்னிக்கவும்... ",
        "te": "క్షమించండి... ",
        "kn": "ಕ್ಷಮಿಸಿ... ",
        "ml": "ക്ഷമിക്കണം... ",
    }
    _UNWELL_PREFIX = {
        "hi": "माफ़ कीजिए, तबीयत ठीक नहीं है — ",
        "ta": "மன்னிக்கவும், உடல்நிலை சரியில்லை — ",
        "te": "క్షమించండి, ఆరోగ్యం బాగోలేదు — ",
        "kn": "ಕ್ಷಮಿಸಿ, ಆರೋಗ್ಯ ಸರಿ ಇಲ್ಲ — ",
        "ml": "ക്ഷമിക്കണം, സുഖമില്ല — ",
    }

    @staticmethod
    def _collapse_char_runs(s: str) -> str:
        return re.sub(r"(.)\1+", r"\1", s).strip()

    def translate(self, tokens: Sequence[str], lang: str = "hi", facial_intent: str = "neutral") -> str:
        """Translates an ISL gloss token sequence into the specified Indic language."""
        base = self._translate_base(tokens, lang=lang)
        return self._apply_indic_facial_intent(base, lang=lang, facial_intent=facial_intent, tokens=tokens)

    _TOKEN_ALIASES = {
        "TOMMOROW": "TOMORROW",
        "UMBERLLA": "UMBRELLA",
    }

    def _lookup_token(self, token: str, norm_lang: str) -> Optional[str]:
        tok_space = self._TOKEN_ALIASES.get(token.replace("_", " "), token.replace("_", " "))
        tok_norm = self._collapse_char_runs(tok_space) if len(tok_space) > 1 else tok_space
        for candidate in (tok_space, tok_norm, token):
            if candidate in INDIC_LEXICON and norm_lang in INDIC_LEXICON[candidate]:
                return INDIC_LEXICON[candidate][norm_lang]
            if candidate in CANONICAL_INDIC_IDIOMS and norm_lang in CANONICAL_INDIC_IDIOMS[candidate]:
                return CANONICAL_INDIC_IDIOMS[candidate][norm_lang].rstrip("।.")
        return None

    def _translate_base(self, tokens: Sequence[str], lang: str = "hi") -> str:
        if not tokens:
            return ""

        clean_tokens = [
            self._TOKEN_ALIASES.get(str(t).strip().upper().replace("_", " "), str(t).strip().upper().replace("_", " "))
            for t in tokens
            if str(t).strip()
        ]
        if not clean_tokens:
            return ""

        norm_lang = lang.split("-")[0].lower()
        if norm_lang not in self.SUPPORTED_LANGUAGES:
            norm_lang = "hi"

        sentence_key = " ".join(clean_tokens)
        if sentence_key in CANONICAL_INDIC_IDIOMS and norm_lang in CANONICAL_INDIC_IDIOMS[sentence_key]:
            return CANONICAL_INDIC_IDIOMS[sentence_key][norm_lang]

        if len(clean_tokens) == 1 and clean_tokens[0] in CANONICAL_INDIC_IDIOMS:
            idiom_dict = CANONICAL_INDIC_IDIOMS[clean_tokens[0]]
            if norm_lang in idiom_dict:
                return idiom_dict[norm_lang]

        # 2. Fingerspelling Run Collapsing
        joined_chars = "".join(clean_tokens).replace(" ", "")
        collapsed_word = self._collapse_char_runs(joined_chars)

        if collapsed_word in CANONICAL_INDIC_IDIOMS and norm_lang in CANONICAL_INDIC_IDIOMS[collapsed_word]:
            return CANONICAL_INDIC_IDIOMS[collapsed_word][norm_lang]

        if collapsed_word in INDIC_LEXICON and norm_lang in INDIC_LEXICON[collapsed_word]:
            stem = INDIC_LEXICON[collapsed_word][norm_lang]
            return f"{stem}।" if norm_lang == "hi" else f"{stem}."

        if len(collapsed_word) > 2 and collapsed_word[:-1] in CANONICAL_INDIC_IDIOMS:
            return CANONICAL_INDIC_IDIOMS[collapsed_word[:-1]][norm_lang]

        # 3. Single Alphabet Letter
        if len(clean_tokens) == 1 and len(clean_tokens[0]) == 1 and clean_tokens[0].isalpha():
            letter = clean_tokens[0]
            prefix = self.LETTER_PREFIX.get(norm_lang, "ಅಕ್ಷರ")
            return f"{prefix} {letter}।" if norm_lang == "hi" else f"{prefix} {letter}."

        # 4. Compositional SOV + Modal + Negation Clause Translation
        merged_tokens: List[str] = []
        alpha_run: List[str] = []
        for t in clean_tokens:
            if len(t) == 1 and t.isalpha():
                alpha_run.append(t)
            else:
                if len(alpha_run) >= 2:
                    merged_tokens.append("".join(alpha_run))
                elif alpha_run:
                    merged_tokens.append(alpha_run[0])
                alpha_run.clear()
                merged_tokens.extend(_CONTRACTED_NEGATIONS.get(t, [t]))
        if len(alpha_run) >= 2:
            merged_tokens.append("".join(alpha_run))
        elif alpha_run:
            merged_tokens.append(alpha_run[0])

        is_question = any(t in _WH_TOKENS for t in merged_tokens)
        has_negation = any(t in _NEGATION_TOKENS for t in merged_tokens)
        has_experiencer = any(t in _EXPERIENCER_PREDICATES for t in merged_tokens)

        content_tokens: List[str] = []
        for idx, token in enumerate(merged_tokens):
            if token in _NEGATION_TOKENS:
                continue
            if idx == 0 and token == "I" and has_experiencer:
                content_tokens.append("ME")
            else:
                content_tokens.append(token)

        translated_words: List[str] = []
        negation_folded = False

        for idx, token in enumerate(content_tokens):
            is_last_predicate = idx == len(content_tokens) - 1
            if has_negation and is_last_predicate and token in MODAL_NEGATION_ENDINGS:
                neg_form = MODAL_NEGATION_ENDINGS[token].get(norm_lang)
                if neg_form:
                    translated_words.append(neg_form)
                    negation_folded = True
                    continue

            surface = self._lookup_token(token, norm_lang)
            translated_words.append(surface if surface is not None else token)

        if has_negation and not negation_folded and "NOT" in INDIC_LEXICON:
            existing_joined = " ".join(translated_words)
            if not self.has_negation(existing_joined, norm_lang):
                translated_words.append(INDIC_LEXICON["NOT"][norm_lang])

        result = " ".join(translated_words)
        if is_question:
            if not result.endswith("?"):
                result += "?"
        elif norm_lang == "hi" and not result.endswith(("।", ".")):
            result += "।"
        elif not result.endswith((".", "।")):
            result += "."

        return result

    def _apply_indic_facial_intent(
        self,
        text: str,
        lang: str,
        facial_intent: str,
        tokens: Optional[Sequence[str]] = None,
    ) -> str:
        intent = (facial_intent or "neutral").strip().lower()
        if not text or intent in ("", "neutral"):
            return text
        norm_lang = lang.split("-")[0].lower()
        if norm_lang not in self.SUPPORTED_LANGUAGES:
            norm_lang = "hi"
        core = text.rstrip("।.!?").strip()

        raw_toks = [str(t).strip().upper().replace(" ", "_") for t in (tokens or []) if str(t).strip()]
        speech_acts = {
            "HELLO", "NAMASTE", "GOOD_MORNING", "GOOD_AFTERNOON", "GOOD_EVENING", "GOOD_NIGHT",
            "THANK_YOU", "THANKYOU", "PLEASE", "SORRY", "WELCOME", "YES", "NO", "NOT",
            "HELP", "PAIN", "WATER", "FOOD", "EAT", "DRINK", "DOCTOR", "MEDICINE", "EXCUSE_ME",
        }
        is_isolated = bool(
            (len(raw_toks) == 1 and raw_toks[0] not in speech_acts)
            or (raw_toks and all(len(t) == 1 for t in raw_toks) and "".join(raw_toks) not in speech_acts)
        )
        if is_isolated:
            if intent == "question_surprise":
                return f"{core}?"
            if intent in ("happy_polite", "angry_negation", "distress_pain"):
                return f"{core}!"
            if intent == "sad_unwell":
                return f"{core}..."
            return text

        if intent == "question_surprise":
            if text.endswith("?"):
                return text
            if norm_lang == "hi" and not core.startswith("क्या "):
                return f"क्या {core}?"
            return f"{core}?"

        if intent == "happy_polite":
            pfx = self._POLITE_PREFIX.get(norm_lang, "")
            out = core if core.startswith(pfx.strip()) else f"{pfx}{core}"
            return f"{out}।" if norm_lang == "hi" else f"{out}."

        if intent == "angry_negation":
            pfx = self._FIRM_PREFIX.get(norm_lang, "")
            out = core if core.startswith(pfx.strip()) else f"{pfx}{core}"
            return f"{out}!"

        if intent == "distress_pain":
            pfx = self._URGENT_PREFIX.get(norm_lang, "")
            out = core if core.startswith(pfx.strip()) else f"{pfx}{core}"
            return f"{out}!"

        if intent == "sad_unwell":
            medical = {"PAIN", "FEVER", "SICK", "DOCTOR", "MEDICINE", "HOSPITAL", "UNWELL", "HEADACHE"}
            if any(t in medical for t in raw_toks):
                pfx = self._UNWELL_PREFIX.get(norm_lang, "")
            else:
                pfx = self._SAD_PREFIX.get(norm_lang, "")
            out = core if core.startswith(pfx.strip()[:6]) else f"{pfx}{core}"
            return f"{out}।" if norm_lang == "hi" else f"{out}."

        return text

    @classmethod
    def has_negation(cls, text: str, lang: str) -> bool:
        """Checks whether Indic text already carries negative inflection or negation marker."""
        norm_lang = lang.split("-")[0].lower()
        markers = cls.NEGATIVE_MARKERS_BY_LANG.get(norm_lang, ())
        if any(m in text for m in markers):
            return True
        if norm_lang == "hi":
            words = [w.strip("।,.!?\"'() ") for w in text.split()]
            return "ना" in words
        return False

    def translate_all(self, tokens: Sequence[str], facial_intent: str = "neutral") -> Dict[str, str]:
        """Returns translations for all supported Indic languages simultaneously."""
        return {
            lang: self.translate(tokens, lang=lang, facial_intent=facial_intent)
            for lang in self.SUPPORTED_LANGUAGES
        }


# Singleton instance
indic_transformer = IndicTransformer()
