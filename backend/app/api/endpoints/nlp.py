"""
SETU — Natural Language Processing & Sign Language Translation (SLT) API.

Provides endpoints for:
1. Fingerspelling lexical & phonological auto-correction.
2. Multilingual ISL Gloss-to-Text translation (English, Hindi, Tamil, Telugu, Kannada).
3. Reverse English-to-ISL Gloss synthesis for bi-directional communication.
4. Linguistic syntax analysis and NMM (Non-Manual Marker) grammatical inflection.
"""

from __future__ import annotations

from collections import OrderedDict
import logging
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field

from backend.app.services.nlp import (
    ISLGlossParser,
    indic_transformer,
    syntax_transformer,
    spell_corrector,
    neural_translator,
)

logger = logging.getLogger("setu.backend.api.nlp")

router = APIRouter(prefix="/v1/nlp", tags=["nlp"])

_parser = ISLGlossParser()

SUPPORTED_LANGUAGES = [
    {"code": "en", "name": "English", "native": "English", "alignment": "SVO"},
    {"code": "hi", "name": "Hindi", "native": "हिन्दी", "alignment": "SOV"},
    {"code": "ta", "name": "Tamil", "native": "தமிழ்", "alignment": "SOV"},
    {"code": "te", "name": "Telugu", "native": "తెలుగు", "alignment": "SOV"},
    {"code": "kn", "name": "Kannada", "native": "ಕನ್ನಡ", "alignment": "SOV"},
    {"code": "ml", "name": "Malayalam", "native": "മലയാളം", "alignment": "SOV"},
]


class SpellCorrectionRequest(BaseModel):
    text: str = Field(..., description="Fingerspelled string or word (e.g. 'THAMK')")
    max_cost: float = Field(1.4, description="Maximum phonological Levenshtein cost threshold")


class SpellCorrectionResponse(BaseModel):
    original: str
    corrected: str
    modified: bool


class TranslateRequest(BaseModel):
    tokens: Optional[List[str]] = Field(None, description="Sequence of ISL gloss tokens (e.g. ['ME', 'WATER', 'DRINK'])")
    text: Optional[str] = Field(None, description="Space-separated ISL gloss string (e.g. 'ME WATER DRINK')")
    target_languages: Optional[List[str]] = Field(
        default=["en", "hi", "ta", "te", "kn", "ml"],
        description="Target language codes to generate"
    )
    is_question: bool = Field(False, description="Whether non-manual facial marker indicates a question")
    is_negation: bool = Field(False, description="Whether non-manual head nod/shake indicates negation")
    facial_intent: str = Field("neutral", description="Facial meaning-shift intent (neutral|question_surprise|happy_polite|angry_negation|distress_pain|sad_unwell)")


class TranslateResponse(BaseModel):
    input_tokens: List[str]
    translations: Dict[str, str]
    canonical_match: bool
    fluent_english: str
    rule_applied: Optional[str] = None
    facial_intent: str = "neutral"


class ReverseGlossRequest(BaseModel):
    text: str = Field(..., description="English sentence to convert to ISL gloss tokens (e.g. 'What is your name?')")


class ReverseGlossResponse(BaseModel):
    input_text: str
    gloss_tokens: List[str]
    gloss_string: str


@router.get("/languages", response_model=None)
async def get_supported_languages() -> Dict[str, Any]:
    """Returns the list of supported spoken/written languages for ISL translation."""
    return {"languages": SUPPORTED_LANGUAGES}


@router.get("/status", response_model=None)
async def get_nlp_status() -> Dict[str, Any]:
    """Returns readiness and diagnostics for all NLP translation subsystems."""
    return {
        "status": "ready",
        "spell_corrector": {
            "dictionary_size": len(spell_corrector.dictionary),
            "phonological_confusion_pairs": len(spell_corrector.weighted_distance.__code__.co_consts),
        },
        "syntax_transformer": "ready",
        "indic_transformer": {
            "supported_languages": ["hi", "ta", "te", "kn", "ml"],
            "direct_sov_alignment": True,
        },
        "neural_translator": {
            "is_loaded": getattr(neural_translator, "is_loaded", False),
            "mode": "main" if getattr(neural_translator, "is_loaded", False) else "fallback_rules",
            "device": getattr(neural_translator, "device", "cpu"),
            "model_id": getattr(neural_translator, "model_id", "Qwen/Qwen2.5-0.5B-Instruct"),
        },
    }


@router.post("/correct", response_model=SpellCorrectionResponse)
async def correct_spelling(request: SpellCorrectionRequest) -> SpellCorrectionResponse:
    """Auto-corrects fingerspelled words using phonological Levenshtein costs."""
    clean = request.text.strip().upper()
    if not clean:
        return SpellCorrectionResponse(original="", corrected="", modified=False)

    corrected = spell_corrector.correct(clean, max_cost_threshold=request.max_cost)
    return SpellCorrectionResponse(
        original=clean,
        corrected=corrected,
        modified=(clean != corrected),
    )


@router.post("/translate", response_model=TranslateResponse)
async def translate_gloss(request: TranslateRequest) -> TranslateResponse:
    """Translates ISL gloss tokens into English (SVO) and Indic languages (SOV)."""
    raw_tokens: List[str] = []
    if request.tokens:
        raw_tokens = [t.strip().upper() for t in request.tokens if t.strip()]
    elif request.text:
        raw_tokens = [t.strip().upper() for t in request.text.strip().split() if t.strip()]

    if not raw_tokens:
        return TranslateResponse(
            input_tokens=[],
            translations={"en": ""},
            canonical_match=False,
            fluent_english="",
        )

    # 1. Lexical validation & gloss normalization on single-letter fingerspelling runs
    import re
    collapsed_raw = [re.sub(r'(.)\1+', r'\1', t) if len(t) == 1 else t for t in raw_tokens]

    clean_tokens: List[str] = []
    i = 0
    while i < len(collapsed_raw):
        if len(collapsed_raw[i]) == 1:
            run: List[str] = []
            while i < len(collapsed_raw) and len(collapsed_raw[i]) == 1:
                run.append(collapsed_raw[i])
                i += 1
            word = "".join(run)
            gloss_word, is_meaningful, _ = spell_corrector.validate_and_gloss_word(
                word,
                prev_tokens=clean_tokens,
                neural_translator=neural_translator,
            )
            if is_meaningful and gloss_word:
                clean_tokens.append(gloss_word)
        else:
            clean_tokens.append(collapsed_raw[i])
            i += 1

    # 2. Active Facial Intent Resolution
    active_intent = (request.facial_intent or "neutral").strip().lower()
    if active_intent == "neutral":
        if request.is_negation:
            pass
        elif request.is_question:
            active_intent = "question_surprise"

    rule_match = _parser.match_rule(clean_tokens)
    canonical = rule_match is not None
    used_neural = False
    english_parsed = ""

    # 3. Main Model: Qwen2.5-0.5B (with rule/syntax engine strictly as offline fallback)
    if getattr(neural_translator, "is_loaded", False):
        try:
            q_tokens = list(clean_tokens)
            if request.is_negation and not any(t in ("NOT", "NO", "NEVER") for t in q_tokens):
                q_tokens.append("NOT")
            neural_out = neural_translator.translate(q_tokens, facial_intent=active_intent)
            if neural_out:
                english_parsed = neural_out
                used_neural = True
        except Exception as exc:
            logger.debug("Qwen main translator failed in /translate, falling back: %s", exc)

    if not english_parsed:
        if canonical and (request.facial_intent or "neutral").strip().lower() == "neutral" and not request.is_question:
            english_parsed = rule_match
        else:
            transformed = syntax_transformer.transform(clean_tokens, facial_intent=active_intent)
            if canonical:
                english_parsed = transformed or syntax_transformer._apply_facial_intent(
                    rule_match, clean_tokens, active_intent
                )
            else:
                fallback_gloss = _parser.parse_gloss(clean_tokens)
                english_parsed = transformed or syntax_transformer._apply_facial_intent(
                    fallback_gloss, clean_tokens, active_intent
                )

    # 4. Indic Multilingual Translation
    indic_translations = indic_transformer.translate_all(clean_tokens, facial_intent=active_intent)

    translations: Dict[str, str] = {"en": english_parsed}
    for lang, trans in indic_translations.items():
        if not request.target_languages or lang in request.target_languages:
            translations[lang] = trans

    # 5. Legacy NMM flags when facial_intent is neutral
    if request.is_negation and active_intent != "angry_negation":
        en_low = translations["en"].lower()
        if not any(neg in en_low for neg in (" not", "n't", "no ")):
            neg_en = syntax_transformer.transform(clean_tokens + ["NOT"], facial_intent=active_intent)
            if neg_en and any(neg in neg_en.lower() for neg in (" not", "n't", "no")):
                translations["en"] = neg_en
            else:
                translations["en"] = f"Not {translations['en'].lstrip()}"
        for lang_code in list(translations.keys()):
            if lang_code == "en":
                continue
            if not indic_transformer.has_negation(translations[lang_code], lang_code):
                neg_ind = indic_transformer.translate(
                    clean_tokens + ["NOT"], lang=lang_code, facial_intent=active_intent
                )
                if neg_ind:
                    translations[lang_code] = neg_ind
        for lang, neg_sfx in [("hi", " नहीं"), ("ta", " இல்லை"), ("te", " లేదు"), ("kn", " ಇಲ್ಲ"), ("ml", " ഇല്ല")]:
            if lang in translations and neg_sfx.strip() not in translations[lang]:
                translations[lang] = translations[lang].rstrip("।.").strip() + neg_sfx

    if request.is_question:
        if not translations["en"].endswith("?"):
            translations["en"] = translations["en"].rstrip(".").strip() + "?"
        for lang in translations:
            if lang != "en" and not translations[lang].endswith("?"):
                translations[lang] = translations[lang].rstrip("।.").strip() + "?"

    return TranslateResponse(
        input_tokens=clean_tokens,
        translations=translations,
        canonical_match=canonical,
        fluent_english=translations["en"],
        rule_applied=(
            "qwen2.5_main+facial_meaning_shift"
            if (used_neural and active_intent != "neutral")
            else ("qwen2.5_main" if used_neural else ("facial_meaning_shift" if active_intent != "neutral" else ("canonical_idiom" if canonical else "syntax_transformer")))
        ),
        facial_intent=active_intent,
    )


@router.post("/to-gloss", response_model=ReverseGlossResponse)
async def english_to_isl_gloss(request: ReverseGlossRequest) -> ReverseGlossResponse:
    """
    Transforms English text into Indian Sign Language (ISL) gloss tokens.
    Converts English SVO structures into ISL SOV syntax and strips tense/articles.
    Prepares for bi-directional avatars or ISL generation.
    """
    import re
    text = request.text.strip()
    if not text:
        return ReverseGlossResponse(input_text="", gloss_tokens=[], gloss_string="")

    # Replace multi-word conversational ISL expressions & contractions in-place
    normalized = re.sub(r"(\w+)'(T|LL|RE|VE|M|S)\b", r"\1_\2", text.upper())
    normalized = (
        normalized.replace("DON_T", "NOT")
        .replace("DOESN_T", "NOT")
        .replace("DIDN_T", "NOT")
        .replace("WON_T", "NOT")
        .replace("CAN_T", "CANNOT")
        .replace("I_M", "I")
        .replace("YOU_RE", "YOU")
    )
    clean = re.sub(r"[^\w\s]", " ", normalized)
    phrase_rules = [
        (r"\bWHAT\s+IS\s+YOUR\s+NAME\b|\bWHATS\s+YOUR\s+NAME\b", "YOU NAME WHAT"),
        (r"\bHOW\s+ARE\s+(YOU|U)\b|\bHOW\s+DO\s+YOU\s+DO\b", "HOW_ARE_YOU"),
        (r"\bGOOD\s+MORNING\b", "GOOD_MORNING"),
        (r"\bGOOD\s+AFTERNOON\b", "GOOD_AFTERNOON"),
        (r"\bGOOD\s+NIGHT\b", "GOOD_NIGHT"),
        (r"\bTHANK\s+YOU\s+SO\s+MUCH\b|\bTHANK\s+YOU\s+VERY\s+MUCH\b|\bTHANKS\s+A\s+LOT\b|\bTHANK\s+YOU\b", "THANK_YOU"),
        (r"\bNICE\s+TO\s+MEET\s+YOU\b|\bGLAD\s+TO\s+MEET\s+YOU\b", "FRIEND HAPPY MEET"),
        (r"\bEXCUSE\s+ME\b", "EXCUSE_ME"),
        (r"\bSIGN\s+LANGUAGE\b", "SIGN"),
        (r"\bWHAT\s+TIME\s+IS\s+IT\b|\bWHAT\s+IS\s+THE\s+TIME\b", "TIME WHAT"),
        (r"\bYOU\s+ARE\s+WELCOME\b|\bYOURE\s+WELCOME\b", "WELCOME"),
        (r"\bCHEST\s+PAIN\b", "CHEST_PAIN"),
        (r"\bBLOOD\s+PRESSURE\b", "BLOOD_PRESSURE"),
    ]
    for pat, repl in phrase_rules:
        clean = re.sub(pat, f" {repl} ", clean)

    # Use Qwen2.5 as the MAIN English -> ISL gloss converter when loaded, then apply SOV invariants
    qwen_gloss_words: List[str] = []
    if getattr(neural_translator, "is_loaded", False):
        try:
            qwen_gloss_words = neural_translator.english_to_gloss(text)
        except Exception as exc:
            logger.debug("Qwen english_to_gloss fallback to regex: %s", exc)

    if qwen_gloss_words:
        # Enforce negation token if original sentence contained negation words
        raw_up = clean.split()
        if any(neg in raw_up for neg in ("NOT", "NO", "NEVER", "CANNOT")) and not any(
            neg in qwen_gloss_words for neg in ("NOT", "NO", "NEVER", "CANNOT")
        ):
            qwen_gloss_words.append("NOT")
        words = qwen_gloss_words
    else:
        words = clean.split()

    # Common English stopwords / filler words not signed in ISL
    ISL_OMIT = {
        "A", "AN", "THE", "IS", "AM", "ARE", "WAS", "WERE", "BE", "BEEN", "BEING",
        "TO", "OF", "IN", "ON", "AT", "FOR", "WITH", "AND", "OR", "BUT", "IT",
        "DO", "DOES", "DID", "WILL", "WOULD", "CAN", "COULD", "SHALL", "SHOULD",
        "SO", "VERY", "MUCH", "REALLY", "JUST",
    }
    SYNONYMS = {
        "HI": "HELLO", "HEY": "HELLO", "THANKS": "THANK_YOU", "THANK": "THANK_YOU",
        "NEED": "WANT", "REQUIRE": "WANT", "I": "ME", "MINE": "ME",
        "YOUR": "YOU", "YOURS": "YOU", "HOUSE": "HOME", "CLINIC": "HOSPITAL",
        "AMBULANCE": "HOSPITAL", "DRINKING": "DRINK", "EATING": "EAT",
        "SLEEPING": "SLEEP", "CRYING": "CRY", "GOING": "GO", "COMING": "COME",
        "WORKING": "WORK", "STUDYING": "STUDY", "READING": "READ", "WRITING": "WRITE",
        "DOCTORS": "DOCTOR", "HOSPITALS": "HOSPITAL", "FRIENDS": "FRIEND",
        "BROTHERS": "BROTHER", "SISTERS": "SISTER", "RUPEE": "RUPEES",
        "HURT": "PAIN", "HURTS": "PAIN", "ACHE": "PAIN", "SICK": "PAIN",
    }

    filtered = [SYNONYMS.get(w, w) for w in words if w not in ISL_OMIT]
    if not filtered:
        filtered = [SYNONYMS.get(w, w) for w in words]

    # Reposition ISL TIME markers to start, WH & NEG markers to end, and reorder SVO -> SOV
    WH_SET = {"WHAT", "WHERE", "WHEN", "WHY", "HOW", "WHO", "WHICH"}
    NEG_SET = {"NOT", "NO", "NEVER", "CANNOT"}
    TIME_SET = {"TODAY", "TOMORROW", "YESTERDAY", "NOW", "MORNING", "AFTERNOON", "EVENING", "NIGHT"}
    SUBJ_SET = {"ME", "I", "YOU", "HE", "SHE", "WE", "THEY", "MY", "MOTHER", "FATHER", "BROTHER", "SISTER", "FRIEND", "DOCTOR", "TEACHER", "STUDENT"}
    VERB_SET = {"WANT", "DRINK", "EAT", "GO", "COME", "SLEEP", "STUDY", "WORK", "WRITE", "READ", "BUY", "PAY", "HELP", "LIKE", "LOVE", "KNOW", "SEE", "GIVE", "TAKE", "CRY"}

    time_tokens = [w for w in filtered if w in TIME_SET]
    wh_tokens = [w for w in filtered if w in WH_SET]
    neg_tokens = [w for w in filtered if w in NEG_SET]
    core_tokens = [w for w in filtered if w not in TIME_SET and w not in WH_SET and w not in NEG_SET]

    if not wh_tokens and len(core_tokens) >= 2:
        # Collect leading subject tokens (e.g. ["MY", "BROTHER"] or ["ME"])
        s_end = 0
        while s_end < len(core_tokens) and core_tokens[s_end] in SUBJ_SET:
            s_end += 1
        subj_part = core_tokens[:s_end]
        pred_part = core_tokens[s_end:]
        pred_verbs = [w for w in pred_part if w in VERB_SET]
        pred_objs = [w for w in pred_part if w not in VERB_SET]
        if pred_verbs and pred_objs:
            # In multi-verb WANT+DRINK+WATER clauses, put objects before embedded verb then modal
            pred_ordered = pred_objs + (list(reversed(pred_verbs)) if pred_verbs[0] == "WANT" and len(pred_verbs) > 1 else pred_verbs)
            core_tokens = subj_part + pred_ordered

    gloss_tokens = time_tokens + core_tokens + wh_tokens + neg_tokens

    return ReverseGlossResponse(
        input_text=text,
        gloss_tokens=gloss_tokens,
        gloss_string=" ".join(gloss_tokens),
    )


class TTSRequest(BaseModel):
    text: str = Field(..., description="Text to synthesize into speech audio")
    language: str = Field("en-IN", description="Target language/locale code (en-IN, hi-IN, ta-IN, te-IN, kn-IN, ml-IN)")
    facial_intent: str = Field("neutral", description="Facial meaning-shift class for vocal prosody modulation")


_EDGE_TTS_VOICES: Dict[str, str] = {
    "en": "en-IN-NeerjaNeural",
    "hi": "hi-IN-SwaraNeural",
    "ta": "ta-IN-PallaviNeural",
    "te": "te-IN-ShrutiNeural",
    "kn": "kn-IN-SapnaNeural",
    "ml": "ml-IN-SobhanaNeural",
}

_EDGE_TTS_PROSODY: Dict[str, Dict[str, str]] = {
    "neutral": {"rate": "+0%", "pitch": "+0Hz"},
    "question_surprise": {"rate": "+2%", "pitch": "+14Hz"},
    "happy_polite": {"rate": "-2%", "pitch": "+8Hz"},
    "angry_negation": {"rate": "-5%", "pitch": "-10Hz"},
    "distress_pain": {"rate": "+14%", "pitch": "+12Hz"},
    "sad_unwell": {"rate": "-12%", "pitch": "-8Hz"},
}

_TTS_AUDIO_CACHE: "OrderedDict[tuple[str, str, str, str], bytes]" = OrderedDict()
_TTS_CACHE_MAX = 64


@router.post("/tts")
async def synthesize_speech(request: TTSRequest) -> Response:
    """Synthesizes natural neural speech audio (MP3) across English and all 5 Indic languages."""
    clean_text = (request.text or "").strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="TTS text cannot be empty")
    if len(clean_text) > 1000:
        clean_text = clean_text[:1000]

    lang_prefix = (request.language or "en-IN").split("-")[0].split("_")[0].lower()
    voice = _EDGE_TTS_VOICES.get(lang_prefix, _EDGE_TTS_VOICES["en"])
    intent = (request.facial_intent or "neutral").strip().lower()
    prosody = _EDGE_TTS_PROSODY.get(intent, _EDGE_TTS_PROSODY["neutral"])

    cache_key = (clean_text, voice, prosody["rate"], prosody["pitch"])
    cached = _TTS_AUDIO_CACHE.get(cache_key)
    if cached is not None:
        _TTS_AUDIO_CACHE.move_to_end(cache_key)
        return Response(content=cached, media_type="audio/mpeg", headers={"X-TTS-Voice": voice, "X-TTS-Cache": "hit"})

    try:
        import edge_tts

        comm = edge_tts.Communicate(clean_text, voice, rate=prosody["rate"], pitch=prosody["pitch"])
        buf = bytearray()
        async for chunk in comm.stream():
            if chunk.get("type") == "audio":
                buf.extend(chunk["data"])
        audio_bytes = bytes(buf)
        if not audio_bytes:
            raise RuntimeError("Empty audio stream from edge_tts")

        _TTS_AUDIO_CACHE[cache_key] = audio_bytes
        if len(_TTS_AUDIO_CACHE) > _TTS_CACHE_MAX:
            _TTS_AUDIO_CACHE.popitem(last=False)

        return Response(content=audio_bytes, media_type="audio/mpeg", headers={"X-TTS-Voice": voice, "X-TTS-Cache": "miss"})
    except Exception as exc:
        logger.warning("Neural TTS synthesis failed (%s): %s", voice, exc)
        raise HTTPException(status_code=503, detail=f"Neural TTS unavailable: {exc}")

