"""
SETU — Intelligent ISL Gloss-to-English Syntax Transformer.

Transforms Indian Sign Language (ISL) gloss sequences (which naturally follow
Subject-Object-Verb [SOV] structure with clause-final question words and negation)
into grammatically fluent, properly punctuated English sentences.

Linguistic Invariants Handled:
1. SOV -> SVO transformation: ("ME", "WATER", "WANT") -> "I would like some water."
2. Final Wh-word fronting: ("YOU", "LIVE", "WHERE") -> "Where do you live?"
3. Final negation scoping: ("I", "TEA", "LIKE", "NOT") -> "I do not like tea."
4. Copula & auxiliary insertion: ("HE", "TEACHER") -> "He is a teacher."
5. Pronoun case normalization: "ME" in subject position -> "I".
6. Fingerspelling concatenation and dictionary auto-correction.
"""

from __future__ import annotations

import difflib
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from backend.app.services.nlp.spell_corrector import spell_corrector

# Common ISL Vocabulary Taggers
PRONOUNS_SUBJECT: Dict[str, str] = {
    "ME": "I",
    "I": "I",
    "YOU": "you",
    "HE": "he",
    "SHE": "she",
    "WE": "we",
    "THEY": "they",
}

PRONOUNS_POSSESSIVE: Dict[str, str] = {
    "MY": "my",
    "YOUR": "your",
    "HIS": "his",
    "HER": "her",
    "OUR": "our",
}

WH_WORDS: Dict[str, str] = {
    "WHAT": "What",
    "WHERE": "Where",
    "WHEN": "When",
    "WHY": "Why",
    "HOW": "How",
    "WHO": "Who",
    "WHICH": "Which",
}

VERBS: Dict[str, Dict[str, str]] = {
    "WANT": {"base": "want", "present_3s": "wants", "ing": "wanting"},
    "NEED": {"base": "need", "present_3s": "needs", "ing": "needing"},
    "BUY": {"base": "buy", "present_3s": "buys", "ing": "buying"},
    "TAKE": {"base": "take", "present_3s": "takes", "ing": "taking"},
    "PAY": {"base": "pay", "present_3s": "pays", "ing": "paying"},
    "GIVE": {"base": "give", "present_3s": "gives", "ing": "giving"},
    "CHECK": {"base": "check", "present_3s": "checks", "ing": "checking"},
    "WAIT": {"base": "wait", "present_3s": "waits", "ing": "waiting"},
    "WRITE": {"base": "write", "present_3s": "writes", "ing": "writing"},
    "DRINK": {"base": "drink", "present_3s": "drinks", "ing": "drinking"},
    "EAT": {"base": "eat", "present_3s": "eats", "ing": "eating"},
    "GO": {"base": "go", "present_3s": "goes", "ing": "going"},
    "COME": {"base": "come", "present_3s": "comes", "ing": "coming"},
    "READ": {"base": "read", "present_3s": "reads", "ing": "reading"},
    "HELP": {"base": "help", "present_3s": "helps", "ing": "helping"},
    "CALL": {"base": "call", "present_3s": "calls", "ing": "calling"},
    "LIKE": {"base": "like", "present_3s": "likes", "ing": "liking"},
    "MEET": {"base": "meet", "present_3s": "meets", "ing": "meeting"},
    "SLEEP": {"base": "sleep", "present_3s": "sleeps", "ing": "sleeping"},
    "WORK": {"base": "work", "present_3s": "works", "ing": "working"},
    "UNDERSTAND": {"base": "understand", "present_3s": "understands", "ing": "understanding"},
    "KNOW": {"base": "know", "present_3s": "knows", "ing": "knowing"},
    "LIVE": {"base": "live", "present_3s": "lives", "ing": "living"},
    "STUDY": {"base": "study", "present_3s": "studies", "ing": "studying"},
    "SEE": {"base": "see", "present_3s": "sees", "ing": "seeing"},
}

NOUNS: Set[str] = {
    "WATER", "FOOD", "TEA", "COFFEE", "BOOK", "HOME", "HOSPITAL", "DOCTOR",
    "TRAIN", "BUS", "SCHOOL", "COLLEGE", "MONEY", "PHONE", "NAME", "TIME",
    "MEDICINE", "HELP", "FRIEND", "FAMILY", "MOTHER", "FATHER", "TEACHER",
    "MORNING", "EVENING", "NIGHT", "DAY", "CLASS", "EXAM",
    "PAIN", "FEVER", "COUGH", "HEADACHE", "ALLERGY", "BANK", "ACCOUNT",
    "ATM", "CHEQUE", "CARD", "BALANCE", "SIGNATURE",
}

TIME_MARKERS: Dict[str, str] = {
    "TODAY": "today",
    "TOMORROW": "tomorrow",
    "YESTERDAY": "yesterday",
    "NOW": "now",
    "MORNING": "in the morning",
    "EVENING": "in the evening",
    "NIGHT": "tonight",
}

_SPEECH_ACT_SINGLETONS: Set[str] = {
    "HELLO", "NAMASTE", "GOOD_MORNING", "GOOD_AFTERNOON", "GOOD_EVENING", "GOOD_NIGHT",
    "THANK_YOU", "THANKYOU", "PLEASE", "SORRY", "WELCOME", "YES", "NO", "NOT",
    "HELP", "PAIN", "WATER", "FOOD", "EAT", "DRINK", "DOCTOR", "MEDICINE", "EXCUSE_ME",
}

_MEDICAL_TOKENS: Set[str] = {
    "PAIN", "SICK", "FEVER", "COUGH", "HEADACHE", "DOCTOR", "MEDICINE", "HOSPITAL", "UNWELL", "ALLERGY",
}

_ENGLISH_QUESTION_MODALS: Set[str] = {
    "CAN", "COULD", "MAY", "WOULD", "WILL", "DO", "DOES", "DID", "ARE", "IS", "AM",
}

_COURTESY_PREFIXES: Set[str] = {
    "HELLO", "NAMASTE", "GOOD_MORNING", "GOOD_AFTERNOON", "GOOD_EVENING", "GOOD_NIGHT",
    "GOODMORNING", "THANK_YOU", "THANKYOU", "WELCOME", "PLEASE", "SORRY",
}

COMMON_DICTIONARY: List[str] = [
    "HELLO", "NAMASTE", "GOOD", "MORNING", "THANK", "YOU", "PLEASE",
    "WATER", "FOOD", "DOCTOR", "HOSPITAL", "HELP", "NAME", "TIME",
    "WHERE", "WHAT", "WHEN", "WHY", "HOW", "UNDERSTAND", "STUDENT",
    "TEACHER", "COLLEGE", "SCHOOL", "TRAIN", "STATION", "MEDICINE"
]


class ISLSyntaxTransformer:
    """
    Syntactic transformation engine that maps raw ISL gloss token streams
    into fluent, punctuated, grammatically standard English sentences.
    """

    def __init__(self) -> None:
        pass

    @staticmethod
    def normalize_token(token: str) -> str:
        """Normalizes token to clean uppercase ASCII word."""
        return re.sub(r"[^\w]", "", str(token)).strip().upper()

    @staticmethod
    def _collapse_inline_fingerspelling(tokens: List[str]) -> List[str]:
        """Merges consecutive single-letter tokens of length >= 2 into spell-corrected words."""
        merged: List[str] = []
        run: List[str] = []

        def flush_run() -> None:
            if not run:
                return
            if len(run) == 1:
                merged.append(run[0])
            else:
                word = "".join(run)
                merged.append(spell_corrector.correct(word).upper())
            run.clear()

        for tok in tokens:
            if len(tok) == 1 and tok.isalpha():
                run.append(tok)
            else:
                flush_run()
                merged.append(tok)
        flush_run()
        return merged

    def transform(self, tokens: Sequence[str], facial_intent: str = "neutral") -> str:
        """Transform ISL gloss tokens into fluent English, inflected by facial intent."""
        if not tokens:
            return ""

        from backend.app.services.nlp.domain_packs import format_tokens_with_numbers_and_currency
        from backend.app.services.nlp.spell_corrector import spell_corrector

        grouped_tokens = format_tokens_with_numbers_and_currency(list(tokens))
        cleaned: List[str] = []
        for raw in grouped_tokens:
            raw_str = str(raw).strip()
            if raw_str.startswith("₹"):
                norm = "₹" + self.normalize_token(raw_str[1:])
            else:
                norm = self.normalize_token(raw_str)
            if norm and (not cleaned or cleaned[-1] != norm):
                cleaned.append(norm)

        # Merge known multi-token compound/domain phrases BEFORE spell-check
        _COMPOUNDS = {
            ("CHEST", "PAIN"): "CHEST_PAIN",
            ("BLOOD", "PRESSURE"): "BLOOD_PRESSURE",
            ("WHERE", "HURTS"): "WHERE_HURTS",
            ("GOOD", "QUESTIONS"): "GOOD_QUESTIONS",
            ("YOU", "ARE", "PERFECT"): "YOU_ARE_PERFECT",
        }
        if len(cleaned) >= 2:
            merged: List[str] = []
            idx = 0
            while idx < len(cleaned):
                if idx + 3 <= len(cleaned) and tuple(cleaned[idx : idx + 3]) in _COMPOUNDS:
                    merged.append(_COMPOUNDS[tuple(cleaned[idx : idx + 3])])
                    idx += 3
                elif idx + 2 <= len(cleaned) and tuple(cleaned[idx : idx + 2]) in _COMPOUNDS:
                    merged.append(_COMPOUNDS[tuple(cleaned[idx : idx + 2])])
                    idx += 2
                else:
                    merged.append(cleaned[idx])
                    idx += 1
            cleaned = merged

        # Spell-correct misrecognized standalone fingerspelled words
        _PRESERVE_TOKENS = {"HURTS", "QUESTIONS", "RUPEES", "CHEST_PAIN", "BLOOD_PRESSURE", "WHERE_HURTS", "GOOD_QUESTIONS", "YOU_ARE_PERFECT"}
        cleaned = [
            (
                spell_corrector.correct(t)
                if len(t) >= 3 and "_" not in t and not t.startswith("₹") and not t.isdigit() and t not in _PRESERVE_TOKENS
                else t
            )
            for t in cleaned
        ]

        # Normalize progressive Amrita/dynamic verb forms when part of a clause
        if len(cleaned) > 1:
            _PROG = {
                "DRINKING": "DRINK",
                "CRYING": "CRY",
                "SLEEPING": "SLEEP",
                "EATING": "EAT",
                "GOING": "GO",
                "COMING": "COME",
                "WORKING": "WORK",
                "READING": "READ",
                "WRITING": "WRITE",
                "STUDYING": "STUDY",
            }
            cleaned = [_PROG.get(t, t) for t in cleaned]

        if not cleaned:
            return ""

        if len(cleaned) == 1:
            token = cleaned[0]
            base_single = self._transform_core([token])
            return self._apply_facial_intent(base_single, cleaned, facial_intent)

        if all(len(t) == 1 for t in cleaned):
            spelled_word = "".join(cleaned).upper()
            corrected = spell_corrector.correct(spelled_word).capitalize()
            return self._apply_facial_intent(corrected, cleaned, facial_intent)

        cleaned = self._collapse_inline_fingerspelling(cleaned)
        base_sentence = self._transform_core(list(cleaned))
        return self._apply_facial_intent(base_sentence, cleaned, facial_intent)

    @staticmethod
    def _is_isolated_non_clause(cleaned: List[str]) -> bool:
        """True for standalone nouns/names/fingerspelling where emotion should only alter tone punctuation."""
        if not cleaned:
            return False
        if all(len(t) == 1 for t in cleaned):
            return True
        if len(cleaned) == 1:
            return cleaned[0].upper() not in _SPEECH_ACT_SINGLETONS
        return False

    @staticmethod
    def _format_english_clause(tokens: List[str]) -> str:
        """Polish already-English modal/SVO requests (e.g. ['CAN', 'I', 'GET', 'WATER'] -> 'Can I get some water?')."""
        determiners = {"a", "an", "the", "some", "any", "my", "your", "our", "his", "her", "this", "that"}
        consumables = {"water", "tea", "coffee", "food"}
        out: List[str] = []
        raw_words = [t.lower().replace("_", " ") for t in tokens]
        for idx, w in enumerate(raw_words):
            if w in consumables and (idx == 0 or raw_words[idx - 1] not in determiners):
                out.append("some")
            out.append("I" if w == "i" else w)
        if not out:
            return ""
        text = " ".join(out)
        text = text[0].upper() + text[1:]
        starts_question = tokens[0] in _ENGLISH_QUESTION_MODALS or (
            len(tokens) >= 2 and tokens[0] == "PLEASE" and tokens[1] in _ENGLISH_QUESTION_MODALS
        )
        punct = "?" if starts_question else "."
        return f"{text.rstrip('.!?')}{punct}"

    def _transform_core(self, cleaned: List[str]) -> str:
        """Baseline SVO/Wh/Negation grammar transform before facial inflection."""
        # Merge two-token common ISL compound greetings before clause parsing
        COMPOUNDS = {
            ("GOOD", "MORNING"): "GOOD_MORNING",
            ("GOOD", "AFTERNOON"): "GOOD_AFTERNOON",
            ("GOOD", "EVENING"): "GOOD_EVENING",
            ("GOOD", "NIGHT"): "GOOD_NIGHT",
            ("THANK", "YOU"): "THANK_YOU",
        }
        merged: List[str] = []
        idx_c = 0
        while idx_c < len(cleaned):
            if idx_c + 1 < len(cleaned) and (cleaned[idx_c], cleaned[idx_c + 1]) in COMPOUNDS:
                merged.append(COMPOUNDS[(cleaned[idx_c], cleaned[idx_c + 1])])
                idx_c += 2
            else:
                merged.append(cleaned[idx_c])
                idx_c += 1
        cleaned = merged

        GREETINGS_PREFIX = {
            "HELLO": "Hello",
            "NAMASTE": "Namaste",
            "GOOD_MORNING": "Good morning",
            "GOOD_AFTERNOON": "Good afternoon",
            "GOOD_EVENING": "Good evening",
            "GOOD_NIGHT": "Good night",
            "GOODMORNING": "Good morning",
            "THANK_YOU": "Thank you",
            "THANKYOU": "Thank you",
            "WELCOME": "Welcome",
        }
        greeting_prefix = ""
        if len(cleaned) >= 2 and cleaned[0] in GREETINGS_PREFIX:
            greeting_prefix = GREETINGS_PREFIX[cleaned[0]]
            cleaned = cleaned[1:]

        extra_res = self._transform_extended_clauses(cleaned, "")
        if extra_res:
            return f"{greeting_prefix}, {extra_res[0].lower()}{extra_res[1:]}" if greeting_prefix else extra_res

        last_tok = cleaned[-1]
        if last_tok in WH_WORDS:
            res = self._transform_wh_question(WH_WORDS[last_tok], cleaned[:-1])
            return f"{greeting_prefix}, {res[0].lower()}{res[1:]}" if greeting_prefix and res else res

        if cleaned[0] in WH_WORDS:
            res = self._transform_wh_question(WH_WORDS[cleaned[0]], cleaned[1:])
            return f"{greeting_prefix}, {res[0].lower()}{res[1:]}" if greeting_prefix and res else res

        if last_tok in ("NOT", "NO"):
            res = self._transform_negation(cleaned[:-1])
            return f"{greeting_prefix}, {res[0].lower()}{res[1:]}" if greeting_prefix and res else res

        if (
            last_tok not in WH_WORDS
            and (
                (cleaned[0] in _ENGLISH_QUESTION_MODALS and len(cleaned) >= 2 and (cleaned[1] in PRONOUNS_SUBJECT or cleaned[1] in {"THERE", "THIS", "THAT"}))
                or (cleaned[0] == "PLEASE" and len(cleaned) >= 3 and cleaned[1] in _ENGLISH_QUESTION_MODALS and (cleaned[2] in PRONOUNS_SUBJECT or cleaned[2] in {"THERE", "THIS", "THAT"}))
            )
        ):
            res = self._format_english_clause(cleaned)
            return f"{greeting_prefix}, {res[0].lower()}{res[1:]}" if greeting_prefix and res else res

        time_prefix = ""
        if cleaned[0] in TIME_MARKERS:
            time_prefix = TIME_MARKERS[cleaned[0]].capitalize() + ", "
            cleaned = cleaned[1:]

        if not cleaned:
            res = time_prefix.rstrip(", ") + "."
            return f"{greeting_prefix}, {res[0].lower()}{res[1:]}" if greeting_prefix else res

        extra_res = self._transform_extended_clauses(cleaned, time_prefix)
        if extra_res:
            return f"{greeting_prefix}, {extra_res[0].lower()}{extra_res[1:]}" if greeting_prefix else extra_res

        transformed = self._transform_sov(cleaned)
        if not transformed and greeting_prefix and not cleaned:
            return f"{greeting_prefix}!"
        if time_prefix and transformed:
            transformed = time_prefix + transformed[0].lower() + transformed[1:]
        if greeting_prefix:
            if transformed:
                return f"{greeting_prefix}, {transformed[0].lower()}{transformed[1:]}"
            return f"{greeting_prefix}!"

        return transformed

    def _apply_facial_intent(self, sentence: str, cleaned: List[str], facial_intent: str) -> str:
        """Modulate sentence tone/politeness from facial expression without altering core word meaning."""
        intent = (facial_intent or "neutral").strip().lower()
        if not sentence or intent in ("", "neutral"):
            return sentence

        # Isolated standalone nouns/names (e.g. 'CAT', 'RAVI', '5') keep their literal word intact;
        # emotion only shifts punctuation tone & TTS prosody rather than inverting or inventing clauses.
        if self._is_isolated_non_clause(cleaned):
            word_core = sentence.rstrip(".!?…").strip()
            if intent == "question_surprise":
                return f"{word_core}?"
            if intent in ("happy_polite", "angry_negation", "distress_pain"):
                return f"{word_core}!"
            if intent == "sad_unwell":
                return f"{word_core}..."
            return sentence

        if intent == "question_surprise":
            if sentence.endswith("?"):
                return sentence
            core = sentence.rstrip(".!").strip()
            if re.match(r"^I would like\s+", core, flags=re.IGNORECASE):
                rest = re.sub(r"^I would like\s+", "", core, flags=re.IGNORECASE)
                rest = re.sub(r",?\s*please$", "", rest, flags=re.IGNORECASE).strip()
                return f"Could I have {rest}?"
            m_be = re.match(r"^(I|You|We|They|He|She|My name)\s+(am|are|is)\s+(.+)$", core, flags=re.IGNORECASE)
            if m_be:
                subj, cop, rest = m_be.groups()
                subj_out = "I" if subj.lower() == "i" else subj.lower()
                return f"{cop.capitalize()} {subj_out} {rest}?"
            m_svo = re.match(r"^(I|You|We|They|He|She)\s+([a-z]+)\b(.*)$", core)
            if m_svo:
                subj, verb, rest = m_svo.groups()
                if subj in ("He", "She"):
                    base_v = next((v["base"] for v in VERBS.values() if v["present_3s"] == verb), verb.rstrip("s") if verb.endswith("s") else verb)
                    return f"Does {subj.lower()} {base_v}{rest}?"
                subj_out = "I" if subj == "I" else subj.lower()
                return f"Do {subj_out} {verb}{rest}?"
            return f"{core}?"

        if intent == "happy_polite":
            core = sentence.rstrip(".!").strip()
            if re.match(r"^(Can|Could|May|Would|Will|Do|Does)\s+", core, flags=re.IGNORECASE):
                q_body = core.rstrip("?").strip()
                return f"Please, {q_body[0].lower()}{q_body[1:]}?"
            if re.match(r"^I (want|need)\s+", core):
                obj = re.sub(r"^I (want|need)\s+", "", core)
                if obj.startswith("to "):
                    return f"Could I please {obj[3:]}?"
                return f"Could I please have {obj}?"
            if re.match(r"^I would like\s+", core):
                obj = re.sub(r",?\s*please$", "", core.replace("I would like ", "")).strip()
                return f"Please, I would kindly appreciate {obj}."
            if any(t in _COURTESY_PREFIXES for t in cleaned) and len(cleaned) <= 2:
                return f"{core}!"
            if "please" not in core.lower() and "thank" not in core.lower():
                punct = "?" if sentence.endswith("?") else "!"
                return f"Please, {core[0].lower()}{core[1:].rstrip('?')}{punct}"
            return f"{core}!"

        if intent == "angry_negation":
            # Stern/firm tone only — never invert positive requests/words into "I do not want ..."
            core = sentence.rstrip(".!?").strip()
            core_no_please = re.sub(r"^Please,?\s*", "", re.sub(r",?\s*please$", "", core, flags=re.IGNORECASE), flags=re.IGNORECASE).strip()
            if any(t in ("NOT", "NO", "NEVER") for t in cleaned) or re.search(r"\b(not|no|never)\b", core, flags=re.IGNORECASE):
                return f"{core}!"
            if re.match(r"^I would like\s+", core_no_please, flags=re.IGNORECASE):
                rest = re.sub(r"^I would like\s+", "", core_no_please, flags=re.IGNORECASE).strip()
                return f"I want {rest} now!"
            if re.match(r"^I (want|need)\s+", core_no_please, flags=re.IGNORECASE):
                return f"{core_no_please} right now!"
            if re.match(r"^(Can|Could|May|Would|Will|Do)\s+", core_no_please, flags=re.IGNORECASE):
                return f"{core_no_please} right now!"
            return f"{core_no_please or core}!"

        if intent == "distress_pain":
            core = sentence.rstrip(".!?").strip()
            core = re.sub(r",?\s*please\s*", "", core, flags=re.IGNORECASE).strip()
            core = re.sub(r"^Please,?\s*", "", core, flags=re.IGNORECASE).strip()
            if re.match(r"^I (want|need|would like)\s+", core, flags=re.IGNORECASE):
                rest = re.sub(r"^I (want|need|would like)\s+", "", core, flags=re.IGNORECASE).strip()
                return f"I urgently need {rest} right now!"
            if sentence.endswith("?"):
                return f"Please — {core[0].lower()}{core[1:]} right now!"
            return f"Urgent: {core[0].upper()}{core[1:]} right now!"

        if intent == "sad_unwell":
            core = sentence.rstrip(".!?").strip()
            if any(w in core.lower() for w in ("sorry", "unwell", "pain", "sick")):
                return f"{core}."
            has_medical_ctx = any(t in _MEDICAL_TOKENS for t in cleaned)
            if has_medical_ctx:
                return f"I am sorry, I am not feeling well — {core[0].lower() if core[0] != 'I' else 'I'}{core[1:]}."
            lowered = f"{core[0].lower() if core[0] != 'I' else 'I'}{core[1:]}"
            punct = "?" if sentence.endswith("?") else "..."
            return f"Sorry... {lowered}{punct}"

        return sentence

    def _transform_wh_question(self, wh: str, tokens: List[str]) -> str:
        """Transforms ISL question with clause-final wh-word into standard English."""
        if not tokens:
            return f"{wh}?"

        # Special idioms
        tok_set = set(tokens)
        if "NAME" in tok_set:
            if "YOU" in tok_set or "YOUR" in tok_set:
                return "What is your name?"
            return "What is the name?"

        if "TIME" in tok_set:
            return "What time is it?"

        if wh == "Where":
            if "YOU" in tok_set or "ME" in tok_set:
                if "LIVE" in tok_set:
                    return "Where do you live?"
                if "GO" in tok_set:
                    return "Where are you going?"
            # Object query
            subj = " ".join([t.lower() for t in tokens if t not in ("YOU", "ME")])
            if subj:
                return f"Where is the {subj}?"
            return "Where is it?"

        if wh == "Why":
            if "DELAY" in tok_set:
                return "Why is it delayed?"
            if "CANCEL" in tok_set:
                return "Why is it cancelled?"
            subj = " ".join([t.lower() for t in tokens])
            return f"Why {subj}?"

        if wh == "How":
            if "YOU" in tok_set:
                return "How are you?"
            if "MUCH" in tok_set or "COST" in tok_set:
                return "How much does it cost?"

        joined = " ".join([t.lower() for t in tokens])
        return f"{wh} is {joined}?"

    def _transform_negation(self, tokens: List[str]) -> str:
        """Transforms negated sentence: [Subject, Object, Verb, NOT] -> S does/did not V O."""
        if not tokens:
            return "No."

        subj = "I"
        verb = "want"
        obj = ""

        # Extract subject
        remaining = []
        for t in tokens:
            if t in PRONOUNS_SUBJECT and not remaining:
                subj = PRONOUNS_SUBJECT[t]
            else:
                remaining.append(t)

        # Extract verb
        found_verb = None
        other_tokens = []
        for t in remaining:
            if t in VERBS and found_verb is None:
                found_verb = VERBS[t]["base"]
            else:
                other_tokens.append(t)

        aux = "does not" if subj in ("he", "she") else "do not"
        verb_str = found_verb if found_verb else "want"
        obj_str = " ".join([t.lower() for t in other_tokens])

        if obj_str:
            return f"{subj.capitalize()} {aux} {verb_str} {obj_str}."
        return f"{subj.capitalize()} {aux} {verb_str}."

    def _transform_sov(self, tokens: List[str]) -> str:
        """Transforms Subject-Object-Verb into Subject-Verb-Object with natural auxiliaries."""
        # Check single-word greetings / needs
        if len(tokens) == 1:
            t = tokens[0]
            if t in ("HELLO", "NAMASTE"):
                return "Hello!"
            if t == "WATER":
                return "I would like some water, please."
            if t == "FOOD":
                return "I would like some food, please."
            if t == "EAT":
                return "I want to eat."
            if t == "DRINK":
                return "I want to drink."
            if t == "HELP":
                return "Please help me."
            if t in ("THANK_YOU", "THANKYOU"):
                return "Thank you very much."
            if t == "GOOD_MORNING":
                return "Good morning!"
            if t == "GOOD_NIGHT":
                return "Good night!"
            if t == "EXCUSE_ME":
                return "Excuse me."
            if t in ("I", "ME"):
                return "Me."
            _SINGLETON_DISPLAY = {
                "THANK": "Thank you.",
                "GOOD_QUESTIONS": "Good question!",
                "YOU_ARE_PERFECT": "You are perfect!",
                "AFTERNOON": "Good afternoon!",
                "NIGHT": "Good night!",
                "CHEST_PAIN": "I have chest pain.",
                "BLOOD_PRESSURE": "Please check blood pressure.",
                "WHERE_HURTS": "Where does it hurt?",
                "AADHAAR": "Here is my Aadhaar card.",
                "DRINKING": "I am drinking.",
                "CRYING": "Someone is crying.",
            }
            if t in _SINGLETON_DISPLAY:
                return _SINGLETON_DISPLAY[t]
            if t.startswith("₹") or t.isdigit():
                return f"{t}."
            return t.replace("_", " ").capitalize() + "."

        # Handle courtesy tokens after pronoun (e.g. ['I', 'THANK_YOU'] -> 'Thank you.')
        if len(tokens) == 2 and tokens[0] in PRONOUNS_SUBJECT:
            if tokens[1] in ("THANK_YOU", "THANKYOU", "THANK"):
                return "Thank you."
            if tokens[1] == "SORRY":
                return f"{PRONOUNS_SUBJECT[tokens[0]].capitalize()} {'is' if tokens[0] in ('HE', 'SHE') else 'am'} sorry."
            if tokens[1] == "WELCOME":
                return "You are welcome."

        # Handle possessive phrases (e.g. ['MY', 'NAME', 'RAVI'] -> 'My name is Ravi.')
        if len(tokens) >= 2 and tokens[0] in PRONOUNS_POSSESSIVE:
            poss = PRONOUNS_POSSESSIVE[tokens[0]].capitalize()
            if tokens[1] == "NAME":
                if len(tokens) >= 3:
                    name_val = " ".join(tok.capitalize() for tok in tokens[2:])
                    return f"{poss} name is {name_val}."
                return f"What is {poss.lower()} name?"
            rest = " ".join(tok.lower().replace("_", " ") for tok in tokens[1:])
            return f"{poss} {rest}."

        # Check for clause-final modal verbs (NEED, WANT): [Subject, Object/Action, NEED/WANT]
        if len(tokens) >= 2 and tokens[-1] in ("NEED", "WANT"):
            modal_tok = tokens[-1]
            modal_verb = VERBS[modal_tok]
            rem_tokens = tokens[:-1]
            m_subj = None
            m_action_verb = None
            m_beneficiary = None
            m_objects: List[str] = []
            for t in rem_tokens:
                if t in PRONOUNS_SUBJECT and m_subj is None and not m_objects:
                    m_subj = PRONOUNS_SUBJECT[t]
                elif t in VERBS and m_action_verb is None:
                    m_action_verb = VERBS[t]["base"]
                elif t in ("MOTHER", "FATHER", "BROTHER", "SISTER", "FRIEND", "FAMILY") and m_beneficiary is None and m_subj is None and not m_objects:
                    m_beneficiary = t.lower()
                else:
                    m_objects.append(t.lower())
            if m_subj is None:
                m_subj = "I"
            m_v_form = modal_verb["present_3s"] if m_subj in ("he", "she") else modal_verb["base"]
            m_obj_str = " ".join(m_objects)
            if m_obj_str in ("water", "tea", "coffee", "food"):
                m_obj_str = f"some {m_obj_str}"
            elif m_obj_str in ("doctor", "hospital", "book", "train", "bus") and modal_tok == "NEED":
                m_obj_str = f"a {m_obj_str}"
            for_suffix = f" for my {m_beneficiary}" if m_beneficiary else ""
            if m_action_verb and m_obj_str:
                return f"{m_subj.capitalize()} {m_v_form} to {m_action_verb} {m_obj_str}{for_suffix}."
            if m_action_verb:
                return f"{m_subj.capitalize()} {m_v_form} to {m_action_verb}{for_suffix}."
            if m_obj_str:
                return f"{m_subj.capitalize()} {m_v_form} {m_obj_str}{for_suffix}."
            return f"{m_subj.capitalize()} {m_v_form}."

        ANIMATE_SUBJECTS = {
            "MOTHER": "my mother",
            "FATHER": "my father",
            "BROTHER": "my brother",
            "SISTER": "my sister",
            "FRIEND": "my friend",
            "DOCTOR": "the doctor",
            "TEACHER": "the teacher",
            "STUDENT": "the student",
            "NURSE": "the nurse",
            "BOY": "the boy",
            "GIRL": "the girl",
        }
        subj = None
        verb = None
        objects: List[str] = []

        # In SOV sentences (e.g. FATHER WORK GO), prefer the last verb as the finite main verb
        verb_indices = [idx for idx, tok in enumerate(tokens) if tok in VERBS]
        main_verb_idx = verb_indices[-1] if verb_indices else -1

        for idx, t in enumerate(tokens):
            if subj is None and not objects and not verb:
                if t in PRONOUNS_SUBJECT:
                    subj = PRONOUNS_SUBJECT[t]
                    continue
                if t in ANIMATE_SUBJECTS and idx < (main_verb_idx if main_verb_idx >= 0 else len(tokens) - 1):
                    subj = ANIMATE_SUBJECTS[t]
                    continue
            if idx == main_verb_idx and verb is None:
                verb = VERBS[t]
            else:
                objects.append(t if t.startswith("₹") else t.replace("_", " ").lower())

        # If no explicit subject and no verb, don't invent one
        if subj is None and verb is None:
            return ""

        # If no explicit subject, default to 'I'
        if subj is None:
            subj = "I"

        obj_phrase = " ".join(objects)
        is_3s = subj in ("he", "she") or subj in ANIMATE_SUBJECTS.values()

        # If verb is found, construct SVO
        if verb is not None:
            v_form = verb["present_3s"] if is_3s else verb["base"]
            if obj_phrase:
                if verb["base"] in ("go", "come"):
                    if obj_phrase in ("hospital", "bank", "market", "station", "clinic"):
                        obj_phrase = f"to the {obj_phrase}"
                    elif obj_phrase in ("work", "school", "college", "office"):
                        obj_phrase = f"to {obj_phrase}"
                elif obj_phrase in ("water", "tea", "coffee", "food"):
                    obj_phrase = f"some {obj_phrase}"
                elif obj_phrase in ("doctor", "hospital", "book", "train", "bus"):
                    obj_phrase = f"the {obj_phrase}"
                return f"{subj.capitalize()} {v_form} {obj_phrase}."
            return f"{subj.capitalize()} {v_form}."

        # Check known single-word courtesies / adjectives before falling through
        # Copula clause: [Subject, Noun/Adjective] -> "He is a teacher." / "I am happy."
        if obj_phrase:
            ADJECTIVES = {"happy", "sad", "tired", "fine", "good", "bad", "hungry", "thirsty", "angry", "ready", "sick", "busy", "sorry", "ok", "well"}
            if obj_phrase in ADJECTIVES:
                copula = "is" if subj in ("he", "she") else ("am" if subj == "I" else "are")
            else:
                copula = "is a" if subj in ("he", "she") else ("am a" if subj == "I" else "are")
            return f"{subj.capitalize()} {copula} {obj_phrase}."

        return f"{subj.capitalize()}."

    def _transform_extended_clauses(self, tokens: List[str], time_prefix: str) -> str:
        """Handle clauses not covered cleanly by core VERBS/PRONOUNS tables."""
        if not tokens or len(tokens) < 2:
            return ""
        if not time_prefix and len(tokens) >= 3 and tokens[0] in TIME_MARKERS:
            time_prefix = TIME_MARKERS[tokens[0]].capitalize() + ", "
            tokens = tokens[1:]

        ANIMATE_SUBJECTS = {
            "MOTHER": ("My mother", True),
            "FATHER": ("My father", True),
            "BROTHER": ("My brother", True),
            "SISTER": ("My sister", True),
            "FRIEND": ("My friend", True),
            "DOCTOR": ("The doctor", True),
            "TEACHER": ("The teacher", True),
            "STUDENT": ("The student", True),
            "NURSE": ("The nurse", True),
            "BOY": ("The boy", True),
            "GIRL": ("The girl", True),
        }
        EXTRA_VERBS = {
            "LOVE": ("love", "loves", "loving"),
            "CRY": ("cry", "cries", "crying"),
            "SIT": ("sit", "sits", "sitting"),
            "STAND": ("stand", "stands", "standing"),
            "HURRY": ("hurry", "hurries", "hurrying"),
        }

        neg_words = {"NOT", "NO", "NEVER", "CANNOT", "DONT"}
        has_neg = any(t in neg_words for t in tokens)
        core = [t for t in tokens if t not in neg_words]

        # 1. Weather/event + time suffix (e.g. RAIN TODAY -> "It is raining today.")
        if core == ["RAIN", "TODAY"]:
            res = "It is not raining today." if has_neg else "It is raining today."
            return f"{time_prefix}{res[0].lower()}{res[1:]}" if time_prefix else res
        if core == ["RAIN", "TOMORROW"]:
            res = "It will not rain tomorrow." if has_neg else "It may rain tomorrow."
            return f"{time_prefix}{res[0].lower()}{res[1:]}" if time_prefix else res

        # 2. WH-question with explicit subject + verb (e.g. DOCTOR COME WHEN / YOU COME WHEN)
        wh_tokens = [t for t in core if t in WH_WORDS]
        if len(wh_tokens) == 1 and len(core) >= 3:
            wh = wh_tokens[0]
            rest = [t for t in core if t != wh]
            first = rest[0]
            last = rest[-1]
            if (
                wh == "WHEN"
                and last in VERBS
                and (first in PRONOUNS_SUBJECT or first in ANIMATE_SUBJECTS)
            ):
                if first in ANIMATE_SUBJECTS:
                    s_disp, is_3s = ANIMATE_SUBJECTS[first]
                    s_low = s_disp[0].lower() + s_disp[1:]
                else:
                    s_raw = PRONOUNS_SUBJECT[first]
                    s_low = s_raw
                    is_3s = s_raw in ("he", "she")
                v_base = VERBS[last]["base"]
                if first == "YOU" and v_base == "come":
                    return "When are you coming?"
                aux = "does" if is_3s else "do"
                return f"When {aux} {s_low} {v_base}?"

        # 3. Animate 3rd-person negated clause without WANT/NEED (e.g. BROTHER SLEEP NOT)
        if (
            has_neg
            and core
            and core[0] in ANIMATE_SUBJECTS
            and "WANT" not in core
            and "NEED" not in core
        ):
            s_disp, _ = ANIMATE_SUBJECTS[core[0]]
            v_tok = next((t for t in reversed(core[1:]) if t in VERBS or t in EXTRA_VERBS), None)
            if v_tok:
                v_base = VERBS[v_tok]["base"] if v_tok in VERBS else EXTRA_VERBS[v_tok][0]
                objs = [t if t.startswith("₹") else t.replace("_", " ").lower() for t in core[1:] if t != v_tok]
                obj_str = (" " + " ".join(objs)) if objs else ""
                sent = f"{s_disp} does not {v_base}{obj_str}."
                return f"{time_prefix}{sent[0].lower()}{sent[1:]}" if time_prefix else sent

        # 4. Extended verbs outside core VERBS table (LOVE, CRY, SIT, STAND, HURRY)
        extra_hit = next((t for t in reversed(core) if t in EXTRA_VERBS), None)
        if extra_hit and "WANT" not in core and "NEED" not in core:
            subj_str = "I"
            is_3s = False
            rest_start = 0
            if core[0] in PRONOUNS_SUBJECT:
                subj_str = "I" if PRONOUNS_SUBJECT[core[0]] == "I" else PRONOUNS_SUBJECT[core[0]].capitalize()
                is_3s = PRONOUNS_SUBJECT[core[0]] in ("he", "she")
                rest_start = 1
            elif core[0] in ANIMATE_SUBJECTS:
                subj_str, is_3s = ANIMATE_SUBJECTS[core[0]]
                rest_start = 1

            base_v, pres_3s, prog_v = EXTRA_VERBS[extra_hit]
            objs = []
            for t in core[rest_start:]:
                if t == extra_hit:
                    continue
                if t in ("I", "ME"):
                    objs.append("me")
                else:
                    objs.append(t if t.startswith("₹") else t.replace("_", " ").lower())
            obj_str = (" " + " ".join(objs)) if objs else ""

            if has_neg:
                aux = "does not" if is_3s else "do not"
                sent = f"{subj_str} {aux} {base_v}{obj_str}."
            elif base_v in ("cry",):
                cop = "is" if is_3s else ("am" if subj_str == "I" else "are")
                sent = f"{subj_str} {cop} {prog_v}{obj_str}."
            else:
                v_form = pres_3s if is_3s else base_v
                sent = f"{subj_str} {v_form}{obj_str}."
            return f"{time_prefix}{sent[0].lower()}{sent[1:]}" if time_prefix else sent

        return ""


syntax_transformer = ISLSyntaxTransformer()
