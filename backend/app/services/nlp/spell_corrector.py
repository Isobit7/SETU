"""
SETU — ISL Lexical & Phonological Spell-Corrector.

Provides ultra-fast (<0.1ms) dictionary matching and weighted Levenshtein
auto-correction tailored to Indian Sign Language (ISL) fingerspelling error profiles:
1. Low-cost substitutions for visually/geometrically confusable signs:
   - M <-> N (3 fingers vs 2 fingers tuck)
   - U <-> V (parallel vs spread index-middle)
   - O <-> C (tip-to-thumb aperture)
   - E <-> S / A (fist vs claw tuck)
   - K <-> P (upward vs downward dual-contact)
2. Preserves intentional proper nouns (names, places) when distance threshold exceeded.
3. Covers conversational, medical, transit, emergency, and greeting vocabulary.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger("setu.spell_corrector")
_ROOT_DIR = Path(__file__).resolve().parents[4]

# Common everyday words & base gloss forms beyond initial emergency/transit seeds
_EXTRA_EVERYDAY_WORDS: Set[str] = {
    "SCHOOL", "HOUSE", "HOME", "OFFICE", "MARKET", "SHOP", "STORE", "ROOM", "DOOR", "WINDOW",
    "TABLE", "CHAIR", "BED", "BOOK", "PAPER", "PEN", "PENCIL", "PHONE", "MOBILE", "LAPTOP",
    "CAR", "BIKE", "ROAD", "STREET", "CITY", "VILLAGE", "INDIA", "COUNTRY",
    "TEA", "COFFEE", "MILK", "BREAD", "RICE", "FOOD", "FRUIT", "APPLE", "BANANA", "DINNER", "LUNCH", "BREAKFAST",
    "DOG", "CAT", "BIRD", "COW", "FISH", "ANIMAL", "TREE", "FLOWER", "SUN", "MOON", "RAIN", "MONSOON",
    "BOY", "GIRL", "BABY", "STUDENT", "NAME", "AGE", "JOB", "EMAIL", "ADDRESS",
    "MORNING", "AFTERNOON", "EVENING", "NIGHT", "LOVE", "LIKE", "HATE", "FEEL", "THINK",
    "MEET", "ASK", "TELL", "SAY", "SHOW", "FIND", "KEEP", "MAKE", "TRY", "START", "FINISH",
    "TEACH", "LEARN", "COOK", "CLEAN", "WASH", "DRIVE", "RIDE", "BRING", "SEND", "RECEIVE",
    "COLD", "COUGH", "HEADACHE", "DIZZY", "BREATHE", "BLOOD", "PRESSURE", "ALLERGY",
    "BANK", "ACCOUNT", "ATM", "CHEQUE", "SIGNATURE", "CARD", "DEPOSIT", "WITHDRAW", "BALANCE",
    "UMBRELLA", "HAND", "TEETH", "EYES", "EAR", "NOSE", "HEART", "HEAD", "STOMACH",
    "RED", "BLUE", "GREEN", "BLACK", "WHITE", "YELLOW", "GREY",
}

LEMMA_TO_GLOSS: Dict[str, str] = {
    "DRINKING": "DRINK", "DRINKS": "DRINK", "DRANK": "DRINK",
    "EATING": "EAT", "EATS": "EAT", "ATE": "EAT",
    "SLEEPING": "SLEEP", "SLEEPS": "SLEEP", "SLEPT": "SLEEP",
    "WORKING": "WORK", "WORKS": "WORK", "WORKED": "WORK",
    "STUDYING": "STUDY", "STUDIES": "STUDY", "STUDIED": "STUDY",
    "READING": "READ", "READS": "READ",
    "WRITING": "WRITE", "WRITES": "WRITE", "WROTE": "WRITE",
    "WALKING": "WALK", "WALKS": "WALK", "WALKED": "WALK",
    "GOING": "GO", "GOES": "GO", "WENT": "GO",
    "COMING": "COME", "COMES": "COME", "CAME": "COME",
    "HELPING": "HELP", "HELPS": "HELP", "HELPED": "HELP",
    "WANTING": "WANT", "WANTS": "WANT", "WANTED": "WANT",
    "NEEDING": "NEED", "NEEDS": "NEED", "NEEDED": "NEED",
    "FEELING": "FEEL", "FEELS": "FEEL", "FELT": "FEEL",
    "HURTING": "PAIN", "HURTS": "PAIN", "HURT": "PAIN", "ACHES": "PAIN", "ACHE": "PAIN",
    "DOCTORS": "DOCTOR", "HOSPITALS": "HOSPITAL", "TEACHERS": "TEACHER", "STUDENTS": "STUDENT",
    "FRIENDS": "FRIEND", "BROTHERS": "BROTHER", "SISTERS": "SISTER", "MEDICINES": "MEDICINE",
    "BOOKS": "BOOK", "PHONES": "PHONE", "TICKETS": "TICKET", "BANKS": "BANK",
    "THANKS": "THANK", "THANKING": "THANK",
}

_NAME_CONTEXT_TOKENS: Set[str] = {"NAME", "MY", "CALLED", "IM", "I_M"}
_VOWELS: Set[str] = {"A", "E", "I", "O", "U", "Y"}
_SHORT_ABBREV_WHITELIST: Set[str] = {"TV", "ATM", "ID", "OK", "BP", "HR", "MR", "MS", "DR", "PM", "AM"}

# High-frequency words in ISL dialogue and fingerspelling
ISL_CANONICAL_DICTIONARY: Set[str] = {
    # Greetings & Courtesies
    "HELLO", "HI", "THANK", "THANKS", "PLEASE", "WELCOME", "SORRY", "GOOD", "MORNING",
    "AFTERNOON", "EVENING", "NIGHT", "BYE", "GOODBYE", "NAMASTE",
    # Pronouns & People
    "I", "ME", "MY", "MINE", "YOU", "YOUR", "YOURS", "HE", "SHE", "IT", "WE", "THEY",
    "THEIR", "US", "MAN", "WOMAN", "BOY", "GIRL", "CHILD", "CHILDREN", "FAMILY", "MOTHER",
    "FATHER", "BROTHER", "SISTER", "FRIEND", "DOCTOR", "NURSE", "POLICE", "TEACHER",
    # Verbs & Actions
    "WANT", "NEED", "HAVE", "GIVE", "TAKE", "COME", "GO", "SEE", "LOOK", "HEAR", "SPEAK",
    "TALK", "SIGN", "HELP", "STOP", "WAIT", "CALL", "WRITE", "READ", "EAT", "DRINK",
    "SLEEP", "SIT", "STAND", "WALK", "WORK", "STUDY", "BUY", "PAY", "OPEN", "CLOSE",
    # Emergency & Medical
    "EMERGENCY", "PAIN", "HURT", "SICK", "FEVER", "MEDICINE", "HOSPITAL", "AMBULANCE",
    "ACCIDENT", "BLEEDING", "DANGER", "FIRE", "POLICE", "LOST", "STOLEN", "SAFE",
    # Transit & Directions
    "TICKET", "TRAIN", "BUS", "METRO", "AIRPORT", "FLIGHT", "STATION", "PLATFORM",
    "WHERE", "WHEN", "WHICH", "HOW", "WHY", "WHAT", "WHO", "LEFT", "RIGHT", "STRAIGHT",
    "NEAR", "FAR", "HERE", "THERE", "ENTRANCE", "EXIT", "TOILET", "RESTROOM", "WATER",
    # Time & Days
    "TODAY", "TOMORROW", "YESTERDAY", "NOW", "LATER", "TIME", "MINUTE", "HOUR", "DAY",
    "WEEK", "MONTH", "YEAR", "MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY",
    "SATURDAY", "SUNDAY",
    # Common Descriptors
    "YES", "NO", "NOT", "FINE", "OK", "READY", "DONE", "FINISHED", "BIG", "SMALL",
    "HOT", "COLD", "NEW", "OLD", "FAST", "SLOW", "HUNGRY", "THIRSTY", "TIRED", "HAPPY",
    "SAD", "ANGRY", "CLEAN", "DIRTY", "EXPENSIVE", "CHEAP", "FREE", "FULL", "EMPTY",
    # Numbers (alphabetic)
    "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE", "TEN",
    "HUNDRED", "THOUSAND", "RUPEES",
}

# Phonological substitution discount matrix (known MediaPipe confusion pairs)
PHONOLOGICAL_SUBSTITUTION_COSTS: Dict[Tuple[str, str], float] = {
    ("M", "N"): 0.25, ("N", "M"): 0.25,
    ("U", "V"): 0.25, ("V", "U"): 0.25,
    ("O", "C"): 0.30, ("C", "O"): 0.30,
    ("E", "S"): 0.35, ("S", "E"): 0.35,
    ("E", "A"): 0.35, ("A", "E"): 0.35,
    ("K", "P"): 0.35, ("P", "K"): 0.35,
    ("D", "T"): 0.35, ("T", "D"): 0.35,
    ("B", "F"): 0.40, ("F", "B"): 0.40,
    ("W", "V"): 0.40, ("V", "W"): 0.40,
    ("I", "J"): 0.40, ("J", "I"): 0.40,
}


class ISLSpellCorrector:
    """Fast, dictionary-backed phonological auto-corrector for ISL fingerspelling."""

    def __init__(self, dictionary: Optional[Set[str]] = None) -> None:
        self.dictionary: Set[str] = set(dictionary or ISL_CANONICAL_DICTIONARY)
        # Seed healthcare, banking, everyday words, and trained ISL sign vocabularies
        if dictionary is None:
            self.dictionary.update(_EXTRA_EVERYDAY_WORDS)
            self.dictionary.update(LEMMA_TO_GLOSS.values())
            try:
                from backend.app.services.nlp.domain_packs import HEALTHCARE_PACK, BANKING_PACK
                for pack in (HEALTHCARE_PACK, BANKING_PACK):
                    for key in pack.keys():
                        for part in key.replace("_", " ").split():
                            if len(part) >= 3 and part.isalpha():
                                self.dictionary.add(part.upper())
            except Exception:
                pass
            for meta_rel in (
                "models/metadata/dynamic_master_label_map.json",
                "models/pretrained/label_map_include.json",
                "backend/app/services/nlp/data/indic_lexicon.json",
            ):
                mp = _ROOT_DIR / meta_rel
                if mp.exists():
                    try:
                        raw_meta = json.loads(mp.read_text(encoding="utf-8"))
                        if isinstance(raw_meta, dict):
                            candidates = raw_meta.get("classes") or raw_meta.get("lexicon", {}).keys() or raw_meta.keys()
                            for item in candidates:
                                for part in str(item).replace("_", " ").split():
                                    clean_p = part.strip().upper()
                                    if len(clean_p) >= 2 and clean_p.isalpha():
                                        self.dictionary.add(clean_p)
                    except Exception:
                        pass
        # Pre-index dictionary by word length for sub-millisecond candidate lookup
        self.by_length: Dict[int, List[str]] = {}
        for w in self.dictionary:
            self.by_length.setdefault(len(w), []).append(w)

    def add_vocabulary(self, words: List[str]) -> None:
        """Adds domain words to dictionary index."""
        for w in words:
            clean = w.upper().strip()
            if clean:
                self.dictionary.add(clean)
                self.by_length.setdefault(len(clean), []).append(clean)

    @staticmethod
    def weighted_distance(s1: str, s2: str) -> float:
        """Computes phonologically-weighted Levenshtein distance."""
        len1, len2 = len(s1), len(s2)
        dp = [[0.0] * (len2 + 1) for _ in range(len1 + 1)]

        for i in range(len1 + 1):
            dp[i][0] = float(i) * 0.8  # Deletion cost
        for j in range(len2 + 1):
            dp[0][j] = float(j) * 0.8  # Insertion cost

        for i in range(1, len1 + 1):
            c1 = s1[i - 1]
            for j in range(1, len2 + 1):
                c2 = s2[j - 1]
                if c1 == c2:
                    dp[i][j] = dp[i - 1][j - 1]
                else:
                    # Look up phonological discount
                    sub_cost = PHONOLOGICAL_SUBSTITUTION_COSTS.get((c1, c2), 1.0)
                    dp[i][j] = min(
                        dp[i - 1][j] + 0.8,         # Deletion
                        dp[i][j - 1] + 0.8,         # Insertion
                        dp[i - 1][j - 1] + sub_cost # Substitution
                    )

        return dp[len1][len2]

    def correct(self, word: str, max_cost_threshold: float = 0.85) -> str:
        """
        Auto-corrects a fingerspelled word against the ISL dictionary.
        Returns the original word if already valid, if length <= 3, or if distance exceeds threshold.
        Prevents aggressive corruption of short intentional letters/words (e.g., 'BA', 'BAT').
        """
        clean = word.upper().strip()
        if not clean or len(clean) <= 3:
            return clean

        # Exact match: 0 latency
        if clean in self.dictionary:
            return clean

        target_len = len(clean)
        # Only evaluate words with length delta <= 1
        candidate_pool: List[str] = []
        for l in (target_len - 1, target_len, target_len + 1):
            if l in self.by_length:
                candidate_pool.extend(self.by_length[l])

        if not candidate_pool:
            return clean

        best_word = clean
        best_rank = (float("inf"), 1, 0, "")

        for cand in candidate_pool:
            # Fast prune: do not match words with completely different first characters
            c1, c2 = clean[0], cand[0]
            if c1 != c2 and (c1, c2) not in PHONOLOGICAL_SUBSTITUTION_COSTS:
                continue

            cost = self.weighted_distance(clean, cand)
            rank = (round(cost, 6), 0 if cand in ISL_CANONICAL_DICTIONARY else 1, -len(cand), cand)
            if rank < best_rank:
                best_rank = rank
                best_word = cand

        if best_rank[0] <= max_cost_threshold:
            logger.info("Auto-corrected fingerspelling: '%s' -> '%s' (cost: %.2f)", clean, best_word, best_rank[0])
            return best_word

        return clean

    @staticmethod
    def _collapse_excess_repeats(word: str) -> str:
        """Collapse 3+ consecutive repeated characters (keep legitimate doubles like HELLO, COFFEE, ALL)."""
        return re.sub(r"(.)\1{2,}", r"\1\1", word.upper().strip())

    def to_canonical_gloss(self, word: str) -> str:
        """Normalize an inflected English word into a canonical ISL root gloss if known."""
        clean = word.upper().strip()
        if clean in LEMMA_TO_GLOSS:
            return LEMMA_TO_GLOSS[clean]
        # Strip simple plural/gerund only when stem is already a verified dictionary gloss
        if len(clean) > 4 and clean.endswith("ING") and clean[:-3] in self.dictionary:
            return clean[:-3]
        if len(clean) > 4 and clean.endswith("S") and not clean.endswith("SS") and clean[:-1] in self.dictionary:
            return clean[:-1]
        return clean

    def validate_and_gloss_word(
        self,
        raw_word: str,
        *,
        prev_tokens: Sequence[str] = (),
        neural_translator: Optional[object] = None,
    ) -> Tuple[str, bool, str]:
        """Validate whether an assembled fingerspelled word is meaningful and convert it to a canonical ISL gloss.

        Returns (canonical_gloss, is_meaningful, reason).
        """
        clean = self._collapse_excess_repeats(raw_word)
        if not clean:
            return ("", False, "empty")
        if clean.isdigit() or clean in _SHORT_ABBREV_WHITELIST:
            return (clean, True, "digit_or_abbrev")

        # 1. Known lemma or exact canonical dictionary match (zero-latency)
        lemma = self.to_canonical_gloss(clean)
        if lemma in self.dictionary:
            return (lemma, True, "canonical_gloss")

        # 2. Phonological fingerspelling correction against ISL lexicon
        corrected = self.correct(clean)
        corrected_gloss = self.to_canonical_gloss(corrected)
        if corrected_gloss in self.dictionary:
            return (corrected_gloss, True, "phonological_correction")

        # 3. Preserve intentional personal names (e.g. MY NAME SATHWIK)
        prev_upper = [str(t).strip().upper() for t in prev_tokens if str(t).strip()]
        if prev_upper and prev_upper[-1] in _NAME_CONTEXT_TOKENS:
            return (clean, True, "proper_name")

        # 4. Ask Qwen 2.5 (main NLP model) to repair typos / normalize word into ISL base gloss
        if neural_translator is not None and getattr(neural_translator, "is_loaded", False) and len(clean) >= 3:
            word_to_gloss_fn = getattr(neural_translator, "word_to_gloss", None)
            if callable(word_to_gloss_fn):
                try:
                    q_gloss = str(word_to_gloss_fn(clean) or "").strip().upper()
                    if q_gloss and q_gloss != "INVALID" and re.fullmatch(r"[A-Z][A-Z_]{1,23}", q_gloss):
                        q_gloss = self.to_canonical_gloss(q_gloss)
                        if q_gloss in self.dictionary or any(c in _VOWELS for c in q_gloss):
                            return (q_gloss, True, "qwen2.5_gloss")
                except Exception as exc:
                    logger.debug("Qwen word_to_gloss fallback for '%s': %s", clean, exc)

        # 5. Gibberish / raw nonsense check: 4+ letters with no vowels (e.g. XQZKP) or consonant mash
        if len(clean) >= 4 and not any(c in _VOWELS for c in clean):
            return ("", False, "invalid_spelling_no_vowels")
        if len(clean) >= 4 and re.search(r"[BCDFGHJKLMNPQRSTVWXZ]{5,}", clean):
            return ("", False, "invalid_consonant_cluster")

        return (clean, True, "unlisted_word")


# Global singleton instance
spell_corrector = ISLSpellCorrector()
