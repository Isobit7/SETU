"""
SETU — FlanT5ISLTranslator
Wraps fine-tuned google/flan-t5-base for ISL gloss -> English translation.
Drop-in replacement for NeuralGlossTranslator with identical interface.

Loaded automatically by neural_translator.py when
models/weights/flan_t5_isl/config.json exists.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

logger = logging.getLogger("setu.services.flan_t5_translator")

ROOT_DIR    = Path(__file__).resolve().parent.parent.parent.parent.parent
MODEL_DIR   = ROOT_DIR / "models" / "weights" / "flan_t5_isl"
FALLBACK_ID = "google/flan-t5-base"

MAX_INPUT_LEN  = 128
MAX_TARGET_LEN = 60

# WH-words that force a question mark on output
_WH = {"WHAT", "WHERE", "WHEN", "WHY", "HOW", "WHO", "WHICH"}


class FlanT5ISLTranslator:
    """
    Fine-tuned flan-t5-base translator for ISL gloss -> English.
    Identical .translate() signature to NeuralGlossTranslator —
    accumulator.py and websocket code need zero changes.
    """

    _instance: Optional["FlanT5ISLTranslator"] = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self.tokenizer   = None
        self.model       = None
        self.device      = "cpu"
        self.is_loaded   = False
        self.is_loading  = False
        self._infer_lock = threading.Lock()

    @classmethod
    def get_instance(cls) -> "FlanT5ISLTranslator":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    # ── Loading ────────────────────────────────────────────────────────────

    def load(self, async_load: bool = False) -> None:
        if self.is_loaded or self.is_loading:
            return
        if async_load:
            threading.Thread(
                target=self._load_sync, daemon=True, name="FlanT5LoadThread"
            ).start()
        else:
            self._load_sync()

    def _load_sync(self) -> None:
        self.is_loading = True
        try:
            import torch
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            self.device = "cuda" if torch.cuda.is_available() else "cpu"

            # Prefer fine-tuned local weights; fall back to base model from HuggingFace
            load_path = (
                str(MODEL_DIR)
                if (MODEL_DIR / "config.json").exists()
                else FALLBACK_ID
            )
            logger.info(
                "Loading FlanT5ISLTranslator from %s on %s ...", load_path, self.device
            )

            self.tokenizer = AutoTokenizer.from_pretrained(load_path)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                load_path,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            ).to(self.device)
            self.model.eval()
            self.is_loaded = True
            logger.info("FlanT5ISLTranslator ready on %s.", self.device)

        except Exception as exc:
            logger.warning("Could not load FlanT5ISLTranslator: %s", exc)
            self.is_loaded = False
        finally:
            self.is_loading = False

    # ── Inference ──────────────────────────────────────────────────────────

    def translate(
        self,
        tokens: Union[Sequence[str], str],
        facial_intent: str = "neutral",
        pose_traj: Optional[Any] = None,
        nmm_flags: Optional[Tuple[float, float, float]] = None,
        lang: str = "en",
    ) -> str:
        """
        Translate ISL gloss tokens to natural English.

        Args:
            tokens       : list of uppercase gloss tokens or space-separated string
            facial_intent: emotion/tone hint (question_surprise, angry_negation, etc.)
            pose_traj    : ignored (kept for interface compatibility)
            nmm_flags    : (is_question, is_negation, is_urgent) floats
            lang         : target language code — only "en" supported natively

        Returns:
            Fluent English sentence string.
        """
        import torch

        # ── Normalise input ───────────────────────────────────────────────
        if isinstance(tokens, str):
            gloss = tokens.strip().upper()
        else:
            gloss = " ".join(str(t).strip().upper() for t in tokens if str(t).strip())

        if not gloss:
            return ""

        # Deduplicate consecutive identical tokens (e.g. HELLO HELLO -> HELLO)
        parts = gloss.split()
        deduped: List[str] = []
        for w in parts:
            if not deduped or deduped[-1] != w:
                deduped.append(w)
        gloss = " ".join(deduped)

        if not self.is_loaded or self.model is None or self.tokenizer is None:
            return gloss.capitalize() + "."

        input_text = f"translate ISL gloss to English: {gloss}"

        try:
            with self._infer_lock:
                inputs = self.tokenizer(
                    input_text,
                    return_tensors="pt",
                    max_length=MAX_INPUT_LEN,
                    truncation=True,
                ).to(self.device)

                with torch.inference_mode():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=MAX_TARGET_LEN,
                        num_beams=4,
                        early_stopping=True,
                        no_repeat_ngram_size=3,
                    )

            result = self.tokenizer.decode(outputs[0], skip_special_tokens=True).strip()

            if not result:
                return gloss.capitalize() + "."

            # ── Punctuation enforcement ───────────────────────────────────
            is_question = (
                any(w in deduped for w in _WH)
                or facial_intent in ("question_surprise", "question")
                or (nmm_flags is not None and len(nmm_flags) >= 1 and float(nmm_flags[0]) > 0.5)
            )
            is_urgent = (
                facial_intent == "distress_pain"
                or (nmm_flags is not None and len(nmm_flags) >= 3 and float(nmm_flags[2]) > 0.7)
            )

            result = result.rstrip(".!?").strip()
            if is_question:
                result += "?"
            elif is_urgent:
                result += "!"
            else:
                result += "."

            # ── Negation guard ────────────────────────────────────────────
            # If gloss contains NOT/NO but translation lost it, append " not"
            has_neg_gloss = any(w in deduped for w in ("NOT", "NO", "NEVER"))
            has_neg_out   = any(
                n in result.lower()
                for n in (" not", "n't", " no ", "never", "do not", "does not")
            )
            if has_neg_gloss and not has_neg_out:
                result = result.rstrip(".!?").strip() + " not."

            # ── Capitalise ────────────────────────────────────────────────
            if result:
                result = result[0].upper() + result[1:]

            return result

        except Exception as exc:
            logger.warning("FlanT5ISLTranslator inference error: %s", exc)
            return gloss.capitalize() + "."

    # ── Compatibility stubs ────────────────────────────────────────────────

    def word_to_gloss(self, raw_word: str) -> str:
        """Compatibility stub — returns uppercased base word."""
        return str(raw_word or "").strip().upper()

    def english_to_gloss(self, text: str) -> List[str]:
        """Compatibility stub — not needed for gloss->English direction."""
        return []
