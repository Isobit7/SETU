"""
SETU — Neural ISL Gloss-to-English Sequence-to-Sequence Translator
Powered by lightweight Qwen2.5-0.5B-Instruct for open-vocabulary,
fluent English sentence generation from raw sign language tokens.
"""

from __future__ import annotations

from collections import OrderedDict
import logging
import re
import threading
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple, Union

logger = logging.getLogger("setu.services.neural_translator")

LOCAL_MODEL_DIR = Path("models/weights/qwen_0.5b")
POSE_ADAPTER_PATH = Path("models/weights/setu_pose_qwen_lora.pth")
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"


class NeuralGlossTranslator:
    """
    Translates arbitrary sequences of ISL glosses, words, and fingerspelled letters
    into fluent, natural, grammatically correct English sentences using a compact
    local Sequence-to-Sequence / Small Language Model.
    """

    _instance: Optional["NeuralGlossTranslator"] = None
    _lock = threading.Lock()

    def __init__(self, model_id: str = DEFAULT_MODEL_ID) -> None:
        self.model_id = model_id
        self.tokenizer = None
        self.model = None
        self.pose_resampler = None
        self.has_pose_lora = False
        self.pose_adapter_path = POSE_ADAPTER_PATH
        self.is_loaded = False
        self.is_loading = False
        self.device = "cpu"
        self._infer_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._translate_cache: "OrderedDict[Tuple[str, str, str], str]" = OrderedDict()
        self._word_gloss_cache: "OrderedDict[str, str]" = OrderedDict()
        self._en_gloss_cache: "OrderedDict[str, List[str]]" = OrderedDict()
        self._cache_max = 256

    @classmethod
    def get_instance(cls, model_id: str = DEFAULT_MODEL_ID) -> "NeuralGlossTranslator":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls(model_id=model_id)
            return cls._instance

    def load(self, async_load: bool = False) -> None:
        """Loads tokenizer and neural model weights into memory (CUDA if available)."""
        if self.is_loaded or self.is_loading:
            return

        if async_load:
            threading.Thread(target=self._load_sync, daemon=True, name="QwenLoadThread").start()
        else:
            self._load_sync()

    def _load_sync(self) -> None:
        self.is_loading = True
        try:
            import os
            os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            has_cuda = torch.cuda.is_available()
            self.device = "cuda" if has_cuda else "cpu"
            load_target = str(LOCAL_MODEL_DIR.resolve()) if (LOCAL_MODEL_DIR / "model.safetensors").exists() else self.model_id
            logger.info("Loading NeuralGlossTranslator (%s) on %s...", load_target, self.device)

            self.tokenizer = AutoTokenizer.from_pretrained(load_target)
            # Load with float32 and low_cpu_mem_usage=False so HuggingFace does not
            # mutate global default dtype (float16) or register_parameter (meta) across threads.
            mdl = AutoModelForCausalLM.from_pretrained(
                load_target,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=False,
            )
            if has_cuda:
                mdl = mdl.to(device="cuda", dtype=torch.float16)
            self.pose_resampler = None
            self.has_pose_lora = False
            if self.pose_adapter_path.exists():
                try:
                    from models.pose_to_llm import TemporalPoseResampler, inject_qwen_lora, load_lora_state_dict

                    p_ckpt = torch.load(str(self.pose_adapter_path), map_location="cpu", weights_only=False)
                    p_arch = p_ckpt.get("arch") or {}
                    inject_qwen_lora(
                        mdl,
                        layer_start=int(p_arch.get("layer_start", 12)),
                        r=int(p_arch.get("r", 16)),
                        lora_alpha=float(p_arch.get("lora_alpha", 16.0)),
                    )
                    load_lora_state_dict(mdl, p_ckpt["lora_state_dict"])
                    resampler = TemporalPoseResampler(
                        d_enc=int(p_arch.get("d_enc", 224)),
                        d_qformer=int(p_arch.get("d_qformer", 256)),
                        d_llm=int(p_arch.get("d_llm", getattr(mdl.config, "hidden_size", 896))),
                        num_queries=int(p_arch.get("num_queries", 8)),
                    ).to(device=self.device)
                    resampler.load_state_dict(p_ckpt["resampler_state_dict"], strict=True)
                    resampler.eval()
                    self.pose_resampler = resampler
                    self.has_pose_lora = True
                    logger.info("Loaded Phase 4 Pose-to-LLM TemporalPoseResampler + LoRA from %s.", self.pose_adapter_path)
                except Exception as pe:
                    logger.warning("Could not load Pose-to-LLM adapter (%s): %s", self.pose_adapter_path, pe)
            self.model = mdl.eval()
            if getattr(self.model, "generation_config", None) is not None:
                self.model.generation_config.temperature = None
                self.model.generation_config.top_p = None
                self.model.generation_config.top_k = None
            self.is_loaded = True
            logger.info("NeuralGlossTranslator (Qwen2.5 main engine) loaded successfully on %s.", self.device)
        except Exception as e:
            logger.warning("Could not load NeuralGlossTranslator (%s): %s", self.model_id, e)
            self.is_loaded = False
        finally:
            self.is_loading = False

    def translate(
        self,
        tokens: Union[Sequence[str], str],
        facial_intent: str = "neutral",
        pose_traj: Optional[Any] = None,
        nmm_flags: Optional[Tuple[float, float, float]] = None,
        lang: str = "en",
    ) -> str:
        """
        Translates raw gloss tokens into a natural English sentence.
        
        Args:
            tokens: Sequence of words/letters or a single space-separated string.
            
        Returns:
            Grammatically fluent English sentence.
        """
        if isinstance(tokens, str):
            clean_str = tokens.strip()
        else:
            clean_str = " ".join(str(t).strip() for t in tokens if str(t).strip())

        if not clean_str:
            return ""

        # Normalize consecutive duplicate tokens
        from backend.app.services.nlp.domain_packs import format_tokens_with_numbers_and_currency

        words = format_tokens_with_numbers_and_currency(clean_str.split())
        deduped = []
        for w in words:
            if not deduped or deduped[-1].upper() != w.upper():
                deduped.append(w)
        gloss_input = " ".join(deduped)

        if not self.is_loaded or self.model is None or self.tokenizer is None:
            # Fallback to Title-cased join if model is not loaded
            return gloss_input.capitalize() + "."

        cache_key = (gloss_input.upper(), (facial_intent or "neutral").strip().lower(), lang.lower())
        if pose_traj is None and nmm_flags is None:
            with self._cache_lock:
                cached = self._translate_cache.get(cache_key)
                if cached is not None:
                    self._translate_cache.move_to_end(cache_key)
                    return cached

        try:
            import torch

            if self.has_pose_lora and self.pose_resampler is not None:
                import numpy as np

                lang_names = {"en": "English", "hi": "Hindi", "ta": "Tamil", "te": "Telugu", "kn": "Kannada", "ml": "Malayalam"}
                lang_full = lang_names.get(lang, "English")
                q_f = float(nmm_flags[0]) if nmm_flags else (1.0 if facial_intent == "question_surprise" else 0.0)
                neg_f = float(nmm_flags[1]) if nmm_flags else (1.0 if facial_intent == "angry_negation" else 0.0)
                urg_f = float(nmm_flags[2]) if nmm_flags else (0.8 if facial_intent == "distress_pain" else 0.0)
                cues = [name for flag, name in ((q_f > 0.5, "question"), (neg_f > 0.5, "negation"), (urg_f > 0.5, "urgent")) if flag]
                nmm_text = ", ".join(cues) if cues else "neutral"
                messages = [
                    {
                        "role": "system",
                        "content": f"You are SETU's ISL translator grounded on pose trajectory and facial markers. Translate the ISL sign stream into natural {lang_full} only.",
                    },
                    {
                        "role": "user",
                        "content": f"Language: {lang_full}\nFacial Cue: {nmm_text}\nISL Gloss: {gloss_input}",
                    },
                ]
                prompt = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                traj_np = np.asarray(pose_traj, dtype=np.float32) if pose_traj is not None else np.zeros((16, 224), dtype=np.float32)
                if traj_np.ndim == 2:
                    traj_np = traj_np[None, ...]
                with self._infer_lock:
                    inputs = self.tokenizer([prompt], return_tensors="pt").to(self.model.device)
                    traj_t = torch.from_numpy(traj_np).to(self.model.device)
                    traj_len = torch.tensor([traj_t.shape[1]], device=self.model.device, dtype=torch.long)
                    nmm_t = torch.tensor([[q_f, neg_f, urg_f]], device=self.model.device, dtype=torch.float32)
                    embed_layer = self.model.get_input_embeddings()
                    with torch.inference_mode():
                        prefix = self.pose_resampler(traj_t, lengths=traj_len, nmm_flags=nmm_t).to(self.model.dtype)
                        text_emb = embed_layer(inputs.input_ids)
                        inputs_embeds = torch.cat([prefix, text_emb], dim=1)
                        attn_mask = torch.ones((1, inputs_embeds.shape[1]), device=self.model.device, dtype=torch.long)
                        gen = self.model.generate(
                            inputs_embeds=inputs_embeds,
                            attention_mask=attn_mask,
                            max_new_tokens=36,
                            do_sample=False,
                            pad_token_id=self.tokenizer.eos_token_id,
                        )
                    txt = self.tokenizer.decode(gen[0], skip_special_tokens=True).strip()
                    result = txt.splitlines()[0].strip() if txt else ""
            else:
                intent_desc_map = {
                    "neutral": "neutral statement",
                    "question_surprise": "question (raised brows / interrogative)",
                    "happy_polite": "polite or friendly request",
                    "angry_negation": "firm negation or prohibition",
                    "distress_pain": "urgent distress or pain",
                    "sad_unwell": "apologetic or unwell tone",
                }
                tone_label = intent_desc_map.get((facial_intent or "neutral").strip().lower(), "neutral statement")
                system_prompt = (
                    "You are SETU's primary Indian Sign Language (ISL) to natural English translator.\n"
                    "ISL uses Subject-Object-Verb (SOV) grammar with clause-final question words (WHERE, WHAT, HOW, WHY, WHEN), "
                    "clause-final modals (NEED, WANT), and clause-final negation (NOT, NO).\n"
                    "Rules:\n"
                    "1. Front clause-final WH-words into grammatical English questions.\n"
                    "2. Handle clause-final NEED/WANT as desire and NOT/NO using full uncontracted negation ('do not', 'is not').\n"
                    "3. Respect the Facial Tone when framing the sentence (urgent/polite/question/negation).\n"
                    "4. For single-word requests (WATER, HELP, MEDICINE, EAT, DRINK), express a natural complete phrase; for greetings/nouns/single letters, keep clear.\n"
                    "5. Join separated fingerspelled letters (e.g. S A T H W I K -> Sathwik). Output ONLY the single English sentence."
                )

                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": "Tone: neutral statement\nISL: ME WATER DRINK"},
                    {"role": "assistant", "content": "I want water."},
                    {"role": "user", "content": "Tone: urgent distress or pain\nISL: HELP"},
                    {"role": "assistant", "content": "Urgent: please help me immediately!"},
                    {"role": "user", "content": "Tone: question (raised brows / interrogative)\nISL: DOCTOR WHERE"},
                    {"role": "assistant", "content": "Where is the doctor?"},
                    {"role": "user", "content": "Tone: neutral statement\nISL: MY NAME S A T H W I K"},
                    {"role": "assistant", "content": "My name is Sathwik."},
                    {"role": "user", "content": "Tone: neutral statement\nISL: I LOVE YOU NOT"},
                    {"role": "assistant", "content": "I do not love you."},
                    {"role": "user", "content": f"Tone: {tone_label}\nISL: {gloss_input}"},
                ]

                prompt = self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                with self._infer_lock:
                    inputs = self.tokenizer([prompt], return_tensors="pt").to(self.model.device)
                    with torch.inference_mode():
                        outputs = self.model.generate(
                            **inputs,
                            max_new_tokens=36,
                            do_sample=False,
                            repetition_penalty=1.08,
                            pad_token_id=self.tokenizer.eos_token_id,
                        )
                    gen_tokens = outputs[0][len(inputs.input_ids[0]):]
                    result = self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

            # Clean output: strip surrounding quotes and trailing junk
            result = re.sub(r'^["\']|["\']$', "", result).strip()

            # Guard against 0.5B model dropping negation tokens (e.g. 'YESTERDAY BOOK READ NOT')
            from backend.app.services.nlp.syntax_transformer import syntax_transformer

            has_neg_gloss = any(w.upper() in ("NOT", "NO", "NEVER") for w in deduped)
            has_neg_out = bool(re.search(r"\b(not|no|never|don't|doesn't|didn't|won't|can't)\b", result.lower()))
            if has_neg_gloss and not has_neg_out:
                rule_neg = syntax_transformer.transform(deduped, facial_intent=facial_intent)
                if rule_neg:
                    return rule_neg

            if result and not result.endswith((".", "!", "?")):
                result += "."

            is_question_ctx = bool(
                (facial_intent in ("question_surprise", "question"))
                or (nmm_flags is not None and len(nmm_flags) >= 1 and float(nmm_flags[0]) >= 0.5)
                or any(w.upper() in ("WHAT", "WHERE", "WHEN", "WHY", "HOW", "WHO", "WHICH") for w in deduped)
            )
            effective_intent = (
                "question_surprise"
                if (is_question_ctx and (not facial_intent or facial_intent in ("neutral", "question")))
                else facial_intent
            )
            if effective_intent and effective_intent != "neutral":
                if effective_intent == "distress_pain" and "urgent" not in result.lower():
                    result = syntax_transformer._apply_facial_intent(result, [w.upper() for w in deduped], effective_intent)
                elif effective_intent not in ("distress_pain", "question_surprise"):
                    result = syntax_transformer._apply_facial_intent(result, [w.upper() for w in deduped], effective_intent)
            if is_question_ctx and not result.endswith("?"):
                result = result.rstrip(".!").strip() + "?"

            if pose_traj is None and nmm_flags is None and result:
                with self._cache_lock:
                    self._translate_cache[cache_key] = result
                    if len(self._translate_cache) > self._cache_max:
                        self._translate_cache.popitem(last=False)

            return result
        except Exception as e:
            logger.warning("NeuralGlossTranslator inference error: %s. Using heuristic fallback.", e)
            return gloss_input.capitalize() + "."

    def word_to_gloss(self, raw_word: str) -> str:
        """Fix fingerspelling typos and convert an arbitrary word into its base uppercase ISL gloss."""
        clean = str(raw_word or "").strip().upper()
        if not clean:
            return ""
        with self._cache_lock:
            cached = self._word_gloss_cache.get(clean)
            if cached is not None:
                self._word_gloss_cache.move_to_end(clean)
                return cached
        if not self.is_loaded or self.model is None or self.tokenizer is None:
            return clean
        try:
            import torch

            system_prompt = (
                "Fix any fingerspelling typo in the English word and output its base uppercase root word "
                "(no -ing, -ed, or plural -s suffixes; e.g., WATR->WATER, DRINKING->DRINK, COFFE->COFFEE, "
                "HSPTL->HOSPITAL, DOCTORS->DOCTOR, SCHOL->SCHOOL, BREAD->BREAD). Output ONLY 1 uppercase word."
            )
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "WATR"},
                {"role": "assistant", "content": "WATER"},
                {"role": "user", "content": "DRINKING"},
                {"role": "assistant", "content": "DRINK"},
                {"role": "user", "content": "HSPTL"},
                {"role": "assistant", "content": "HOSPITAL"},
                {"role": "user", "content": clean},
            ]
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            with self._infer_lock:
                inputs = self.tokenizer([prompt], return_tensors="pt").to(self.model.device)
                with torch.inference_mode():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=10,
                        do_sample=False,
                        pad_token_id=self.tokenizer.eos_token_id,
                    )
                gen_tokens = outputs[0][len(inputs.input_ids[0]):]
                ans = self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip().upper()
            token = re.sub(r"[^A-Z_]", "", ans.split()[0]) if ans else clean
            out = token or clean
            with self._cache_lock:
                self._word_gloss_cache[clean] = out
                if len(self._word_gloss_cache) > self._cache_max:
                    self._word_gloss_cache.popitem(last=False)
            return out
        except Exception as exc:
            logger.debug("Qwen word_to_gloss failed for '%s': %s", clean, exc)
            return clean

    def english_to_gloss(self, text: str) -> List[str]:
        """Convert natural English text into uppercase ISL SOV gloss tokens using Qwen2.5 as main model."""
        clean = str(text or "").strip()
        if not clean:
            return []
        cache_key = clean.lower()
        with self._cache_lock:
            cached = self._en_gloss_cache.get(cache_key)
            if cached is not None:
                self._en_gloss_cache.move_to_end(cache_key)
                return list(cached)
        if not self.is_loaded or self.model is None or self.tokenizer is None:
            return []
        try:
            import torch

            system_prompt = (
                "Convert English text into uppercase Indian Sign Language (ISL) SOV gloss tokens.\n"
                "Rules: Strip articles (A, AN, THE) and be-verbs (IS, AM, ARE, WAS, WERE). "
                "Put TIME tokens first, SUBJECT, OBJECT, base VERB, and WH-words or NOT last. "
                "Join multi-word greetings with underscore (GOOD_MORNING, THANK_YOU). Output ONLY space-separated uppercase tokens."
            )
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "Tomorrow I will go to the doctor"},
                {"role": "assistant", "content": "TOMORROW I DOCTOR GO"},
                {"role": "user", "content": "I do not want tea"},
                {"role": "assistant", "content": "I TEA WANT NOT"},
                {"role": "user", "content": "What is your name?"},
                {"role": "assistant", "content": "YOU NAME WHAT"},
                {"role": "user", "content": "I want cold water"},
                {"role": "assistant", "content": "ME COLD WATER WANT"},
                {"role": "user", "content": clean},
            ]
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            with self._infer_lock:
                inputs = self.tokenizer([prompt], return_tensors="pt").to(self.model.device)
                with torch.inference_mode():
                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=28,
                        do_sample=False,
                        pad_token_id=self.tokenizer.eos_token_id,
                    )
                gen_tokens = outputs[0][len(inputs.input_ids[0]):]
                raw_out = self.tokenizer.decode(gen_tokens, skip_special_tokens=True).strip().upper()
            raw_tokens = [re.sub(r"[^A-Z0-9_]", "", tok) for tok in raw_out.replace("-", "_").split()]
            tokens = [t for t in raw_tokens if t]
            if tokens:
                with self._cache_lock:
                    self._en_gloss_cache[cache_key] = list(tokens)
                    if len(self._en_gloss_cache) > self._cache_max:
                        self._en_gloss_cache.popitem(last=False)
            return tokens
        except Exception as exc:
            logger.debug("Qwen english_to_gloss failed for '%s': %s", clean, exc)
            return []


# Global singleton instance (Qwen fallback)
neural_translator = NeuralGlossTranslator.get_instance()

# ── FlanT5 primary translator swap ────────────────────────────────────────
# If fine-tuned flan-t5-base weights exist, use FlanT5ISLTranslator as primary.
# Falls back to Qwen automatically if weights are missing.
try:
    from backend.app.services.nlp.flan_t5_translator import FlanT5ISLTranslator as _FlanT5

    _flan_model_dir = Path("models/weights/flan_t5_isl")
    if (_flan_model_dir / "config.json").exists():
        neural_translator = _FlanT5.get_instance()
        neural_translator.load(async_load=True)
        logger.info(
            "FlanT5ISLTranslator activated as primary translation engine "
            "(weights found at %s).", _flan_model_dir
        )
    else:
        logger.info(
            "FlanT5 weights not found at %s — using Qwen2.5-0.5B as primary "
            "translation engine.", _flan_model_dir
        )
except Exception as _flan_err:
    logger.warning("Could not load FlanT5ISLTranslator: %s", _flan_err)

