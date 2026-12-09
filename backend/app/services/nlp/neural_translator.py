"""
SETU — Neural ISL Gloss-to-English Sequence-to-Sequence Translator
Powered by lightweight Qwen2.5-0.5B-Instruct for open-vocabulary,
fluent English sentence generation from raw sign language tokens.
"""

from __future__ import annotations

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
            self.is_loaded = True
            logger.info("NeuralGlossTranslator loaded successfully on %s.", self.device)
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
                system_prompt = (
                    "You are an expert Indian Sign Language (ISL) to fluent English translator.\n"
                    "ISL uses Subject-Object-Verb (SOV) grammar with clause-final question words (WHERE, WHAT, HOW, WHY, WHEN) "
                    "and clause-final modal verbs (NEED, WANT).\n"
                    "Rules:\n"
                    "1. Clause-final question words must be fronted into standard English questions: 'DOCTOR WHERE' -> 'Where is the doctor?', 'NAME WHAT' -> 'What is your name?'.\n"
                    "2. Clause-final NEED/WANT expresses the signer's desire: 'I HELP NEED' -> 'I need help.', 'WATER WANT' -> 'I want water.'.\n"
                    "3. Clause-final NOT/NO expresses negation: 'TEA LIKE NOT' -> 'I do not like tea.'.\n"
                    "4. Single words/signs express polite requests or greetings: 'WATER' -> 'I would like water.', 'EAT' -> 'I want to eat.', 'HELLO' -> 'Hello!'.\n"
                    "5. Output ONLY the translated English sentence, without extra commentary or quotes."
                )

                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": "ISL: HELLO"},
                    {"role": "assistant", "content": "Hello!"},
                    {"role": "user", "content": "ISL: ME WATER DRINK WANT"},
                    {"role": "assistant", "content": "I want to drink water."},
                    {"role": "user", "content": "ISL: I HELP NEED"},
                    {"role": "assistant", "content": "I need help."},
                    {"role": "user", "content": "ISL: DOCTOR WHERE"},
                    {"role": "assistant", "content": "Where is the doctor?"},
                    {"role": "user", "content": "ISL: YOU NAME WHAT"},
                    {"role": "assistant", "content": "What is your name?"},
                    {"role": "user", "content": "ISL: HOW YOU"},
                    {"role": "assistant", "content": "How are you?"},
                    {"role": "user", "content": "ISL: MOTHER MEDICINE BUY NEED"},
                    {"role": "assistant", "content": "I need medicine for my mother."},
                    {"role": "user", "content": "ISL: MY NAME S A T H W I K"},
                    {"role": "assistant", "content": "My name is Sathwik."},
                    {"role": "user", "content": "ISL: I TEA LIKE NOT"},
                    {"role": "assistant", "content": "I do not like tea."},
                    {"role": "user", "content": f"ISL: {gloss_input}"},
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
                            repetition_penalty=1.1,
                            temperature=None,
                            top_p=None,
                            top_k=None,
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
                result = syntax_transformer._apply_facial_intent(result, [w.upper() for w in deduped], effective_intent)
            if is_question_ctx and not result.endswith("?"):
                result = result.rstrip(".!").strip() + "?"

            return result
        except Exception as e:
            logger.warning("NeuralGlossTranslator inference error: %s. Using heuristic fallback.", e)
            return gloss_input.capitalize() + "."


# Global singleton instance
neural_translator = NeuralGlossTranslator.get_instance()

