"""
SETU — WebSocket Control Message Dispatcher
Handles JSON text commands on /ws/recognize without bloating the streaming frame loop.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Dict

from fastapi import WebSocket

from backend.app.services.nlp.domain_packs import domain_packs_manager
from backend.app.services.pipeline_manager import pipeline
from backend.app.websocket.ws_common import (
    DISPLAY_NAMES,
    RecognitionSessionState,
    VALID_MODELS,
    normalize_model_name,
)
from config.settings import CONFIDENCE_THRESHOLD_ALPHABET
from models.adapters.facial_nmm import FACIAL_INTENT_MEANINGS
from training.features.facial_geometry import FACIAL_INTENT_CLASSES

logger = logging.getLogger("setu.backend.ws")


def _sentence_state_payload(state: RecognitionSessionState, message: str) -> Dict[str, Any]:
    """Build standard info payload containing updated sentence and translation fields."""
    acc = state.accumulator
    return {
        "type": "info",
        "message": message,
        "sentence_buffer": acc.sentence_buffer,
        "sentence_tokens": list(acc.sentence_tokens),
        "current_word": acc.current_word,
        "word_validation": acc.last_word_validation,
        "translator_mode": "qwen2.5_main" if getattr(acc.neural_translator, "is_loaded", False) else "rules_fallback",
        "translated_text": acc.translated_text,
        "translated_indic": acc.translated_indic,
        "translations": {"en": acc.translated_text, **acc.translated_indic},
        "facial_intent": acc.facial_intent,
        "facial_intent_confidence": round(acc.facial_confidence, 4),
        "facial_meaning_mode": state.facial_tracker.meaning_mode,
        "facial_explanation": acc.facial_explanation,
        "facial_override_active": state.facial_tracker.manual_override is not None,
    }


async def handle_control_text(state: RecognitionSessionState, websocket: WebSocket, text_str: str) -> None:
    """Parse and execute a JSON control command over an active recognition WebSocket."""
    try:
        payload = json.loads(text_str)
        action = payload.get("action")

        if action == "ping":
            await websocket.send_json({"type": "pong", "time": time.time()})

        elif action == "reset":
            state.reset_detection_buffers(pipeline, clear_sentence=True)
            await websocket.send_json({"type": "info", "message": "Buffer reset"})

        elif action == "clear_sentence":
            state.accumulator.reset()
            state.facial_tracker.reset_sentence()
            await websocket.send_json(_sentence_state_payload(state, "Sentence buffer cleared"))

        elif action == "backspace":
            state.accumulator.backspace()
            await websocket.send_json(_sentence_state_payload(state, "Backspace applied"))

        elif action == "add_space":
            if state.accumulator.current_word:
                committed_word = (
                    state.accumulator.spell_corrector.correct(state.accumulator.current_word)
                    if state.accumulator.spell_corrector is not None
                    else state.accumulator.current_word
                )
                state.accumulator.sentence_tokens.append(committed_word)
                state.accumulator.current_word = ""
                state.accumulator._tokens_changed = True
            if state.accumulator.sentence_tokens:
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(None, state.accumulator.translate_sentence, False)
            await websocket.send_json(_sentence_state_payload(state, "Word boundary committed"))

        elif action in ("resolve_disambiguation", "select_disambiguation"):
            selected_label = str(payload.get("selected", payload.get("choice", ""))).strip().lower()
            if selected_label in ("left", "option_a") and state.disambiguation_top1:
                selected_label = state.disambiguation_top1.lower()
            elif selected_label in ("right", "option_b") and state.disambiguation_top2:
                selected_label = state.disambiguation_top2.lower()

            if selected_label:
                is_static_char = len(selected_label) == 1 and selected_label.isalnum()
                disp = (
                    selected_label.upper()
                    if is_static_char
                    else DISPLAY_NAMES.get(selected_label, selected_label.upper().replace("_", " "))
                )
                state.accumulator.add_token(disp, token_type="letter" if is_static_char else "phrase", timestamp=time.time())
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(None, state.accumulator.translate_sentence, False)
                state.disambiguation_active = False
                state.disambiguation_options = []
                state.disambiguation_top1 = ""
                state.disambiguation_top2 = ""
                state.disambiguation_signing_hand = ""
                state.disambiguation_pending_pair = ("", "")
                state.disambiguation_pending_count = 0
                state.disambiguation_choice_candidate = ""
                state.disambiguation_choice_streak = 0
                state.disambiguation_override_label = ""
                state.disambiguation_override_until = 0.0
                state.disambiguation_cooldown_until = time.time() + 2.5
                await websocket.send_json(
                    _sentence_state_payload(state, f"Resolved disambiguation with {disp}")
                )
            else:
                await websocket.send_json({"type": "info", "message": "Disambiguation acknowledged"})

        elif action == "set_mirror":
            state.client_mirrored = bool(payload.get("mirrored", True))
            await websocket.send_json({"type": "info", "message": f"Mirror set to {state.client_mirrored}", "mirrored": state.client_mirrored})

        elif action == "accept_prediction":
            phrase = str(payload.get("phrase", "")).strip()
            if phrase:
                state.accumulator.add_token(phrase.upper(), token_type="phrase", timestamp=time.time())
                loop = asyncio.get_running_loop()
                await loop.run_in_executor(None, state.accumulator.translate_sentence, False)
                await websocket.send_json(
                    _sentence_state_payload(state, f"Accepted predictive phrase: {phrase}")
                )

        elif action in ("set_buffer_mode", "set_insertion_mode"):
            mode = str(payload.get("mode", "head_nod")).lower()
            state.require_head_nod_confirm = mode in ("head_nod", "nod", "intentional", "nod_confirm")
            logger.info("WS buffer mode updated: require_head_nod_confirm=%s", state.require_head_nod_confirm)
            await websocket.send_json({
                "type": "info",
                "message": f"Buffer insertion mode: {'Head-Nod Confirmed' if state.require_head_nod_confirm else 'Auto-Stream'}",
                "require_head_nod_confirm": state.require_head_nod_confirm,
            })

        elif action == "set_context_prior":
            state.enable_context_prior = bool(payload.get("enabled", False))
            await websocket.send_json({
                "type": "info",
                "message": f"Static context prior {'enabled' if state.enable_context_prior else 'disabled (pure physical routing)'}",
                "enable_context_prior": state.enable_context_prior,
            })

        elif action in ("set_head_threshold", "set_head_sensitivity"):
            scale = payload.get("scale", payload.get("threshold_scale"))
            freq = payload.get("min_frequency_hz", payload.get("frequency_hz"))
            state.session_nmm_detector.configure(
                threshold_scale=float(scale) if scale is not None else None,
                min_frequency_hz=float(freq) if freq is not None else None,
            )
            logger.info(
                "WS head threshold updated: scale=%.2f, min_freq=%.2f Hz",
                state.session_nmm_detector.threshold_scale,
                state.session_nmm_detector.min_frequency_hz,
            )
            await websocket.send_json({
                "type": "info",
                "message": (
                    f"Head threshold configured (scale={state.session_nmm_detector.threshold_scale:.2f}, "
                    f"min_freq={state.session_nmm_detector.min_frequency_hz:.2f} Hz)"
                ),
                "head_threshold_scale": state.session_nmm_detector.threshold_scale,
                "head_min_frequency_hz": state.session_nmm_detector.min_frequency_hz,
            })

        elif action in ("undo", "reject_last"):
            state.accumulator.reject_last()
            await websocket.send_json(_sentence_state_payload(state, "Removed last token from sentence buffer"))

        elif action == "set_model":
            req_model = normalize_model_name(str(payload.get("model", "realsign")), fallback="")
            if req_model in VALID_MODELS:
                state.active_model = req_model
                if state.accumulator.current_word:
                    committed_word = (
                        state.accumulator.spell_corrector.correct(state.accumulator.current_word)
                        if state.accumulator.spell_corrector is not None
                        else state.accumulator.current_word
                    )
                    state.accumulator.sentence_tokens.append(committed_word)
                    state.accumulator.current_word = ""
                    state.accumulator._tokens_changed = True
                    await asyncio.get_running_loop().run_in_executor(
                        None, state.accumulator.translate_sentence, False
                    )
                state.reset_detection_buffers(pipeline, clear_sentence=False)
                await websocket.send_json({
                    "type": "info",
                    "message": f"Active classifier model switched to {state.active_model}",
                    "active_model": state.active_model,
                    "sentence_buffer": state.accumulator.sentence_buffer,
                    "translated_text": state.accumulator.translated_text,
                    "translated_indic": state.accumulator.translated_indic,
                })

        elif action == "set_threshold":
            val = float(payload.get("threshold", CONFIDENCE_THRESHOLD_ALPHABET))
            state.client_threshold = max(0.10, min(0.95, val))
            await websocket.send_json({
                "type": "info",
                "message": f"Confidence threshold set to {state.client_threshold}",
                "threshold": state.client_threshold,
            })

        elif action == "set_object_detection":
            # YOLO-World / Show-and-Sign object detection is disabled in live camera mode
            state.enable_object_detection = False
            state.current_detected_objects = []
            await websocket.send_json({
                "type": "info",
                "message": "Object detection disabled",
                "object_detection_enabled": False,
            })

        elif action == "set_language":
            req_lang = str(payload.get("language", "en")).strip().lower()
            state.accumulator.target_language = req_lang
            await websocket.send_json({
                "type": "info",
                "message": f"Target translation language set to {req_lang}",
                "target_language": req_lang,
            })

        elif action == "set_calibration":
            if "rest_y" in payload:
                try:
                    calib_y = float(payload["rest_y"])
                    state.client_rest_y = max(0.50, min(0.95, calib_y))
                except (ValueError, TypeError):
                    pass
            face_calibrated = False
            if "face_baseline" in payload:
                face_calibrated = state.facial_tracker.set_baseline(payload.get("face_baseline"))
            elif payload.get("calibrate_face"):
                for v in state.recent_face_84d:
                    state.facial_tracker.add_calibration_sample(v)
                face_calibrated = state.facial_tracker.finalize_calibration() is not None
            await websocket.send_json({
                "type": "info",
                "message": (
                    f"Personal calibration updated (rest_y={state.client_rest_y:.2f}"
                    f"{', neutral face locked' if face_calibrated else ''})"
                ),
                "rest_y": state.client_rest_y,
                "face_calibrated": state.facial_tracker.baseline_84d is not None,
            })

        elif action == "set_facial_meaning_mode":
            mode = str(payload.get("mode", "auto")).strip().lower()
            state.facial_tracker.meaning_mode = "literal" if mode == "literal" else "auto"
            if state.facial_tracker.meaning_mode == "literal":
                state.accumulator.update_facial_intent("neutral", 1.0, "Literal mode active (facial modifier off)")
            elif state.facial_tracker.manual_override in FACIAL_INTENT_CLASSES:
                ovr = str(state.facial_tracker.manual_override)
                state.accumulator.update_facial_intent(ovr, 1.0, f"Manual selection: {FACIAL_INTENT_MEANINGS.get(ovr, ovr)}")
            if state.accumulator.sentence_tokens or state.accumulator.current_word:
                await asyncio.get_running_loop().run_in_executor(
                    None, state.accumulator.translate_sentence, False
                )
            await websocket.send_json(
                _sentence_state_payload(
                    state,
                    f"Facial meaning mode set to {'Literal Only' if state.facial_tracker.meaning_mode == 'literal' else 'Auto Face'}",
                )
            )

        elif action == "override_facial_intent":
            req_intent = str(payload.get("intent", "auto")).strip().lower()
            if req_intent in ("auto", "clear", ""):
                state.facial_tracker.manual_override = None
                state.facial_tracker.reset_sentence()
                state.accumulator.update_facial_intent("neutral", 1.0, "Returned to automatic live facial detection")
                msg = "Facial meaning returned to Auto Face"
            elif req_intent in FACIAL_INTENT_CLASSES:
                state.facial_tracker.meaning_mode = "auto"
                state.facial_tracker.manual_override = req_intent
                expl = f"Manual selection: {FACIAL_INTENT_MEANINGS.get(req_intent, req_intent)}"
                state.accumulator.update_facial_intent(req_intent, 1.0, expl)
                msg = f"Facial meaning set to {FACIAL_INTENT_MEANINGS.get(req_intent, req_intent)}"
            else:
                msg = f"Unknown facial intent '{req_intent}'"
            if state.accumulator.sentence_tokens or state.accumulator.current_word:
                await asyncio.get_running_loop().run_in_executor(
                    None, state.accumulator.translate_sentence, False
                )
            await websocket.send_json(_sentence_state_payload(state, msg))

        elif action == "set_domain":
            domain_name = str(payload.get("domain", "general")).strip().lower()
            domain_packs_manager.set_domain(domain_name)
            suggestions = domain_packs_manager.get_domain_suggestions(limit=5)
            await websocket.send_json({
                "type": "info",
                "message": f"Active vocabulary domain switched to {domain_name}",
                "active_domain": domain_name,
                "domain_suggestions": suggestions,
            })

        elif action == "set_nmm":
            state.accumulator.update_non_manual_grammar(
                is_question=bool(payload.get("is_question", False)),
                is_negation=bool(payload.get("is_negation", False)),
                is_affirmation=bool(payload.get("is_affirmation", False)),
            )
            await websocket.send_json({
                "type": "info",
                "message": "NMM grammar updated",
                "question": state.accumulator.detected_question,
                "negation": state.accumulator.detected_negation,
                "affirmation": state.accumulator.detected_affirmation,
            })

    except Exception as e:
        logger.warning("Error processing text command: %s", e)
