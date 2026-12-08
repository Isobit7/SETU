"""
SETU — Vocabulary API Endpoint
Exposes supported signs, categories, display titles, and gesture descriptions.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from fastapi import APIRouter

from backend.app.services.pipeline_manager import pipeline

logger = logging.getLogger("setu.backend.api.vocabulary")

router = APIRouter(prefix="/v1", tags=["vocabulary"])

VOCABULARY_METADATA = [
    {"key": "hello", "display": "HELLO", "category": "Greeting", "description": "Open hand greeting wave or salute"},
    {"key": "thank_you", "display": "THANK YOU", "category": "Courtesy", "description": "Flat hand moving forward from chin/lips"},
    {"key": "good_morning", "display": "GOOD MORNING", "category": "Greeting", "description": "Combined gesture for good morning"},
    {"key": "i", "display": "I / ME", "category": "Pronoun", "description": "Index finger pointing to chest / me"},
    {"key": "you", "display": "YOU", "category": "Pronoun", "description": "Index finger pointing forward to conversation partner"},
]


@router.get("/vocabulary", response_model=None)
async def get_vocabulary(include_all: bool = False) -> Dict[str, Any]:
    """Returns supported signs with display titles and description."""
    if not pipeline.classifier:
        return {"vocabulary": []}
    if not include_all:
        return {
            "vocabulary": VOCABULARY_METADATA,
            "negative_class": "no_sign",
            "total_classes": len(pipeline.classifier.class_names),
        }

    items: List[Dict[str, Any]] = list(VOCABULARY_METADATA)
    seen = {str(item.get("token", "")).upper() for item in items}

    def _add(tok: str, cat: str, desc: str) -> None:
        up = tok.upper().replace(" ", "_")
        if not up or up == "NO_SIGN" or up in seen:
            return
        seen.add(up)
        items.append({"token": up, "display": tok.replace("_", " ").title(), "category": cat, "description": desc})

    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        _add(ch, "static_alphabet", f"ISL static fingerspelling letter {ch}")
    for d in "0123456789":
        _add(d, "numerals", f"ISL numeric digit {d}")

    try:
        from models.registry import ModelRegistry
        from backend.app.services.custom_sign_matcher import custom_sign_matcher
        dyn = ModelRegistry.get("dynamic_unified")
        dyn_classes = getattr(dyn, "classes", None) or getattr(getattr(dyn, "amrita", None), "class_names", []) or []
        for tok in dyn_classes:
            _add(str(tok), "dynamic_phrase", "Dynamic conversational ISL sign")
        for c_tok in custom_sign_matcher.labels:
            _add(c_tok, "custom_recorded", "User-recorded custom sign prototype")
    except Exception:
        pass

    return {
        "vocabulary": items,
        "negative_class": "no_sign",
        "total_classes": len(items),
    }
