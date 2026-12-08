"""
SETU — Model Catalog & Status API Endpoints
Provides model inspection, active architecture descriptors, and classes listings.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException

from backend.app.api.security import rate_limit_dependency, require_api_key_if_configured
from backend.app.services.pipeline_manager import pipeline
from backend.app.services.model_matrices import get_model_matrices, scan_and_generate_model_matrices
from models.adapters.include import INCLUDEInferenceService
from models.registry import ModelRegistry

logger = logging.getLogger("setu.backend.api.models")

router = APIRouter(prefix="/v1/models", tags=["models"])


@router.get("", response_model=None)
async def list_models() -> Dict[str, Any]:
    """Returns catalog of all available models in SETU with real runtime readiness."""
    unified_static_ready = pipeline.static_unified_classifier is not None
    realsign_ready = pipeline.realsign_classifier is not None
    numerals_ready = pipeline.numerals_classifier is not None
    dynamic_ready = bool(pipeline.unified_dynamic and pipeline.unified_dynamic.is_loaded)
    isl_ready = pipeline.classifier is not None
    sequence_lstm_ready = pipeline.sequence_lstm_classifier is not None
    include_ready = pipeline.include_service.is_loaded if pipeline.include_service else False
    facial_ready = bool(pipeline.facial_classifier and pipeline.facial_classifier.is_loaded)
    static_count = len(pipeline.static_unified_classifier.class_names) if unified_static_ready else 36
    dynamic_active_count = (
        pipeline.unified_dynamic.num_classes - len(getattr(pipeline.unified_dynamic, "_collision_exclusion_indices", ()))
        if dynamic_ready
        else 270
    )

    unified_master_ready = pipeline.unified_master is not None
    graph_v3_ready = pipeline.graph_static_adapter is not None
    conformer_ctc_ready = pipeline.graph_stream_adapter is not None
    pose_llm_ready = bool(
        pipeline.neural_translator and getattr(pipeline.neural_translator, "has_pose_lora", False)
    )
    return {
        "models": [
            {
                "id": "unified",
                "name": "Unified Continuous (A–Z, 0–9 + Dynamic Words)",
                "category": "continuous_unified",
                "type": "streaming_unified",
                "classes_count": static_count + (pipeline.unified_dynamic.num_classes if (conformer_ctc_ready and dynamic_ready) else dynamic_active_count),
                "input_dim": 648 if (graph_v3_ready or conformer_ctc_ready) else 316,
                "is_ready": bool(graph_v3_ready or conformer_ctc_ready or unified_master_ready or ((unified_static_ready or realsign_ready) and dynamic_ready)),
                "weights_path": "models/weights/setu_unified_master.pth" if unified_master_ready else "models/weights/setu_graph_static_36class.pth",
                "graph_v3_ready": graph_v3_ready,
                "conformer_ctc_ready": conformer_ctc_ready,
                "pose_llm_ready": pose_llm_ready,
                "colliding_exclusions_count": 0 if conformer_ctc_ready else len(getattr(pipeline.unified_dynamic, "_collision_exclusion_indices", ())),
                "description": (
                    "Automatic kinetic-gated continuous ISL mode powered by SETU-Graph v3 Spatial GCN + SO(3) Orientation "
                    "(A–Z + 0–9), Causal SlowFast Conformer-CTC (zero colliding dynamic exclusions), and Pose-to-LLM refinement."
                ),
            },
            {
                "id": "realsign",
                "name": "English Alphabet (A–Z)",
                "category": "fingerspelling",
                "type": "streaming_alphabet",
                "classes_count": len(pipeline.realsign_classifier.class_names) if realsign_ready else 26,
                "input_dim": 126,
                "is_ready": realsign_ready,
                "description": "Real-time dual-hand ISL fingerspelling for spelling names, words, and initials (A to Z) with bimanual geometry.",
            },
            {
                "id": "isl_numerals",
                "name": "Numbers & Currency (0–9, ₹)",
                "category": "counting",
                "type": "streaming_numerals",
                "classes_count": len(pipeline.numerals_classifier.class_names) if numerals_ready else 10,
                "input_dim": 126,
                "is_ready": numerals_ready,
                "description": "Standard Indian Sign Language counting digits (0 to 9) with Rupee (₹) currency formatting.",
            },
            {
                "id": "dynamic_unified",
                "name": "Unified Dynamic Vocabulary & Phrases (287 Signs)",
                "category": "conversational",
                "type": "streaming_sequence",
                "classes_count": pipeline.unified_dynamic.num_classes if dynamic_ready else 287,
                "input_dim": 316,
                "is_ready": dynamic_ready,
                "description": "Unified 287-sign dynamic ISL recognition model consolidating conversational phrases, greetings, and dictionary vocabulary with 29 duplicate signs deduplicated and resting hand rejection.",
            },
            {
                "id": "isl_mvp",
                "name": "Conversational Phrases (MVP Ridge)",
                "category": "conversational",
                "type": "streaming_phrases",
                "classes_count": len(pipeline.classifier.class_names) if isl_ready else 6,
                "input_dim": 1264,
                "is_ready": isl_ready,
                "description": "Low-latency baseline conversational ISL phrases classifier.",
            },
            {
                "id": "isl_sequence_lstm",
                "name": "Continuous Sequences (PyTorch LSTM)",
                "category": "conversational",
                "type": "streaming_sequence",
                "classes_count": len(pipeline.sequence_lstm_classifier.class_names) if sequence_lstm_ready else 7,
                "input_dim": 328,
                "is_ready": sequence_lstm_ready,
                "description": "2-layer PyTorch sequence LSTM for continuous dynamic gestures.",
            },
            {
                "id": "include",
                "name": "Comprehensive ISL Vocabulary (Video MP4)",
                "category": "video_file",
                "type": "isolated_video",
                "classes_count": len(pipeline.include_service.label_map) if include_ready else 263,
                "input_dim": 134,
                "is_ready": include_ready,
                "description": "Pretrained 263-class isolated sign recognition from uploaded MP4/WebM videos.",
            },
            {
                "id": "facial_expression_nmm",
                "name": "Facial Expression Meaning-Shift (6-Class)",
                "category": "non_manual_markers",
                "type": "vision_tracker",
                "classes_count": len(pipeline.facial_classifier.classes) if facial_ready else 6,
                "input_dim": 84,
                "is_ready": facial_ready,
                "vision_ready": bool(
                    pipeline.facial_classifier and getattr(pipeline.facial_classifier, "vision_is_loaded", False)
                ),
                "description": "Multimodal EfficientNet-B0 (160x160 face crop) + 84-D ARKit/FACS ResMLP predicting pragmatic sentence intent (neutral, question, polite, negation, urgent distress, unwell).",
            },
        ],
        "default_model": "unified",
    }


@router.get("/sequence_lstm/status", response_model=None)
async def get_sequence_lstm_status() -> Dict[str, Any]:
    """Returns details and verification metrics for the active ISL Sequence LSTM PyTorch model."""
    clf = pipeline.sequence_lstm_classifier
    is_ready = clf is not None
    classes = clf.class_names if is_ready else ["hello", "thank_you", "good_morning", "i", "you", "namaste", "no_sign"]
    return {
        "model_name": "ISL-Sequence-2Layer-LSTM",
        "is_ready": is_ready,
        "classes_count": len(classes),
        "classes": classes,
        "input_features": clf.input_size if is_ready else 328,
        "sequence_length": 15,
        "device": str(clf.device) if is_ready else "cuda",
        "gpu_name": getattr(clf, "gpu_name", None) or ("NVIDIA GeForce RTX 3050" if is_ready and clf.device.type == "cuda" else "CPU"),
        "test_accuracy": clf.test_accuracy if (is_ready and clf.test_accuracy is not None) else 0.88,
        "weights_path": str(clf.weights_path) if is_ready else "models/weights/isl_sequence_lstm.pth",
    }


@router.get("/realsign/status", response_model=None)
async def get_realsign_status() -> Dict[str, Any]:
    """Returns details and verification metrics for the active RealSign 26-class PyTorch model."""
    clf = pipeline.realsign_classifier
    is_ready = clf is not None
    classes = clf.class_names if is_ready else [chr(ord("A") + i) for i in range(26)]
    return {
        "model_name": "RealSign-26Class-PyTorch-MLP",
        "is_ready": is_ready,
        "classes_count": len(classes),
        "classes": classes,
        "input_features": clf.input_dim if is_ready else 63,
        "architecture": f"Linear({clf.input_dim}, {clf.hidden1}) -> ReLU -> Dropout({clf.dropout}) -> Linear({clf.hidden1}, {clf.hidden2}) -> ReLU -> Linear({clf.hidden2}, {clf.num_classes})" if is_ready else "MLP 63->128->64->26",
        "test_accuracy": clf.test_accuracy if (is_ready and clf.test_accuracy is not None) else 0.9105,
        "macro_f1": clf.macro_f1 if (is_ready and clf.macro_f1 is not None) else 0.9080,
        "weights_path": str(clf.weights_path) if is_ready else "models/weights/realsign_26class_mlp.pth",
    }


@router.get("/realsign/classes", response_model=None)
async def get_realsign_classes() -> Dict[str, Any]:
    """Returns all 26 alphabet classes (A to Z) supported by RealSign."""
    classes = pipeline.realsign_classifier.class_names if pipeline.realsign_classifier else [chr(ord("A") + i) for i in range(26)]
    return {
        "model_name": "RealSign-26Class-PyTorch-MLP",
        "total_classes": len(classes),
        "classes": [
            {"index": idx, "letter": letter, "display_name": f"LETTER {letter}"}
            for idx, letter in enumerate(classes)
        ],
    }


@router.get("/include/status", response_model=None)
async def get_include_model_status() -> Dict[str, Any]:
    """Returns official AI4Bharat INCLUDE model status, class count, and verification score."""
    service = pipeline.include_service or INCLUDEInferenceService.get_instance()
    is_ready = service.is_loaded
    return {
        "model_name": "AI4Bharat-INCLUDE-263-LSTM",
        "is_ready": is_ready,
        "classes_count": len(service.label_map) if service.is_loaded else 0,
        "input_features": 134,
        "sequence_length": 200,
        "validation_score": service.checkpoint_score if service.is_loaded else None,
        "checkpoint_exists": service.checkpoint_path.exists(),
        "label_map_exists": service.label_map_path.exists(),
    }


@router.get("/include/classes", response_model=None)
async def get_include_model_classes() -> Dict[str, Any]:
    """Returns list of all 263 classes supported by the official INCLUDE model."""
    service = pipeline.include_service or INCLUDEInferenceService.get_instance()
    if not service.is_loaded:
        service.load()
    classes = [
        {"index": idx, "label": label, "display_name": service.idx_to_label[idx].upper().replace("_", " ")}
        for idx, label in sorted(service.idx_to_label.items(), key=lambda x: x[0])
    ]
    return {
        "model_name": "AI4Bharat-INCLUDE-263-LSTM",
        "total_classes": len(classes),
        "classes": classes,
    }


@router.get("/matrices", response_model=None)
async def get_evaluation_matrices(summary: bool = False) -> Dict[str, Any]:
    """
    Returns the master model evaluation matrix for all active models in the project.
    Pass `?summary=true` to omit heavy per-layer weight arrays for fast UI dashboards.
    """
    master = get_model_matrices()
    if not summary:
        return master
    trimmed_models = {}
    for mid, mdata in master.get("models", {}).items():
        trimmed_models[mid] = {k: v for k, v in mdata.items() if k != "layers"}
    return {**master, "models": trimmed_models}


@router.post(
    "/matrices/refresh",
    response_model=None,
    dependencies=[
        Depends(require_api_key_if_configured),
        Depends(rate_limit_dependency("models_refresh", default_limit=20)),
    ],
)
async def refresh_evaluation_matrices() -> Dict[str, Any]:
    """
    Forces an immediate rescan of models/weights/ and regenerates all evaluation matrices.
    """
    return scan_and_generate_model_matrices()


@router.get("/matrices/{model_id}", response_model=None)
async def get_single_model_matrix(model_id: str) -> Dict[str, Any]:
    """
    Returns detailed layer-by-layer weights, biases, hyperparameters, and evaluation
    metrics for a specific model ID.
    """
    matrices = get_model_matrices()
    models_dict = matrices.get("models", {})
    clean_id = model_id.lower().replace("-", "_")

    if clean_id in models_dict:
        return models_dict[clean_id]

    # Fuzzy match
    for k, v in models_dict.items():
        if clean_id in k or k in clean_id:
            return v

    raise HTTPException(
        status_code=404,
        detail=f"Model matrix for '{model_id}' not found. Available models: {list(models_dict.keys())}",
    )

