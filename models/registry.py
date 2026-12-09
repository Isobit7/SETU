"""
SETU — Machine Learning Model Registry & Swappable Inference Engines
Decouples ML model architectures, weights, and inference runtimes from HTTP/WebSocket routing.
Allows models to be swapped, benchmarked, or upgraded safely without server restarts or router rewrites.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Type

from models.adapters.realsign import RealSignClassifier, RealSignMLP, RealSignPrediction
from models.adapters.unified_master import UnifiedMasterClassifier
from models.adapters.unified_static_moe import UnifiedStaticMoEClassifier
from models.adapters.mvp import ISLMvpClassifier
from models.adapters.sequence_lstm import ISLSequenceLSTMClassifier
from models.adapters.include import IncludeClassifier
from models.adapters.rf_uv11 import RFUV11Adapter
from models.adapters.amrita import AmritaPhraseClassifier
from models.adapters.dynamic_unified import UnifiedDynamicAdapter
from models.adapters.facial_nmm import FacialExpressionClassifier
from models.adapters.graph_v3_runtime import GraphV3StaticAdapter, GraphV3StreamAdapter

logger = logging.getLogger("setu.models.registry")


class ModelType(str, Enum):
    STREAMING_ALPHABET = "streaming_alphabet"
    STREAMING_PHRASE = "streaming_phrases"
    STREAMING_SEQUENCE = "streaming_sequence"
    STREAMING_UNIFIED = "streaming_unified"
    ISOLATED_VIDEO = "isolated_video"
    VISION_TRACKER = "vision_tracker"


@dataclass
class ModelMetadata:
    """Metadata describing a registered model engine."""
    model_id: str
    name: str
    model_type: ModelType
    input_dim: int
    num_classes: int
    weights_path: Path
    description: str
    device: str = "cpu"
    version: str = "1.0.0"
    metrics: Dict[str, float] = field(default_factory=dict)
    is_ready: bool = False


class ModelRegistry:
    """Central registry for discovering, registering, and instantiating SETU ML inference models."""

    _instances: Dict[str, Any] = {}
    _factories: Dict[str, Callable[[], Any]] = {}
    _metadata: Dict[str, ModelMetadata] = {}

    @classmethod
    def register(
        cls,
        model_id: str,
        name: str,
        model_type: ModelType,
        input_dim: int,
        num_classes: int,
        weights_path: Path,
        description: str,
        factory: Callable[[], Any],
        device: str = "cpu",
        version: str = "1.0.0",
        metrics: Optional[Dict[str, float]] = None,
    ) -> None:
        """Registers a model factory and metadata."""
        meta = ModelMetadata(
            model_id=model_id,
            name=name,
            model_type=model_type,
            input_dim=input_dim,
            num_classes=num_classes,
            weights_path=weights_path,
            description=description,
            device=device,
            version=version,
            metrics=metrics or {},
            is_ready=False,
        )
        cls._metadata[model_id] = meta
        cls._factories[model_id] = factory
        logger.debug("Registered model engine: %s (%s)", model_id, name)

    @classmethod
    def get(cls, model_id: str) -> Optional[Any]:
        """Retrieves or instantiates the singleton instance for a given model ID or alias."""
        ALIASES = {
            "unified": "setu_unified_static_moe",
            "unified_master": "setu_unified_master",
            "realsign": "realsign_multisigner_mlp",
            "realsign_alphabet": "realsign_26class_alphabet",
            "amrita": "amrita_isl_phrase_bilstm",
            "amrita_phrase": "amrita_isl_phrase_bilstm",
            "include": "ai4bharat_include_263sign",
            "include_stream": "ai4bharat_include_263sign",
            "isl_mvp": "isl_mvp_5sign",
        }
        canonical_id = ALIASES.get(model_id, model_id)

        if canonical_id in cls._instances:
            return cls._instances[canonical_id]

        factory = cls._factories.get(canonical_id)
        if not factory:
            logger.warning("No factory registered for model_id '%s' (canonical: '%s')", model_id, canonical_id)
            return None

        try:
            instance = factory()
            cls._instances[canonical_id] = instance
            if canonical_id in cls._metadata:
                cls._metadata[canonical_id].is_ready = True
            logger.info("Instantiated model engine '%s' via registry", canonical_id)
            return instance
        except Exception as e:
            logger.error("Failed to instantiate model '%s': %s", canonical_id, e, exc_info=True)
            return None

    @classmethod
    def list_models(cls) -> List[Dict[str, Any]]:
        """Returns catalog of all registered models for API consumption."""
        result = []
        for model_id, meta in cls._metadata.items():
            result.append({
                "id": meta.model_id,
                "name": meta.name,
                "type": meta.model_type.value,
                "classes_count": meta.num_classes,
                "input_dim": meta.input_dim,
                "weights_path": str(meta.weights_path),
                "is_ready": meta.is_ready or (model_id in cls._instances),
                "device": meta.device,
                "version": meta.version,
                "metrics": meta.metrics,
                "description": meta.description,
            })
        return result

    @classmethod
    def clear(cls) -> None:
        """Clears cached instances (useful for testing or hot-reloading)."""
        cls._instances.clear()
        for meta in cls._metadata.values():
            meta.is_ready = False


# Register production model engines
ModelRegistry.register(
    model_id="realsign_multisigner_mlp",
    name="RealSign ISL 26-Class Multi-Signer Unified MLP",
    model_type=ModelType.STREAMING_ALPHABET,
    input_dim=126,
    num_classes=26,
    weights_path=Path("models/weights/realsign_multisigner_mlp.pth"),
    description="Unified multi-dataset 26-class ISL alphabet model trained on 49,601 samples across RealSign, Static ISL, ISL Master Clean, HF ISL, and SETU custom recordings with canonical RH mirroring.",
    factory=lambda: RealSignClassifier(Path("models/weights/realsign_multisigner_mlp.pth")),
    version="2.1.0",
    metrics={"test_accuracy": 0.9453, "macro_f1": 0.9446, "realsign_test_accuracy": 0.9442, "isl_master_test_accuracy": 0.9799, "hf_isl_test_accuracy": 0.9800, "static_isl_test_accuracy": 0.9227, "setu_custom_test_accuracy": 0.7373, "dataset_samples": 49601},
)

ModelRegistry.register(
    model_id="realsign_26class_alphabet",
    name="RealSign ISL 26-Class Alphabet PyTorch MLP",
    model_type=ModelType.STREAMING_ALPHABET,
    input_dim=126,
    num_classes=26,
    weights_path=Path("models/weights/realsign_26class_mlp.pth"),
    description="[Legacy Baseline] RealSign 26-class ISL alphabet fingerspelling (A–Z) PyTorch MLP classifier (superseded by setu_graph_static_36class).",
    factory=lambda: RealSignClassifier(Path("models/weights/realsign_26class_mlp.pth")),
    version="1.1.0",
    metrics={"test_accuracy": 0.9499, "macro_f1": 0.8319},
)

ModelRegistry.register(
    model_id="isl_mvp_5sign",
    name="ISL Conversational 5-Sign Ridge Classifier",
    model_type=ModelType.STREAMING_PHRASE,
    input_dim=158,
    num_classes=6,
    weights_path=Path("models/weights/isl_mvp_model.npz"),
    description="[Legacy Baseline] Conversational ISL MVP classifier recognizing 5 essential phrases (HELLO, THANK_YOU, GOOD_MORNING, I, YOU) plus NO_SIGN background (superseded by setu_unified_conformer_ctc).",
    factory=lambda: ISLMvpClassifier(Path("models/weights/isl_mvp_model.npz")),
    version="1.0.0",
    metrics={"accuracy": 1.0, "latency_ms": 0.42},
)

ModelRegistry.register(
    model_id="isl_sequence_lstm",
    name="ISL 7-Class Dynamic Phrase BiLSTM",
    model_type=ModelType.STREAMING_SEQUENCE,
    input_dim=158,
    num_classes=7,
    weights_path=Path("models/weights/isl_sequence_lstm.pth"),
    description="[Legacy Baseline] Bidirectional LSTM model processing 30-frame temporal landmark sequences for dynamic ISL expressions (superseded by setu_unified_conformer_ctc).",
    factory=lambda: ISLSequenceLSTMClassifier(Path("models/weights/isl_sequence_lstm.pth")),
    version="1.0.0",
    metrics={"accuracy": 0.942, "sequence_length": 30},
)

ModelRegistry.register(
    model_id="ai4bharat_include_263sign",
    name="AI4Bharat INCLUDE 263-Sign Video LSTM",
    model_type=ModelType.ISOLATED_VIDEO,
    input_dim=134,
    num_classes=263,
    weights_path=Path("models/pretrained/include_no_cnn_lstm.pth"),
    description="Large-vocabulary Indian Sign Language video classifier covering 263 concepts across 15 semantic domains.",
    factory=lambda: IncludeClassifier(
        checkpoint_path=Path("models/pretrained/include_no_cnn_lstm.pth"),
        label_map_path=Path("models/pretrained/label_map_include.json"),
    ),
    version="1.0.0",
    metrics={"vocabulary_size": 263, "source": "AI4Bharat Zenodo 4010759"},
)

ModelRegistry.register(
    model_id="roboflow_yolov11_gestures",
    name="RF-UV-11 Pretrained 26-Class ISL Gesture Model",
    model_type=ModelType.STREAMING_ALPHABET,
    input_dim=63,
    num_classes=26,
    weights_path=Path("models/pretrained/rf_uv_11_model.h5"),
    description="[Legacy Pretrained Baseline - Deprecated for canonical 126-D] RF-UV-11 pretrained 26-class single-hand ISL alphabet fingerspelling (A–Z) MLP expecting raw un-normalized 63-D inputs.",
    factory=lambda: RFUV11Adapter(model_path=Path("models/pretrained/rf_uv_11_model.h5")),
    version="1.0.0",
    metrics={},
)

ModelRegistry.register(
    model_id="setu_unified_static_moe",
    name="SETU Unified Static Mixture-of-Experts (A–Z + 0–9)",
    model_type=ModelType.STREAMING_ALPHABET,
    input_dim=126,
    num_classes=36,
    weights_path=Path("models/weights/setu_unified_static_moe_mlp.pth"),
    description="Merged Mixture-of-Experts unifying the 26-class Alphabet expert (A–Z) and 10-class Numerals expert (0–9) via a learned invariant Domain Router and context homograph arbitration.",
    factory=lambda: UnifiedStaticMoEClassifier(Path("models/weights/setu_unified_static_moe_mlp.pth")),
    version="2.0.0",
    metrics={"test_accuracy": 0.9422, "macro_f1": 0.9313, "setu_custom_accuracy": 0.7512, "numerals_test_accuracy": 0.9582},
)

ModelRegistry.register(
    model_id="realsign_static_36class",
    name="SETU Unified 36-Class Static ISL MLP (A–Z + 0–9)",
    model_type=ModelType.STREAMING_ALPHABET,
    input_dim=126,
    num_classes=36,
    weights_path=Path("models/weights/realsign_static_36class_mlp.pth"),
    description="Unified static ISL classifier supporting all 26 letters (A–Z) and all 10 numerals (0–9) simultaneously without switching.",
    factory=lambda: RealSignClassifier(Path("models/weights/realsign_static_36class_mlp.pth")),
    version="1.0.0",
    metrics={"test_accuracy": 0.9447, "macro_f1": 0.9300, "numerals_test_accuracy": 0.9512},
)

ModelRegistry.register(
    model_id="isl_numerals",
    name="ISL 10-Class Numerals MLP",
    model_type=ModelType.STREAMING_ALPHABET,
    input_dim=126,
    num_classes=10,
    weights_path=Path("models/weights/isl_numerals_mlp.pth"),
    description="Authentic ISL numerical digits 0–9 recognition model trained on dual-hand 126-D normalized MediaPipe landmarks.",
    factory=lambda: RealSignClassifier(Path("models/weights/isl_numerals_mlp.pth")),
    version="1.0.0",
    metrics={"test_accuracy": 0.9408, "macro_f1": 0.9396},
)

ModelRegistry.register(
    model_id="isl_dynamic_master_bilstm",
    name="SETU Master 53-Class Conv1D+BiLSTM+Attention",
    model_type=ModelType.STREAMING_PHRASE,
    input_dim=316,
    num_classes=53,
    weights_path=Path("models/weights/isl_dynamic_master_bilstm.pth"),
    description="Unified Residual Temporal Conv1D + 2-Layer Bidirectional LSTM with Attention/Max Pool merging 49 conversational phrases, namaste, pronouns (I, You), and resting hand detection (no_sign).",
    factory=lambda: AmritaPhraseClassifier(Path("models/weights/isl_dynamic_master_bilstm.pth")),
    version="2.1.0",
    metrics={"test_accuracy": 0.8558, "val_accuracy": 0.9135, "top3_accuracy": 0.9712, "top5_accuracy": 0.9904, "macro_f1": 0.8491},
)

ModelRegistry.register(
    model_id="amrita_isl_phrase_bilstm",
    name="SETU Dynamic Phrases & Conversational Signs (53 Classes)",
    model_type=ModelType.STREAMING_PHRASE,
    input_dim=316,
    num_classes=53,
    weights_path=Path("models/weights/amrita_isl_phrase_bilstm.pth"),
    description="[Duplicate Checkpoint of isl_dynamic_master_bilstm] Residual Temporal Conv1D + 2-Layer Bidirectional LSTM with Attention for 53 dynamic classes.",
    factory=lambda: AmritaPhraseClassifier(Path("models/weights/amrita_isl_phrase_bilstm.pth")),
    version="2.1.0",
    metrics={"test_accuracy": 0.8558, "val_accuracy": 0.9135, "top3_accuracy": 0.9712, "top5_accuracy": 0.9904, "macro_f1": 0.8491},
)

ModelRegistry.register(
    model_id="isl_dynamic_unified_287",
    name="SETU Unified 287-Class Dynamic ISL Model",
    model_type=ModelType.STREAMING_PHRASE,
    input_dim=316,
    num_classes=287,
    weights_path=Path("models/weights/isl_dynamic_master_bilstm.pth"),
    description="Unified 287-class dynamic ISL model consolidating Amrita conversational phrases and AI4Bharat INCLUDE dictionary with 29 duplicate signs deduplicated and resting hand rejection.",
    factory=lambda: UnifiedDynamicAdapter.get_instance(),
    version="1.0.0",
    metrics={"vocabulary_size": 287, "deduplicated_overlapping_signs": 29},
)

ModelRegistry.register(
    model_id="dynamic_unified",
    name="SETU Unified 287-Class Dynamic ISL Model",
    model_type=ModelType.STREAMING_PHRASE,
    input_dim=316,
    num_classes=287,
    weights_path=Path("models/weights/isl_dynamic_master_bilstm.pth"),
    description="Unified 287-class dynamic ISL model consolidating Amrita conversational phrases and AI4Bharat INCLUDE dictionary with 29 duplicate signs deduplicated and resting hand rejection.",
    factory=lambda: UnifiedDynamicAdapter.get_instance(),
    version="1.0.0",
    metrics={"vocabulary_size": 287, "deduplicated_overlapping_signs": 29},
)

ModelRegistry.register(
    model_id="setu_unified_master",
    name="SETU Consolidated Unified Static + Dynamic ISL Master",
    model_type=ModelType.STREAMING_UNIFIED,
    input_dim=316,
    num_classes=323,
    weights_path=Path("models/weights/setu_unified_master.pth"),
    description=(
        "Losslessly merged unified checkpoint bundling static A-Z/0-9 MoE and "
        "287-class Amrita+INCLUDE dynamic BiLSTM/CNN weights in a single model "
        "without altering standalone weights."
    ),
    factory=lambda: UnifiedMasterClassifier(Path("models/weights/setu_unified_master.pth")),
    version="1.0.0",
    metrics={"static_classes": 36, "dynamic_classes": 287, "total_classes": 323},
)

ModelRegistry.register(
    model_id="setu_graph_static_36class",
    name="SETU-Graph v3 Spatial GCN + SO(3) Static/Numeral Disambiguator (36 Classes)",
    model_type=ModelType.STREAMING_ALPHABET,
    input_dim=648,
    num_classes=36,
    weights_path=Path("models/weights/setu_graph_static_36class.pth"),
    description="Multi-partition Spatial GCN over 48 hand+torso nodes + camera-space SO(3) palm basis and twin margin loss separating A-Z and 0-9 without pre-rotation distortion.",
    factory=lambda: GraphV3StaticAdapter(Path("models/weights/setu_graph_static_36class.pth")),
    version="3.0.0",
    metrics={"combined_unrotated_test_accuracy": 0.9228, "realsign_test_accuracy": 0.9430, "static_unrotated_accuracy": 0.9013, "legacy_numerals_test_accuracy": 0.9408, "setu_custom_v3_accuracy": 0.6286},
)

ModelRegistry.register(
    model_id="setu_unified_conformer_ctc",
    name="SETU Causal SlowFast Conformer-CTC (A-Z, 0-9, All Dynamic Words)",
    model_type=ModelType.STREAMING_UNIFIED,
    input_dim=648,
    num_classes=91,
    weights_path=Path("models/weights/setu_unified_conformer_ctc.pth"),
    description="Causal SlowFast Graph Conformer-CTC with boundary state supervision and un-suppressed dynamic vocabulary over continuous Graph v3 streams.",
    factory=lambda: GraphV3StreamAdapter(Path("models/weights/setu_unified_conformer_ctc.pth")),
    version="3.0.0",
    metrics={"isolated_dynamic_accuracy": 0.9677, "restored_colliding_accuracy": 0.9474, "mixed_stream_beam_ter": 0.2167, "mixed_stream_greedy_ter": 0.2708, "real_fingerspelling_cer_beam": 0.2698, "clean_silence_rate": 1.0},
)

ModelRegistry.register(
    model_id="facial_expression_nmm",
    name="Facial Expression Meaning-Shift Multimodal (6-Class)",
    model_type=ModelType.VISION_TRACKER,
    input_dim=84,
    num_classes=6,
    weights_path=Path("models/weights/facial_expression_mlp.pth"),
    description="Multimodal fusion combining ViT-distilled EfficientNet-B0 (160x160 RGB face crop, 80.44% test / 82.07% RAF-DB / 79.48% AffectNet) and 84-D ARKit blendshape + FACS geometric ResMLP with neutral baseline calibration.",
    factory=lambda: FacialExpressionClassifier(Path("models/weights/facial_expression_mlp.pth")),
    version="2.0.0",
    metrics={"test_accuracy": 0.8044, "macro_f1": 0.7714, "rafdb_test_accuracy": 0.8207, "affectnet_val_accuracy": 0.7948, "multimodal_fusion_600_accuracy": 0.8367, "mlp_84d_test_accuracy": 0.6190},
)

__all__ = [
    "ModelType",
    "ModelMetadata",
    "ModelRegistry",
]
