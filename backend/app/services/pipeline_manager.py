"""
SETU — Backend Pipeline Manager & ML Lifecycle Orchestrator
===========================================================

Coordinates loading, GPU/CPU initialization, warmup, and clean shutdown for all ML
models, MediaPipe landmarkers, unified dynamic adapters, and optional NLP/vision modules.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from backend.app.services.nlp.multimodal_fuser import MultimodalFuser
from backend.app.services.nlp.neural_translator import NeuralGlossTranslator, neural_translator
from backend.app.services.nlp.predictive import PredictiveTextEngine
from backend.app.services.vision import HandLandmarkerWrapper, HolisticLandmarkerWrapper
from backend.app.services.vision.landmarks import FaceExpressionTracker
from backend.app.services.vision.enhancer import AdaptiveLowLightEnhancer
from backend.app.services.vision.object_detector import COCOObjectDetector
from config.settings import get_env_int
from models.adapters.dynamic_unified import UnifiedDynamicAdapter
from models.adapters.facial_nmm import FacialExpressionClassifier
from models.adapters.graph_v3_runtime import (
    GraphV3CustomSignMatcher,
    GraphV3StaticAdapter,
    GraphV3StreamAdapter,
)
from models.adapters.include import INCLUDEInferenceService, StreamingIncludeAdapter
from models.adapters.mvp import ISLMvpClassifier
from models.adapters.realsign import RealSignClassifier
from models.adapters.unified_master import UnifiedMasterClassifier
from models.adapters.unified_static_moe import UnifiedStaticMoEClassifier
from models.adapters.sequence_lstm import ISLSequenceLSTMClassifier
from models.registry import ModelRegistry
from training.feature_extractor import FeatureExtractor158

logger = logging.getLogger("setu.backend.pipeline")


class PipelineManager:
    """Singleton manager coordinating ML model lifecycles across HTTP and WebSocket routes."""

    def __init__(self) -> None:
        # Core classifiers
        self.classifier: Optional[ISLMvpClassifier] = None
        self.realsign_classifier: Optional[RealSignClassifier] = None
        self.static_unified_classifier: Optional[Any] = None
        self.unified_master: Optional[UnifiedMasterClassifier] = None
        self.numerals_classifier: Optional[Any] = None
        self.sequence_lstm_classifier: Optional[ISLSequenceLSTMClassifier] = None
        self.include_service: Optional[INCLUDEInferenceService] = None
        self.streaming_include: Optional[StreamingIncludeAdapter] = None
        self.unified_dynamic: Optional[UnifiedDynamicAdapter] = None
        self.graph_static_adapter: Optional[GraphV3StaticAdapter] = None
        self.graph_stream_adapter: Optional[GraphV3StreamAdapter] = None
        self.graph_custom_matcher: Optional[GraphV3CustomSignMatcher] = None
        self.facial_classifier: Optional[FacialExpressionClassifier] = None

        # Vision detectors & feature extraction
        self.landmarker: Optional[HolisticLandmarkerWrapper] = None
        self.hand_landmarker: Optional[HandLandmarkerWrapper] = None
        self.face_landmarker: Optional[FaceExpressionTracker] = None
        self.extractor: Optional[FeatureExtractor158] = None
        self.object_detector: Optional[COCOObjectDetector] = None
        self.enhancer: Optional[AdaptiveLowLightEnhancer] = None

        # NLP linguistic post-processing
        self.fuser: Optional[MultimodalFuser] = None
        self.predictive: Optional[PredictiveTextEngine] = None
        self.neural_translator: Optional[NeuralGlossTranslator] = None

        # Canonical weights/task paths
        self.model_path = Path("models/weights/isl_mvp_model.npz")
        multisigner_path = Path("models/weights/realsign_multisigner_mlp.pth")
        self.realsign_model_path = (
            multisigner_path if multisigner_path.exists() else Path("models/weights/realsign_26class_mlp.pth")
        )
        self.static_unified_moe_path = Path("models/weights/setu_unified_static_moe_mlp.pth")
        self.static_unified_model_path = Path("models/weights/realsign_static_36class_mlp.pth")
        self.unified_master_path = Path("models/weights/setu_unified_master.pth")
        self.graph_static_path = Path("models/weights/setu_graph_static_36class.pth")
        self.conformer_ctc_path = Path("models/weights/setu_unified_conformer_ctc.pth")
        self.sequence_lstm_model_path = Path("models/weights/isl_sequence_lstm.pth")
        self.task_path = Path("models/tasks/holistic_landmarker.task")
        self.hand_task_path = Path("models/tasks/hand_landmarker.task")
        self.face_task_path = Path("models/tasks/face_landmarker.task")
        self.facial_model_path = Path("models/weights/facial_expression_mlp.pth")
        self.is_ready = False

    def ensure_face_landmarker(self) -> Optional[FaceExpressionTracker]:
        """Lazy-load MediaPipe FaceLandmarker with blendshapes for facial meaning recognition."""
        if self.face_landmarker is not None:
            return self.face_landmarker
        if not self.face_task_path.exists():
            return None
        try:
            tracker = FaceExpressionTracker(self.face_task_path)
            tracker.initialize()
            self.face_landmarker = tracker
            logger.info("MediaPipe FaceExpressionTracker loaded from %s", self.face_task_path)
        except Exception as e:
            logger.warning("Could not initialize FaceExpressionTracker: %s", e)
        return self.face_landmarker

    def ensure_object_detector(self) -> Optional[COCOObjectDetector]:
        """Lazy-load Show-and-Sign object detector on first demand."""
        if self.object_detector is not None:
            return self.object_detector
        try:
            detector = COCOObjectDetector()
            detector.warmup()
            self.object_detector = detector
            logger.info("COCO Object Detector lazy-loaded for Show-and-Sign interaction.")
        except Exception as e:
            logger.warning("Could not initialize COCO Object Detector: %s", e)
        return self.object_detector

    def ensure_neural_translator(self, async_load: bool = True) -> Optional[NeuralGlossTranslator]:
        """Lazy-load local Qwen2.5-0.5B gloss translator on demand."""
        if self.neural_translator is None:
            self.neural_translator = neural_translator
        if not self.neural_translator.is_loaded and not self.neural_translator.is_loading:
            self.neural_translator.load(async_load=async_load)
        return self.neural_translator

    def load(self) -> None:
        """Load core MediaPipe detectors and ISL classifiers into memory and run warmup."""
        if self.is_ready:
            return

        logger.info("Initializing SETU ML Pipeline...")
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model weights not found at {self.model_path.resolve()}")
        if not self.task_path.exists():
            raise FileNotFoundError(f"Task bundle not found at {self.task_path.resolve()}")

        # 1. Conversational ISL MVP & Holistic Landmarker
        self.classifier = ISLMvpClassifier(self.model_path)
        self.landmarker = HolisticLandmarkerWrapper(
            task_model_path=self.task_path,
            model_complexity=get_env_int("SETU_HOLISTIC_COMPLEXITY", 0),
        )
        self.landmarker.initialize()
        self.extractor = FeatureExtractor158()

        # 2. RealSign 26-Class Alphabet MLP
        if self.realsign_model_path.exists():
            try:
                self.realsign_classifier = RealSignClassifier(self.realsign_model_path)
                logger.info(
                    "RealSign 26-class PyTorch classifier loaded (%d classes: A-Z).",
                    self.realsign_classifier.num_classes,
                )
            except Exception as e:
                logger.warning("Could not pre-load RealSign classifier on startup: %s", e)
        else:
            logger.warning("RealSign weights not found at %s", self.realsign_model_path)

        # 2b. Unified 36-Class Static Classifier (Merged Mixture-of-Experts A–Z + 0–9, with flat 36-class fallback)
        if self.static_unified_moe_path.exists():
            try:
                self.static_unified_classifier = UnifiedStaticMoEClassifier(self.static_unified_moe_path)
                logger.info(
                    "Unified static MoE 36-class classifier loaded (%d classes: A–Z + 0–9).",
                    self.static_unified_classifier.num_classes,
                )
            except Exception as e:
                logger.warning("Could not load unified static MoE classifier: %s", e)
        if self.static_unified_classifier is None and self.static_unified_model_path.exists():
            try:
                self.static_unified_classifier = RealSignClassifier(self.static_unified_model_path)
                logger.info(
                    "Unified static 36-class fallback classifier loaded (%d classes: A–Z + 0–9).",
                    self.static_unified_classifier.num_classes,
                )
            except Exception as e:
                logger.warning("Could not load unified 36-class static classifier: %s", e)
        if self.static_unified_classifier is None:
            self.static_unified_classifier = self.realsign_classifier

        # 3. Lightweight Numerals (0-9) MLP via centralized registry
        try:
            self.numerals_classifier = ModelRegistry.get("isl_numerals")
        except Exception as e:
            logger.warning("Could not load isl_numerals on startup: %s", e)

        # 4. Dynamic ISL Sequence LSTM
        if self.sequence_lstm_model_path.exists():
            try:
                self.sequence_lstm_classifier = ISLSequenceLSTMClassifier(self.sequence_lstm_model_path)
                logger.info(
                    "Dynamic ISL Sequence LSTM classifier loaded on %s (%d classes).",
                    self.sequence_lstm_classifier.device,
                    self.sequence_lstm_classifier.num_classes,
                )
            except Exception as e:
                logger.warning("Could not pre-load ISL Sequence LSTM classifier on startup: %s", e)
        else:
            logger.warning("ISL Sequence LSTM weights not found at %s", self.sequence_lstm_model_path)

        # 5. Dedicated HandLandmarker
        if self.hand_task_path.exists():
            try:
                self.hand_landmarker = HandLandmarkerWrapper(task_model_path=self.hand_task_path)
                self.hand_landmarker.initialize()
                logger.info("MediaPipe HandLandmarker loaded for alphabet sign tracking.")
            except Exception as e:
                logger.warning("Could not pre-load HandLandmarker on startup: %s", e)

        # 6. AI4Bharat INCLUDE & Unified Dynamic 287-Class Adapter
        try:
            self.include_service = INCLUDEInferenceService.get_instance()
            self.include_service.load()
            self.streaming_include = StreamingIncludeAdapter(service=self.include_service)
            logger.info("AI4Bharat INCLUDE service & streaming adapter loaded (%d classes).", len(self.include_service.label_map))
        except Exception as e:
            logger.warning("Could not pre-load INCLUDE model on startup: %s", e)

        try:
            self.unified_dynamic = UnifiedDynamicAdapter.get_instance()
        except Exception as e:
            logger.warning("Could not initialize UnifiedDynamicAdapter on startup: %s", e)

        if self.unified_master_path.exists():
            try:
                self.unified_master = ModelRegistry.get("setu_unified_master")
                if self.unified_master is not None:
                    logger.info(
                        "UnifiedMasterClassifier loaded from %s",
                        self.unified_master_path,
                    )
            except Exception as e:
                logger.warning("Could not load UnifiedMasterClassifier on startup: %s", e)

        if self.graph_static_path.exists():
            try:
                self.graph_static_adapter = GraphV3StaticAdapter(self.graph_static_path)
            except Exception as e:
                logger.warning("Could not load GraphV3StaticAdapter on startup: %s", e)

        if self.conformer_ctc_path.exists():
            try:
                self.graph_stream_adapter = GraphV3StreamAdapter(self.conformer_ctc_path)
                self.graph_custom_matcher = GraphV3CustomSignMatcher(stream_adapter=self.graph_stream_adapter)
            except Exception as e:
                logger.warning("Could not load GraphV3StreamAdapter on startup: %s", e)

        # 7. Facial Expression Meaning-Shift Model & FaceLandmarker (ARKit blendshapes)
        try:
            facial_device = "cuda" if torch.cuda.is_available() else "cpu"
            self.facial_classifier = FacialExpressionClassifier(
                model_path=self.facial_model_path,
                device=facial_device,
            )
        except Exception as e:
            logger.warning("Could not load FacialExpressionClassifier on startup: %s", e)
        if self.face_task_path.exists():
            self.ensure_face_landmarker()

        # 8. Enhancer, NLP Helpers, and Lazy Heavy Models (Qwen 0.5B & Object Detector)
        self.enhancer = AdaptiveLowLightEnhancer()
        self.fuser = MultimodalFuser()
        self.predictive = PredictiveTextEngine()
        self.neural_translator = neural_translator

        if os.getenv("SETU_EAGER_LOAD_QWEN", "1").strip().lower() in ("1", "true", "yes"):
            logger.info("Loading Qwen2.5-0.5B as main NLP gloss & translation engine (async)...")
            self.neural_translator.load(async_load=True)
        else:
            logger.info("Deferred Qwen2.5-0.5B loading until requested (SETU_EAGER_LOAD_QWEN=0).")

        if os.getenv("SETU_EAGER_LOAD_DETECTOR", "0").strip().lower() in ("1", "true", "yes"):
            self.ensure_object_detector()
        else:
            logger.info("Deferred COCO Object Detector loading until Show-and-Sign is enabled.")

        # 8. Hardware memory warmup
        self.warmup_models()

        self.is_ready = True
        logger.info("SETU ML Pipeline loaded successfully. Supported ISL phrases: %s", self.classifier.class_names)

    def warmup_models(self) -> None:
        """Execute dummy forward passes to pre-allocate CUDA/CPU caches for active core models."""
        if self.unified_master is None and self.realsign_classifier is not None:
            try:
                in_dim = getattr(self.realsign_classifier, "input_dim", 126)
                dummy = np.ones(in_dim, dtype=np.float32) * 0.05
                self.realsign_classifier.predict(dummy, confidence_threshold=0.0, apply_smoothing=False)
                logger.info("RealSign 26-class PyTorch model warmed up successfully.")
            except Exception as e:
                logger.warning("RealSign warmup encountered error: %s", e)

        if self.unified_master is None and self.static_unified_classifier is not None and self.static_unified_classifier is not self.realsign_classifier:
            try:
                dummy_u = np.ones(getattr(self.static_unified_classifier, "input_dim", 126), dtype=np.float32) * 0.05
                self.static_unified_classifier.predict(dummy_u, confidence_threshold=0.0, apply_smoothing=False)
                logger.info("Unified Static MoE PyTorch model warmed up successfully.")
            except Exception as e:
                logger.warning("Unified Static MoE warmup encountered error: %s", e)

        if self.unified_master is None and self.unified_dynamic is not None:
            try:
                dummy_amr = np.full((20, 316), 0.05, dtype=np.float32)
                dummy_inc = np.full((20, 134), 0.05, dtype=np.float32)
                self.unified_dynamic.predict(dummy_amr, dummy_inc, 0.45)
                logger.info("UnifiedDynamicAdapter PyTorch/CUDA models warmed up successfully.")
            except Exception as e:
                logger.warning("UnifiedDynamicAdapter warmup encountered error: %s", e)

        if self.unified_master is not None:
            try:
                dummy_static = np.full((126,), 0.05, dtype=np.float32)
                self.unified_master.predict_static(dummy_static, confidence_threshold=0.45)
                if self.graph_stream_adapter is None:
                    dummy_amr = np.full((20, 316), 0.05, dtype=np.float32)
                    dummy_inc = np.full((20, 134), 0.05, dtype=np.float32)
                    self.unified_master.predict_dynamic(dummy_amr, dummy_inc, 0.45)
                logger.info("UnifiedMasterClassifier static MLP warmed up successfully.")
            except Exception as e:
                logger.warning("UnifiedMasterClassifier warmup encountered error: %s", e)

        if os.getenv("SETU_USE_GRAPH_STATIC", "0").strip().lower() in ("1", "true", "yes") and self.graph_static_adapter is not None:
            try:
                self.graph_static_adapter.warmup()
                logger.info("GraphV3StaticAdapter warmed up successfully.")
            except Exception as e:
                logger.warning("GraphV3StaticAdapter warmup encountered error: %s", e)

        if self.graph_stream_adapter is not None:
            try:
                dummy_gv3 = np.zeros((10, 648), dtype=np.float32)
                self.graph_stream_adapter.encode_sequence(dummy_gv3)
                logger.info("GraphV3StreamAdapter Conformer-CTC warmed up successfully.")
            except Exception as e:
                logger.warning("GraphV3StreamAdapter warmup encountered error: %s", e)

        if self.facial_classifier is not None:
            try:
                warm_size = int(
                    getattr(self.facial_classifier, "vit_img_size", 224)
                    if getattr(self.facial_classifier, "vit_is_loaded", False)
                    else getattr(self.facial_classifier, "vision_img_size", 160)
                )
                dummy_face = np.zeros((warm_size, warm_size, 3), dtype=np.uint8)
                dummy_vec = np.zeros(84, dtype=np.float32)
                self.facial_classifier.predict_multimodal(dummy_vec, face_bgr=dummy_face)
                logger.info("FacialExpressionClassifier warmed up successfully on %s.", self.facial_classifier.device)
            except Exception as e:
                logger.warning("FacialExpressionClassifier warmup encountered error: %s", e)

        if self.enhancer is not None:
            try:
                self.enhancer.process(np.zeros((120, 160, 3), dtype=np.uint8))
            except Exception:
                pass

    def reload_realsign(self, weights_path: Optional[str] = None) -> bool:
        """Hot-swap RealSign classifier weights in-memory without restarting server."""
        try:
            path = weights_path or "models/weights/realsign_26class_mlp.pth"
            self.realsign_classifier = RealSignClassifier(weights_path=path)
            self.warmup_models()
            logger.info("RealSign classifier hot-swapped successfully from %s", path)
            return True
        except Exception as e:
            logger.error("Failed to hot-swap RealSign classifier: %s", e)
            return False

    def close(self) -> None:
        """Release MediaPipe task contexts and classifier references cleanly."""
        for attr, name in (
            ("landmarker", "holistic landmarker"),
            ("hand_landmarker", "hand landmarker"),
            ("face_landmarker", "face expression landmarker"),
        ):
            comp = getattr(self, attr, None)
            if comp is not None:
                try:
                    comp.close()
                except Exception as e:
                    logger.warning("Error closing %s: %s", name, e)
        if self.streaming_include is not None:
            self.streaming_include.reset()

        self.landmarker = None
        self.hand_landmarker = None
        self.face_landmarker = None
        self.classifier = None
        self.facial_classifier = None
        self.realsign_classifier = None
        self.static_unified_classifier = None
        self.unified_master = None
        self.numerals_classifier = None
        self.sequence_lstm_classifier = None
        self.extractor = None
        self.include_service = None
        self.streaming_include = None
        self.unified_dynamic = None
        self.graph_static_adapter = None
        self.graph_stream_adapter = None
        self.graph_custom_matcher = None
        self.object_detector = None
        self.is_ready = False
        logger.info("SETU ML Pipeline shutdown completed.")


pipeline = PipelineManager()
