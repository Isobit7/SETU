"""SETU — Facial Expression Meaning-Shift Adapter & Temporal Classifier.

Consumes mirror-, roll-, and scale-invariant 84-D facial vectors (52 symmetrized
MediaPipe ARKit blendshapes + 32 FACS geometric ratios) and predicts one of 6
high-precision meaning-shift intents:
  0: neutral           -> Literal declarative sentence
  1: question_surprise -> Polar question inversion / surprise
  2: happy_polite      -> Polite warm request modifier
  3: angry_negation    -> Firm negation / prohibition
  4: distress_pain     -> Urgent / medical severity escalation
  5: sad_unwell        -> Apology / unwell / concern framing

Supports:
  - Optional resting neutral baseline subtraction anchored to population neutral mean
  - Temporal sliding-window EMA smoothing & sticky sign-window peak locking
  - Both PyTorch (.pth) runtime inference and ONNX export (for browser Edge WASM)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import logging
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from training.features.facial_geometry import (
    BLENDSHAPE_DIM,
    FACIAL_FEATURE_DIM,
    FACIAL_INTENT_CLASSES,
    extract_facial_84d,
)

logger = logging.getLogger("setu.models.facial_nmm")

DEFAULT_FACIAL_NMM_MODEL_PATH = Path("models/weights/facial_expression_mlp.pth")
DEFAULT_FACIAL_VISION_MODEL_PATH = Path("models/weights/facial_expression_vision.pth")
DEFAULT_FACIAL_VIT_MODEL_ID = "mo-thecreator/vit-Facial-Expression-Recognition"
FACIAL_VISION_IMG_SIZE = 192
FACIAL_VIT_IMG_SIZE = 224

_HF_EMOTION_TO_INTENT: Dict[str, str] = {
    "neutral": "neutral",
    "surprise": "question_surprise",
    "happy": "happy_polite",
    "anger": "angry_negation",
    "angry": "angry_negation",
    "disgust": "angry_negation",
    "fear": "distress_pain",
    "sad": "sad_unwell",
}


def crop_face_from_landmarks(
    frame_bgr: Optional[np.ndarray],
    face_landmarks: Optional[Any],
    img_size: int = FACIAL_VISION_IMG_SIZE,
    margin: float = 0.16,
    top_shift: float = 0.04,
) -> Optional[np.ndarray]:
    """Crops a forehead-padded square face region around MediaPipe face landmarks."""
    if frame_bgr is None or face_landmarks is None or getattr(frame_bgr, "size", 0) == 0:
        return None
    h_img, w_img = frame_bgr.shape[:2]
    if h_img < 16 or w_img < 16:
        return None

    xs: List[float] = []
    ys: List[float] = []
    for lm in face_landmarks:
        if hasattr(lm, "x") and hasattr(lm, "y"):
            xs.append(float(lm.x))
            ys.append(float(lm.y))
        elif isinstance(lm, dict) and "x" in lm and "y" in lm:
            xs.append(float(lm["x"]))
            ys.append(float(lm["y"]))
        elif isinstance(lm, (list, tuple, np.ndarray)) and len(lm) >= 2:
            xs.append(float(lm[0]))
            ys.append(float(lm[1]))

    if len(xs) < 16:
        return None

    min_x = float(np.clip(min(xs), 0.0, 1.0)) * w_img
    max_x = float(np.clip(max(xs), 0.0, 1.0)) * w_img
    min_y = float(np.clip(min(ys), 0.0, 1.0)) * h_img
    max_y = float(np.clip(max(ys), 0.0, 1.0)) * h_img

    box_w = max_x - min_x
    box_h = max_y - min_y
    if box_w < 12.0 or box_h < 12.0:
        return None

    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y) - float(top_shift) * box_h
    half_side = 0.5 * max(box_w, box_h) * (1.0 + margin)
    x1 = max(0, int(round(cx - half_side)))
    y1 = max(0, int(round(cy - half_side)))
    x2 = min(w_img, int(round(cx + half_side)))
    y2 = min(h_img, int(round(cy + half_side)))
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.shape[0] < 16 or crop.shape[1] < 16:
        return None
    import cv2

    # Similarity roll-alignment using eye corners (landmarks 33/133 and 362/263) on full 468+ MediaPipe meshes
    if len(xs) >= 380:
        lx = 0.5 * (xs[33] + xs[133]) * w_img - x1
        ly = 0.5 * (ys[33] + ys[133]) * h_img - y1
        rx = 0.5 * (xs[362] + xs[263]) * w_img - x1
        ry = 0.5 * (ys[362] + ys[263]) * h_img - y1
        dx, dy = rx - lx, ry - ly
        if (dx * dx + dy * dy) > 16.0:
            angle_deg = float(np.degrees(np.arctan2(dy, dx)))
            if abs(angle_deg) > 1.5 and abs(angle_deg) < 42.0:
                ch, cw = crop.shape[:2]
                mat = cv2.getRotationMatrix2D((cw * 0.5, ch * 0.5), angle_deg, 1.0)
                crop = cv2.warpAffine(crop, mat, (cw, ch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    interp = cv2.INTER_AREA if (crop.shape[0] > img_size or crop.shape[1] > img_size) else cv2.INTER_LINEAR
    return cv2.resize(crop, (img_size, img_size), interpolation=interp)


class FacialVisionNet(nn.Module):
    """EfficientNet-B0 with embedded ImageNet normalization for 6-class facial NMM recognition."""

    def __init__(self, num_classes: int = 6, pretrained: bool = False, dropout: float = 0.25) -> None:
        super().__init__()
        import torchvision.models as tv_models

        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("rgb_inv_std", torch.tensor([1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225]).view(1, 3, 1, 1))
        weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = tv_models.efficientnet_b0(weights=weights)
        in_features = backbone.classifier[1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, num_classes),
        )
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.rgb_mean) * self.rgb_inv_std
        return self.backbone(x)


class FacialJointFusionNet(nn.Module):
    """Gated multimodal fusion combining HSEmotion EfficientNet-B2 + neutral-calibrated 84-D ARKit/FACS features."""

    def __init__(
        self,
        num_classes: int = 6,
        dropout: float = 0.28,
        vec_dim: int = FACIAL_FEATURE_DIM,
        hsemotion_weights_path: Optional[Path] = None,
    ) -> None:
        super().__init__()
        import timm

        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("rgb_inv_std", torch.tensor([1.0 / 0.229, 1.0 / 0.224, 1.0 / 0.225]).view(1, 3, 1, 1))
        self.register_buffer("vec_mean", torch.zeros(vec_dim, dtype=torch.float32))
        self.register_buffer("vec_inv_std", torch.ones(vec_dim, dtype=torch.float32))

        backbone = timm.create_model(
            "tf_efficientnet_b2.ns_jft_in1k",
            pretrained=False,
            num_classes=8,
            global_pool="max",
        )
        if hsemotion_weights_path is not None and Path(hsemotion_weights_path).exists():
            src_m = torch.load(str(hsemotion_weights_path), map_location="cpu", weights_only=False)
            sd = src_m.state_dict() if hasattr(src_m, "state_dict") else src_m
            backbone.load_state_dict(sd, strict=True)
        feat_dim = int(backbone.classifier.in_features)
        backbone.classifier = nn.Identity()
        self.backbone = backbone

        self.vis_proj = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.geo_enc = nn.Sequential(
            nn.Linear(vec_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(min(dropout, 0.22)),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.cross_gate = nn.Sequential(
            nn.Linear(256 + 128, 128),
            nn.Sigmoid(),
        )
        self.fusion_head = nn.Sequential(
            nn.Linear(256 + 128, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def set_vec_normalization(self, mean: np.ndarray, std: np.ndarray) -> None:
        inv = 1.0 / np.maximum(np.asarray(std, dtype=np.float32), 1e-4)
        self.vec_mean.copy_(torch.from_numpy(np.asarray(mean, dtype=np.float32)))
        self.vec_inv_std.copy_(torch.from_numpy(inv))

    def forward(self, rgb_face: torch.Tensor, vec_84d: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = (rgb_face - self.rgb_mean) * self.rgb_inv_std
        vis_feat = self.vis_proj(self.backbone(x))
        if vec_84d is None:
            vec_84d = torch.zeros(rgb_face.shape[0], self.vec_mean.shape[0], dtype=rgb_face.dtype, device=rgb_face.device)
        has_vec = (vec_84d[:, -1:] >= 0.5).to(vis_feat.dtype)
        z_vec = ((vec_84d - self.vec_mean) * self.vec_inv_std) * has_vec
        geo_feat = self.geo_enc(z_vec) * has_vec
        gate = self.cross_gate(torch.cat([vis_feat, geo_feat], dim=-1))
        fused = torch.cat([vis_feat, geo_feat * gate], dim=-1)
        return self.fusion_head(fused)

# Blendshape indices (note L/R pairs already store mean(L,R) at L and |L-R| at R)
_IDX_BROW_DOWN = 1       # browDownLeft slot = mean(L, R)
_IDX_BROW_INNER_UP = 3   # browInnerUp
_IDX_BROW_OUTER_UP = 4   # browOuterUpLeft slot = mean(L, R)
_IDX_EYE_WIDE = 21       # eyeWideLeft slot = mean(L, R)
_IDX_JAW_OPEN = 25       # jawOpen
_IDX_MOUTH_FROWN = 30    # mouthFrownLeft slot = mean(L, R)
_IDX_MOUTH_SMILE = 44    # mouthSmileLeft slot = mean(L, R)
_IDX_NOSE_SNEER = 50     # noseSneerLeft slot = mean(L, R)


FACIAL_INTENT_MEANINGS: Dict[str, str] = {
    "neutral": "Literal statement",
    "question_surprise": "Question / Surprise",
    "happy_polite": "Polite request / Warmth",
    "angry_negation": "Stern / Firm tone",
    "distress_pain": "Urgent / Distress",
    "sad_unwell": "Sad / Gentle tone",
}


@dataclass(frozen=True)
class FacialExpressionPrediction:
    """Discrete 6-class facial meaning prediction."""

    intent: str
    confidence: float
    probabilities: Dict[str, float]
    explanation: str
    raw_class_idx: int
    is_meaningful: bool

    @property
    def label(self) -> str:
        return self.intent


class ResidualMLPBlock(nn.Module):
    """Residual BatchNorm-SiLU feed-forward block for geometric + blendshape vectors."""

    def __init__(self, dim: int, dropout: float = 0.28) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class FacialExpressionMLP(nn.Module):
    """Standardized 2-block residual MLP mapping raw 84-D facial vectors -> 6 intents."""

    def __init__(
        self,
        input_dim: int = FACIAL_FEATURE_DIM,
        hidden1: int = 320,
        hidden2: int = 128,
        num_classes: int = len(FACIAL_INTENT_CLASSES),
        dropout: float = 0.28,
    ) -> None:
        super().__init__()
        self.register_buffer("x_mean", torch.zeros(input_dim, dtype=torch.float32))
        self.register_buffer("x_inv_std", torch.ones(input_dim, dtype=torch.float32))
        self.stem = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.BatchNorm1d(hidden1),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.res1 = ResidualMLPBlock(hidden1, dropout=dropout)
        self.res2 = ResidualMLPBlock(hidden1, dropout=dropout)
        self.head = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden1, hidden2),
            nn.BatchNorm1d(hidden2),
            nn.SiLU(),
            nn.Dropout(min(dropout * 0.6, 0.20)),
            nn.Linear(hidden2, num_classes),
        )

    def set_normalization(self, mean: np.ndarray, std: np.ndarray) -> None:
        inv = 1.0 / np.maximum(np.asarray(std, dtype=np.float32), 1e-4)
        self.x_mean.copy_(torch.from_numpy(np.asarray(mean, dtype=np.float32)))
        self.x_inv_std.copy_(torch.from_numpy(inv))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = (x - self.x_mean) * self.x_inv_std
        h = self.res2(self.res1(self.stem(z)))
        return self.head(h)


def describe_facial_cues(vec_84d: np.ndarray, intent: str) -> str:
    """Generates a concise human-readable facial cue explanation for UI pills."""
    v = np.asarray(vec_84d, dtype=np.float32).reshape(-1)
    if len(v) < BLENDSHAPE_DIM:
        return FACIAL_INTENT_MEANINGS.get(intent, "Neutral expression")

    brow_up = max(float(v[_IDX_BROW_INNER_UP]), float(v[_IDX_BROW_OUTER_UP]))
    brow_dn = float(v[_IDX_BROW_DOWN])
    eye_wide = float(v[_IDX_EYE_WIDE])
    smile = float(v[_IDX_MOUTH_SMILE])
    frown = float(v[_IDX_MOUTH_FROWN])
    jaw = float(v[_IDX_JAW_OPEN])
    sneer = float(v[_IDX_NOSE_SNEER])

    if intent == "question_surprise":
        if brow_up >= 0.20 and eye_wide >= 0.06:
            return "Raised eyebrows + widened eyes -> Question/Surprise"
        if brow_up >= 0.18:
            return "Raised eyebrows -> Question intonation"
        return "Surprised facial framing -> Question"
    if intent == "happy_polite":
        if smile >= 0.25:
            return "Warm smile & cheek lift -> Polite framing"
        return "Soft pleasant expression -> Polite request"
    if intent == "angry_negation":
        if brow_dn >= 0.20 or sneer >= 0.10:
            return "Furrowed brows / tense nose -> Firm negation"
        return "Stern brows -> Negation / prohibition"
    if intent == "distress_pain":
        if jaw >= 0.14 or eye_wide >= 0.08:
            return "Wide tense gaze + open jaw -> Urgent distress"
        return "Tense distress expression -> High urgency"
    if intent == "sad_unwell":
        if frown >= 0.04 or brow_up >= 0.14:
            return "Downturned mouth / inner brow -> Apology or unwell"
        return "Subdued downturned expression -> Unwell / concern"
    return "Resting neutral face -> Literal translation"


class FacialExpressionClassifier:
    """PyTorch runtime adapter with optional resting neutral calibration & EMA smoothing."""

    def __init__(
        self,
        model_path: Path = DEFAULT_FACIAL_NMM_MODEL_PATH,
        device: str = "cpu",
        calib_alpha: float = 0.65,
        vision_model_path: Optional[Path] = DEFAULT_FACIAL_VISION_MODEL_PATH,
        vision_weight: float = 0.88,
        vit_model_id: Optional[str] = DEFAULT_FACIAL_VIT_MODEL_ID,
        vit_weight: float = 0.65,
    ) -> None:
        self.model_path = Path(model_path)
        self.vision_model_path = Path(vision_model_path) if vision_model_path is not None else None
        self.device = torch.device(device)
        self.calib_alpha = float(calib_alpha)
        self.vision_weight = float(np.clip(vision_weight, 0.0, 1.0))
        self.vit_model_id = vit_model_id if self.vision_model_path is not None else None
        self.vit_weight = float(np.clip(vit_weight, 0.0, 1.0))
        self.classes: List[str] = list(FACIAL_INTENT_CLASSES)
        self.population_neutral_mean: Optional[np.ndarray] = None
        self.model: Optional[FacialExpressionMLP] = None
        self.vision_model: Optional[nn.Module] = None
        self._vision_ort_session: Optional[Any] = None
        self._vision_ort_input_name: Optional[str] = None
        self._vision_ort_vec_input_name: Optional[str] = None
        self._vision_is_joint: bool = False
        self.vit_model: Optional[Any] = None
        self._vit_class_map: Dict[int, int] = {}
        self._vit_dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.vision_img_size: int = FACIAL_VISION_IMG_SIZE
        self.vit_img_size: int = FACIAL_VIT_IMG_SIZE
        self.is_loaded = False
        self.vision_is_loaded = False
        self.vit_is_loaded = False
        self._load_model()
        self._load_vision_model()
        self._load_vit_model()

    def _load_vit_model(self) -> None:
        if not self.vit_model_id:
            return
        try:
            from transformers import AutoModelForImageClassification

            mdl = AutoModelForImageClassification.from_pretrained(
                self.vit_model_id,
                local_files_only=True,
                torch_dtype=torch.float32,
                low_cpu_mem_usage=False,
            )
            mdl = mdl.to(device=self.device, dtype=self._vit_dtype).eval()
            class_map: Dict[int, int] = {}
            id2lbl = getattr(mdl.config, "id2label", {}) or {}
            for k, raw_lbl in id2lbl.items():
                mapped = _HF_EMOTION_TO_INTENT.get(str(raw_lbl).strip().lower())
                if mapped in self.classes:
                    class_map[int(k)] = self.classes.index(mapped)
            if not class_map:
                return
            self.vit_model = mdl
            self._vit_class_map = class_map
            self.vit_img_size = int(getattr(mdl.config, "image_size", FACIAL_VIT_IMG_SIZE) or FACIAL_VIT_IMG_SIZE)
            self.vit_is_loaded = True
            logger.info(
                "Loaded pretrained ViT FER backbone %s on %s (%s, img=%d)",
                self.vit_model_id,
                self.device,
                self._vit_dtype,
                self.vit_img_size,
            )
        except Exception as exc:
            logger.debug("Pretrained ViT FER backbone %s not cached/loaded (%s)", self.vit_model_id, exc)
            self.vit_model = None
            self.vit_is_loaded = False

    def _load_vision_model(self) -> None:
        if self.vision_model_path is None:
            return
        onnx_path = self.vision_model_path.with_suffix(".onnx")
        if onnx_path.exists():
            try:
                import onnxruntime as ort

                sess_opts = ort.SessionOptions()
                sess_opts.intra_op_num_threads = 2
                sess = ort.InferenceSession(
                    str(onnx_path),
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
                self._vision_ort_session = sess
                inputs_meta = sess.get_inputs()
                self._vision_ort_input_name = inputs_meta[0].name
                self._vision_ort_vec_input_name = inputs_meta[1].name if len(inputs_meta) >= 2 else None
                self._vision_is_joint = self._vision_ort_vec_input_name is not None
                inp_shape = inputs_meta[0].shape
                if len(inp_shape) >= 4 and isinstance(inp_shape[2], int):
                    self.vision_img_size = int(inp_shape[2])
                else:
                    self.vision_img_size = FACIAL_VISION_IMG_SIZE
                self.vision_is_loaded = True
                logger.info(
                    "Loaded FacialVisionONNX from %s (%d classes, img=%d, joint=%s)",
                    onnx_path,
                    len(self.classes),
                    self.vision_img_size,
                    self._vision_is_joint,
                )
                return
            except Exception as exc:
                logger.warning("Failed to load FacialVisionONNX (%s), falling back to PyTorch: %s", onnx_path, exc)
                self._vision_ort_session = None

        if not self.vision_model_path.exists():
            return
        try:
            ckpt = torch.load(str(self.vision_model_path), map_location=self.device, weights_only=False)
            arch = ckpt.get("architecture") or {}
            num_classes = int(ckpt.get("num_classes", len(self.classes)))
            dropout = float(arch.get("dropout", 0.25))
            self.vision_img_size = int(arch.get("img_size", FACIAL_VISION_IMG_SIZE))
            if arch.get("type") == "FacialJointFusionNet":
                net: nn.Module = FacialJointFusionNet(
                    num_classes=num_classes,
                    dropout=dropout,
                    vec_dim=int(arch.get("vec_dim", FACIAL_FEATURE_DIM)),
                ).to(self.device)
                self._vision_is_joint = True
            else:
                net = FacialVisionNet(num_classes=num_classes, pretrained=False, dropout=dropout).to(self.device)
                self._vision_is_joint = False
            net.load_state_dict(ckpt["model_state_dict"], strict=True)
            net.eval()
            self.vision_model = net
            self.vision_is_loaded = True
            logger.info(
                "Loaded %s from %s (%d classes, img=%d)",
                arch.get("type", "FacialVisionNet"),
                self.vision_model_path,
                num_classes,
                self.vision_img_size,
            )
        except Exception as exc:
            logger.warning("Failed to load FacialVisionNet (%s): %s", self.vision_model_path, exc)
            self.vision_model = None
            self.vision_is_loaded = False

    def _load_model(self) -> None:
        if not self.model_path.exists():
            logger.warning("Facial expression weights not found at %s (rule fallback active)", self.model_path)
            return
        try:
            ckpt = torch.load(str(self.model_path), map_location=self.device, weights_only=False)
            arch = ckpt.get("architecture", {}) if isinstance(ckpt, dict) else {}
            classes = list(ckpt.get("classes", FACIAL_INTENT_CLASSES)) if isinstance(ckpt, dict) else list(FACIAL_INTENT_CLASSES)
            model = FacialExpressionMLP(
                input_dim=int(arch.get("input_dim", FACIAL_FEATURE_DIM)),
                hidden1=int(arch.get("hidden1", 320)),
                hidden2=int(arch.get("hidden2", 128)),
                num_classes=len(classes),
                dropout=float(arch.get("dropout", 0.28)),
            ).to(self.device)
            state_dict = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
            model.load_state_dict(state_dict)
            model.eval()

            pop_mean = ckpt.get("population_neutral_mean") if isinstance(ckpt, dict) else None
            if pop_mean is not None:
                arr = np.asarray(pop_mean, dtype=np.float32).reshape(-1)
                if len(arr) == FACIAL_FEATURE_DIM:
                    self.population_neutral_mean = arr

            self.classes = classes
            self.model = model
            self.is_loaded = True
            logger.info("Loaded FacialExpressionMLP from %s (%d classes)", self.model_path, len(self.classes))
        except Exception as exc:
            logger.warning("Failed to load FacialExpressionMLP (%s): %s", self.model_path, exc)

    def apply_neutral_calibration(
        self,
        raw_84d: np.ndarray,
        baseline_84d: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Subtracts subject resting offset relative to population neutral mean."""
        vec = np.asarray(raw_84d, dtype=np.float32).reshape(-1).copy()
        if len(vec) != FACIAL_FEATURE_DIM or float(vec[FACIAL_FEATURE_DIM - 1]) < 0.5:
            return vec
        if baseline_84d is None or self.population_neutral_mean is None:
            return vec
        base = np.asarray(baseline_84d, dtype=np.float32).reshape(-1)
        if len(base) != FACIAL_FEATURE_DIM or float(base[FACIAL_FEATURE_DIM - 1]) < 0.5:
            return vec

        offset = (base[: FACIAL_FEATURE_DIM - 1] - self.population_neutral_mean[: FACIAL_FEATURE_DIM - 1])
        vec[: FACIAL_FEATURE_DIM - 1] -= self.calib_alpha * offset
        vec[:BLENDSHAPE_DIM] = np.clip(vec[:BLENDSHAPE_DIM], 0.0, 1.0)
        return vec

    @torch.no_grad()
    def predict_vector(
        self,
        vec_84d: np.ndarray,
        baseline_84d: Optional[np.ndarray] = None,
    ) -> FacialExpressionPrediction:
        """Classifies a single 84-D facial vector with optional baseline calibration."""
        v = self.apply_neutral_calibration(vec_84d, baseline_84d=baseline_84d)
        if float(v[FACIAL_FEATURE_DIM - 1]) < 0.5 and float(np.max(v[:BLENDSHAPE_DIM])) <= 1e-4:
            probs = {c: (1.0 if c == "neutral" else 0.0) for c in self.classes}
            return FacialExpressionPrediction(
                intent="neutral",
                confidence=1.0,
                probabilities=probs,
                explanation="No active face expression detected",
                raw_class_idx=0,
                is_meaningful=False,
            )

        if not self.is_loaded or self.model is None:
            return self._heuristic_fallback(v)

        tensor = torch.from_numpy(v.astype(np.float32)).unsqueeze(0).to(self.device)
        logits = self.model(tensor).squeeze(0)
        prob_arr = torch.softmax(logits, dim=-1).cpu().numpy()
        best_idx = int(np.argmax(prob_arr))
        intent = self.classes[best_idx]
        conf = float(prob_arr[best_idx])
        probs = {self.classes[i]: float(prob_arr[i]) for i in range(len(self.classes))}
        return FacialExpressionPrediction(
            intent=intent,
            confidence=conf,
            probabilities=probs,
            explanation=describe_facial_cues(v, intent),
            raw_class_idx=best_idx,
            is_meaningful=(intent != "neutral" and conf >= 0.52),
        )

    @torch.inference_mode()
    def _predict_vision_probs(
        self,
        face_bgr: np.ndarray,
        vec_84d: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """Runs vision/joint ONNX Runtime or PyTorch backbone on a BGR face crop and returns class probabilities."""
        if not self.vision_is_loaded or (self.vision_model is None and self._vision_ort_session is None):
            return None
        if face_bgr is None or getattr(face_bgr, "size", 0) == 0 or face_bgr.ndim != 3 or face_bgr.shape[2] < 3:
            return None
        vec_arr = (
            np.asarray(vec_84d, dtype=np.float32).reshape(1, FACIAL_FEATURE_DIM)
            if (vec_84d is not None and len(np.asarray(vec_84d).reshape(-1)) == FACIAL_FEATURE_DIM)
            else np.zeros((1, FACIAL_FEATURE_DIM), dtype=np.float32)
        )
        if self.vision_model is None and self._vision_ort_session is not None:
            import cv2

            crop = face_bgr[:, :, :3]
            if crop.shape[0] != self.vision_img_size or crop.shape[1] != self.vision_img_size:
                interp = cv2.INTER_AREA if (crop.shape[0] > self.vision_img_size or crop.shape[1] > self.vision_img_size) else cv2.INTER_LINEAR
                crop = cv2.resize(crop, (self.vision_img_size, self.vision_img_size), interpolation=interp)
            rgb = np.ascontiguousarray(crop[:, :, ::-1]).astype(np.float32) * (1.0 / 255.0)
            arr = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...], dtype=np.float32)
            feeds = {self._vision_ort_input_name: arr}
            if self._vision_ort_vec_input_name is not None:
                feeds[self._vision_ort_vec_input_name] = np.ascontiguousarray(vec_arr, dtype=np.float32)
            logits = self._vision_ort_session.run(None, feeds)[0][0]
            e = np.exp(logits - np.max(logits))
            return (e / np.sum(e)).astype(np.float32)
        rgb = np.ascontiguousarray(face_bgr[:, :, :3][:, :, ::-1]).astype(np.float32) * (1.0 / 255.0)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        if tensor.shape[2] != self.vision_img_size or tensor.shape[3] != self.vision_img_size:
            tensor = torch.nn.functional.interpolate(
                tensor,
                size=(self.vision_img_size, self.vision_img_size),
                mode="bilinear",
                align_corners=False,
            )
        if isinstance(self.vision_model, FacialJointFusionNet):
            vec_t = torch.from_numpy(vec_arr).to(self.device)
            logits = self.vision_model(tensor, vec_t).squeeze(0)
        else:
            logits = self.vision_model(tensor).squeeze(0)
        return torch.softmax(logits, dim=-1).cpu().numpy()

    @torch.inference_mode()
    def _predict_vit_probs(self, face_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Runs pretrained ViT FER backbone on a BGR face crop and maps to 6 SETU classes."""
        if not self.vit_is_loaded or self.vit_model is None or not self._vit_class_map:
            return None
        if face_bgr is None or getattr(face_bgr, "size", 0) == 0 or face_bgr.ndim != 3 or face_bgr.shape[2] < 3:
            return None
        import cv2

        rgb = np.ascontiguousarray(face_bgr[:, :, :3][:, :, ::-1])
        if rgb.shape[0] != self.vit_img_size or rgb.shape[1] != self.vit_img_size:
            interp = cv2.INTER_AREA if (rgb.shape[0] > self.vit_img_size or rgb.shape[1] > self.vit_img_size) else cv2.INTER_LINEAR
            rgb = np.ascontiguousarray(cv2.resize(rgb, (self.vit_img_size, self.vit_img_size), interpolation=interp))
        tensor = torch.from_numpy(rgb).to(device=self.device, dtype=self._vit_dtype).permute(2, 0, 1).unsqueeze(0)
        tensor = tensor * (1.0 / 127.5) - 1.0
        logits = self.vit_model(pixel_values=tensor).logits.squeeze(0).float()
        raw_probs = torch.softmax(logits, dim=-1).cpu().numpy()
        out = np.zeros(len(self.classes), dtype=np.float32)
        for src_idx, dst_idx in self._vit_class_map.items():
            if src_idx < len(raw_probs):
                out[dst_idx] += float(raw_probs[src_idx])
        s = float(np.sum(out))
        return (out / s) if s > 0.0 else None

    @torch.inference_mode()
    def predict_multimodal(
        self,
        vec_84d: Optional[np.ndarray],
        face_bgr: Optional[np.ndarray] = None,
        baseline_84d: Optional[np.ndarray] = None,
        allow_vit: bool = True,
    ) -> FacialExpressionPrediction:
        """Fuses pretrained ViT + EfficientNet-B0 face crop probabilities with 84-D ResMLP when available."""
        has_vec = False
        v: Optional[np.ndarray] = None
        if vec_84d is not None:
            arr = np.asarray(vec_84d, dtype=np.float32).reshape(-1)
            if len(arr) == FACIAL_FEATURE_DIM:
                v = self.apply_neutral_calibration(arr, baseline_84d=baseline_84d)
                has_vec = float(v[FACIAL_FEATURE_DIM - 1]) >= 0.5 or float(np.max(v[:BLENDSHAPE_DIM])) > 1e-4

        vec_pred = self.predict_vector(vec_84d, baseline_84d=baseline_84d) if has_vec and vec_84d is not None else None
        eff_probs = self._predict_vision_probs(face_bgr, vec_84d=v) if face_bgr is not None else None
        vit_probs = self._predict_vit_probs(face_bgr) if (face_bgr is not None and allow_vit) else None

        if eff_probs is not None and vit_probs is not None:
            vis_probs = self.vit_weight * vit_probs + (1.0 - self.vit_weight) * eff_probs
        elif vit_probs is not None:
            vis_probs = vit_probs
        else:
            vis_probs = eff_probs

        if vis_probs is None:
            if vec_pred is not None:
                return vec_pred
            probs = {c: (1.0 if c == "neutral" else 0.0) for c in self.classes}
            return FacialExpressionPrediction(
                intent="neutral",
                confidence=1.0,
                probabilities=probs,
                explanation="No active face expression detected",
                raw_class_idx=0,
                is_meaningful=False,
            )

        if vec_pred is not None:
            vec_probs = np.asarray([vec_pred.probabilities.get(c, 0.0) for c in self.classes], dtype=np.float32)
            if self._vision_is_joint:
                eff_vis_weight = 0.94
            else:
                eff_vis_weight = 0.78 if (baseline_84d is not None and self.vision_weight >= 0.86) else self.vision_weight
            fused = eff_vis_weight * vis_probs + (1.0 - eff_vis_weight) * vec_probs
        else:
            fused = vis_probs

        fused_sum = float(np.sum(fused))
        if fused_sum > 0.0:
            fused = fused / fused_sum

        best_idx = int(np.argmax(fused))
        intent = self.classes[best_idx]
        conf = float(fused[best_idx])
        probs = {self.classes[i]: float(fused[i]) for i in range(len(self.classes))}
        explanation = describe_facial_cues(v, intent) if v is not None else FACIAL_INTENT_MEANINGS.get(intent, intent)
        return FacialExpressionPrediction(
            intent=intent,
            confidence=conf,
            probabilities=probs,
            explanation=explanation,
            raw_class_idx=best_idx,
            is_meaningful=(intent != "neutral" and conf >= 0.52),
        )

    def predict(
        self,
        face_landmarks: Optional[Any],
        face_blendshapes: Optional[Any] = None,
        baseline_84d: Optional[np.ndarray] = None,
        frame_bgr: Optional[np.ndarray] = None,
    ) -> FacialExpressionPrediction:
        vec = extract_facial_84d(face_landmarks, face_blendshapes)
        if frame_bgr is not None and self.vision_is_loaded:
            crop = crop_face_from_landmarks(frame_bgr, face_landmarks, img_size=self.vision_img_size)
            if crop is not None:
                return self.predict_multimodal(vec, face_bgr=crop, baseline_84d=baseline_84d)
        return self.predict_vector(vec, baseline_84d=baseline_84d)

    def predict_window(
        self,
        frame_vectors: Sequence[np.ndarray],
        baseline_84d: Optional[np.ndarray] = None,
    ) -> FacialExpressionPrediction:
        """Temporally weighted evaluation over a recent sequence of 84-D vectors."""
        valid = [np.asarray(x, dtype=np.float32) for x in frame_vectors if x is not None and np.max(np.abs(x)) > 1e-4]
        if not valid:
            return self.predict_vector(np.zeros(FACIAL_FEATURE_DIM, dtype=np.float32))
        if not self.is_loaded or self.model is None:
            return self.predict_vector(valid[-1], baseline_84d=baseline_84d)

        cal = np.stack([self.apply_neutral_calibration(x, baseline_84d=baseline_84d) for x in valid[-10:]], axis=0)
        weights = np.linspace(0.45, 1.0, num=len(cal), dtype=np.float32)
        weights /= float(np.sum(weights))
        with torch.no_grad():
            t = torch.from_numpy(cal).to(self.device)
            probs_seq = torch.softmax(self.model(t), dim=-1).cpu().numpy()
        avg_probs = np.sum(probs_seq * weights[:, None], axis=0)
        best_idx = int(np.argmax(avg_probs))
        intent = self.classes[best_idx]
        conf = float(avg_probs[best_idx])
        return FacialExpressionPrediction(
            intent=intent,
            confidence=conf,
            probabilities={self.classes[i]: float(avg_probs[i]) for i in range(len(self.classes))},
            explanation=describe_facial_cues(cal[-1], intent),
            raw_class_idx=best_idx,
            is_meaningful=(intent != "neutral" and conf >= 0.52),
        )

    def _heuristic_fallback(self, v: np.ndarray) -> FacialExpressionPrediction:
        scores = np.array([
            0.35,                                              # neutral base
            1.6 * max(v[_IDX_BROW_INNER_UP], v[_IDX_BROW_OUTER_UP]) + 1.4 * v[_IDX_EYE_WIDE],  # question_surprise
            1.5 * v[_IDX_MOUTH_SMILE],                         # happy_polite
            1.6 * v[_IDX_BROW_DOWN] + 0.9 * v[_IDX_NOSE_SNEER],# angry_negation
            1.1 * v[_IDX_BROW_INNER_UP] + 1.2 * v[_IDX_JAW_OPEN] + 0.9 * v[_IDX_EYE_WIDE],     # distress_pain
            1.8 * v[_IDX_MOUTH_FROWN] + 0.7 * v[_IDX_BROW_INNER_UP],                           # sad_unwell
        ], dtype=np.float32)
        exp = np.exp(scores - np.max(scores))
        prob = exp / np.sum(exp)
        idx = int(np.argmax(prob))
        intent = self.classes[idx]
        conf = float(prob[idx])
        return FacialExpressionPrediction(
            intent=intent,
            confidence=conf,
            probabilities={self.classes[i]: float(prob[i]) for i in range(len(self.classes))},
            explanation=describe_facial_cues(v, intent),
            raw_class_idx=idx,
            is_meaningful=(intent != "neutral" and conf >= 0.45),
        )


@dataclass
class FacialMeaningTracker:
    """Smart Sign-Window facial tracker with EMA smoothing and per-sentence peak lock.

    Behavior:
      1. Only samples facial expression while hands are active (`!hands_in_subtitle_zone`).
      2. Smooths probabilities with EMA (`alpha=0.35`).
      3. Locks the active non-neutral meaning for the current sentence once smoothed
         confidence >= lock_threshold across >= min_hold_frames frames, so finishing a
         hand sign after lowering the eyebrows keeps the grammatical modifier.
      4. Supports resting neutral baseline calibration (`baseline_84d`) and manual override.
    """

    ema_alpha: float = 0.45
    lock_threshold: float = 0.56
    min_hold_frames: int = 2
    meaning_mode: str = "auto"  # "auto" | "literal"
    manual_override: Optional[str] = None
    baseline_84d: Optional[np.ndarray] = None

    _ema_probs: Optional[np.ndarray] = None
    _locked_intent: Optional[str] = None
    _locked_conf: float = 0.0
    _locked_explanation: str = ""
    _candidate_intent: str = "neutral"
    _candidate_streak: int = 0
    _neutral_release_streak: int = 0
    _auto_calib_done: bool = False
    _recent_vecs: Deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=10))
    _calib_samples: List[np.ndarray] = field(default_factory=list)
    _last_prediction: Optional[FacialExpressionPrediction] = None
    _passive_ema_probs: Optional[np.ndarray] = None
    _passive_intent: str = "neutral"
    _passive_conf: float = 1.0
    _passive_explanation: str = "Resting neutral face -> Literal translation"

    def _maybe_auto_calibrate(self, pred: FacialExpressionPrediction, vec_arr: Optional[np.ndarray]) -> None:
        """Silently captures 5 resting neutral samples to adapt 84-D geometry to glasses & face shape."""
        if self.baseline_84d is not None or self._auto_calib_done or vec_arr is None:
            return
        if pred.intent == "neutral" and pred.confidence >= 0.62:
            self.add_calibration_sample(vec_arr)
            if len(self._calib_samples) >= 5:
                self.finalize_calibration()
                self._auto_calib_done = True

    def reset_sentence(self) -> None:
        self._locked_intent = None
        self._locked_conf = 0.0
        self._locked_explanation = ""
        self._candidate_intent = "neutral"
        self._candidate_streak = 0
        self._neutral_release_streak = 0
        self.manual_override = None

    def reset_all(self) -> None:
        self.reset_sentence()
        self._ema_probs = None
        self._recent_vecs.clear()
        self._last_prediction = None
        self._passive_ema_probs = None
        self._passive_intent = "neutral"
        self._passive_conf = 1.0
        self._passive_explanation = "Resting neutral face -> Literal translation"

    def _check_mode_override(self) -> Optional[Tuple[str, float, Dict[str, float], str]]:
        if self.meaning_mode == "literal":
            probs = {c: (1.0 if c == "neutral" else 0.0) for c in FACIAL_INTENT_CLASSES}
            return "neutral", 1.0, probs, "Literal mode active (facial modifier off)"
        if self.manual_override in FACIAL_INTENT_CLASSES:
            ovr = str(self.manual_override)
            probs = (
                dict(self._last_prediction.probabilities)
                if self._last_prediction is not None
                else {c: (1.0 if c == ovr else 0.0) for c in FACIAL_INTENT_CLASSES}
            )
            return ovr, 1.0, probs, f"Manual selection: {FACIAL_INTENT_MEANINGS.get(ovr, ovr)}"
        return None

    @staticmethod
    def _has_visual_classifier(classifier: FacialExpressionClassifier) -> bool:
        return bool(getattr(classifier, "vision_is_loaded", False) or getattr(classifier, "vit_is_loaded", False))

    @staticmethod
    def _has_vec_signal(vec_84d: Optional[np.ndarray]) -> Tuple[Optional[np.ndarray], bool]:
        if vec_84d is None:
            return None, False
        arr = np.asarray(vec_84d, dtype=np.float32).reshape(-1)
        has_sig = len(arr) == FACIAL_FEATURE_DIM and (
            float(arr[FACIAL_FEATURE_DIM - 1]) >= 0.5 or float(np.max(arr[:BLENDSHAPE_DIM])) > 1e-4
        )
        return arr, has_sig

    def add_calibration_sample(self, vec_84d: np.ndarray) -> int:
        v = np.asarray(vec_84d, dtype=np.float32).reshape(-1)
        if len(v) == FACIAL_FEATURE_DIM and float(v[FACIAL_FEATURE_DIM - 1]) >= 0.5:
            self._calib_samples.append(v.copy())
        return len(self._calib_samples)

    def finalize_calibration(self) -> Optional[np.ndarray]:
        if not self._calib_samples:
            return None
        mat = np.stack(self._calib_samples, axis=0)
        self.baseline_84d = np.median(mat, axis=0).astype(np.float32)
        self._calib_samples.clear()
        return self.baseline_84d

    def set_baseline(self, baseline: Optional[Sequence[float]]) -> bool:
        if baseline is None:
            self.baseline_84d = None
            return True
        arr = np.asarray(baseline, dtype=np.float32).reshape(-1)
        if len(arr) != FACIAL_FEATURE_DIM:
            return False
        self.baseline_84d = arr
        return True

    @staticmethod
    def _call_multimodal(
        classifier: FacialExpressionClassifier,
        vec_arg: Optional[np.ndarray],
        face_bgr: Optional[np.ndarray],
        baseline_84d: Optional[np.ndarray],
        allow_vit: bool,
    ) -> FacialExpressionPrediction:
        if not allow_vit:
            return classifier.predict_multimodal(
                vec_arg, face_bgr=face_bgr, baseline_84d=baseline_84d, allow_vit=False
            )
        return classifier.predict_multimodal(
            vec_arg, face_bgr=face_bgr, baseline_84d=baseline_84d
        )

    def update(
        self,
        classifier: FacialExpressionClassifier,
        vec_84d: Optional[np.ndarray],
        *,
        hands_active: bool,
        face_bgr: Optional[np.ndarray] = None,
        allow_vit: bool = True,
    ) -> Tuple[str, float, Dict[str, float], str]:
        """Updates tracker and returns (effective_intent, confidence, probs, explanation)."""
        forced = self._check_mode_override()
        if forced is not None:
            return forced

        # Do not sample facial expressions when hands are lowered at rest in subtitle zone
        if hands_active and (vec_84d is not None or (face_bgr is not None and self._has_visual_classifier(classifier))):
            arr, has_vec_signal = self._has_vec_signal(vec_84d)
            has_vision = face_bgr is not None and self._has_visual_classifier(classifier)
            if has_vec_signal or has_vision:
                if has_vec_signal and arr is not None:
                    self._recent_vecs.append(arr)
                pred = self._call_multimodal(
                    classifier,
                    arr if has_vec_signal else None,
                    face_bgr,
                    self.baseline_84d,
                    allow_vit,
                )
                self._maybe_auto_calibrate(pred, arr if has_vec_signal else None)
                self._last_prediction = pred

                prob_vec = np.asarray([pred.probabilities.get(c, 0.0) for c in FACIAL_INTENT_CLASSES], dtype=np.float32)
                if self._ema_probs is None:
                    self._ema_probs = prob_vec
                else:
                    self._ema_probs = self.ema_alpha * prob_vec + (1.0 - self.ema_alpha) * self._ema_probs

                ema_idx = int(np.argmax(self._ema_probs))
                ema_intent = FACIAL_INTENT_CLASSES[ema_idx]
                ema_conf = float(self._ema_probs[ema_idx])

                if ema_intent != "neutral" and ema_conf >= self.lock_threshold:
                    self._neutral_release_streak = 0
                    if ema_intent == self._candidate_intent:
                        self._candidate_streak += 1
                    else:
                        self._candidate_intent = ema_intent
                        self._candidate_streak = 1
                    if self._candidate_streak >= self.min_hold_frames:
                        if self._locked_intent is None or ema_conf >= self._locked_conf - 0.05:
                            self._locked_intent = ema_intent
                            self._locked_conf = ema_conf
                            self._locked_explanation = pred.explanation
                elif ema_intent == "neutral":
                    self._candidate_streak = 0
                    if self._locked_intent is not None and ema_conf >= 0.68:
                        self._neutral_release_streak += 1
                        if self._neutral_release_streak >= 4:
                            self._locked_intent = None
                            self._locked_conf = 0.0
                            self._locked_explanation = ""
                            self._neutral_release_streak = 0
                    else:
                        self._neutral_release_streak = 0

        if self._locked_intent is not None:
            probs = (
                {FACIAL_INTENT_CLASSES[i]: float(self._ema_probs[i]) for i in range(len(FACIAL_INTENT_CLASSES))}
                if self._ema_probs is not None
                else {c: (self._locked_conf if c == self._locked_intent else 0.0) for c in FACIAL_INTENT_CLASSES}
            )
            return self._locked_intent, self._locked_conf, probs, self._locked_explanation or FACIAL_INTENT_MEANINGS[self._locked_intent]

        if self._ema_probs is not None:
            ema_idx = int(np.argmax(self._ema_probs))
            ema_intent = FACIAL_INTENT_CLASSES[ema_idx]
            ema_conf = float(self._ema_probs[ema_idx])
            probs = {FACIAL_INTENT_CLASSES[i]: float(self._ema_probs[i]) for i in range(len(FACIAL_INTENT_CLASSES))}
            exp = (
                self._last_prediction.explanation
                if self._last_prediction and self._last_prediction.intent == ema_intent
                else FACIAL_INTENT_MEANINGS.get(ema_intent, "Neutral expression")
            )
            return ema_intent, ema_conf, probs, exp

        probs = {c: (1.0 if c == "neutral" else 0.0) for c in FACIAL_INTENT_CLASSES}
        return "neutral", 1.0, probs, "Resting neutral face -> Literal translation"

    def update_passive(
        self,
        classifier: FacialExpressionClassifier,
        vec_84d: Optional[np.ndarray],
        *,
        face_bgr: Optional[np.ndarray] = None,
        allow_vit: bool = True,
    ) -> Tuple[str, float, str]:
        """Passively smooths live face expression for UI preview without mutating sentence grammar lock."""
        forced = self._check_mode_override()
        if forced is not None:
            return forced[0], float(forced[1]), forced[3]

        arr, has_vec_signal = self._has_vec_signal(vec_84d)
        has_vision = face_bgr is not None and self._has_visual_classifier(classifier)
        if not has_vec_signal and not has_vision:
            return self._passive_intent, self._passive_conf, self._passive_explanation

        if has_vec_signal and arr is not None:
            self._recent_vecs.append(arr)
        pred = self._call_multimodal(
            classifier,
            arr if has_vec_signal else None,
            face_bgr,
            self.baseline_84d,
            allow_vit,
        )
        self._maybe_auto_calibrate(pred, arr if has_vec_signal else None)
        prob_vec = np.asarray([pred.probabilities.get(c, 0.0) for c in FACIAL_INTENT_CLASSES], dtype=np.float32)
        alpha = 0.45
        if self._passive_ema_probs is None:
            self._passive_ema_probs = prob_vec
        else:
            self._passive_ema_probs = alpha * prob_vec + (1.0 - alpha) * self._passive_ema_probs

        ema = self._passive_ema_probs
        best_non_idx = 1 + int(np.argmax(ema[1:]))
        best_non_intent = FACIAL_INTENT_CLASSES[best_non_idx]
        p_non = float(ema[best_non_idx])
        p_neu = float(ema[0])
        is_sticky = self._passive_intent == best_non_intent
        min_conf = 0.40 if is_sticky else 0.45
        beats_neu = p_non >= (p_neu - 0.04) if is_sticky else p_non >= p_neu
        if p_non >= min_conf and beats_neu:
            self._passive_intent = best_non_intent
            self._passive_conf = p_non
            self._passive_explanation = (
                pred.explanation if pred.intent == best_non_intent else FACIAL_INTENT_MEANINGS.get(best_non_intent, best_non_intent)
            )
        else:
            self._passive_intent = "neutral"
            self._passive_conf = p_neu
            self._passive_explanation = "Resting neutral face -> Literal translation"
        return self._passive_intent, self._passive_conf, self._passive_explanation
