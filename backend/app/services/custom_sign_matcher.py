"""Runtime cosine prototype matcher for user-recorded custom signs (data/processed/custom/custom_*.npz)."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

CUSTOM_PROCESSED_DIR = Path("data/processed/custom")


def _temporal_descriptor(seq: np.ndarray) -> Optional[np.ndarray]:
    """Compute an L2-normalized 252-D (mean + std over 126-D hand coords) temporal signature."""
    if seq.ndim != 2 or seq.shape[0] < 4 or seq.shape[1] < 126:
        return None
    hand_slice = seq[:, :126].astype(np.float32)
    if float(np.max(np.abs(hand_slice))) < 1e-3:
        return None
    mean_v = np.mean(hand_slice, axis=0)
    std_v = np.std(hand_slice, axis=0)
    desc = np.concatenate([mean_v, std_v]).astype(np.float32)
    norm = float(np.linalg.norm(desc))
    if norm < 1e-6:
        return None
    return desc / norm


class CustomSignPrototypeMatcher:
    """Lightweight few-shot cosine matcher over valid recorded custom_*.npz clips."""

    def __init__(self, processed_dir: Path = CUSTOM_PROCESSED_DIR) -> None:
        self.processed_dir = Path(processed_dir)
        self._lock = threading.RLock()
        self.prototypes: Dict[str, np.ndarray] = {}
        self.sample_counts: Dict[str, int] = {}
        self.reload()

    def reload(self) -> int:
        """Reload all non-zero custom_*.npz takes into label-level unit prototypes."""
        by_label: Dict[str, List[np.ndarray]] = {}
        if self.processed_dir.exists():
            for path in sorted(self.processed_dir.glob("custom_*.npz")):
                try:
                    with np.load(path, allow_pickle=True) as data:
                        feats = np.asarray(data["features"], dtype=np.float32)
                        raw_label = str(data.get("label", "")).strip()
                    if not raw_label:
                        raw_label = path.stem.replace("custom_", "").rsplit("_", 1)[0]
                    label = raw_label.upper().replace(" ", "_")
                    desc = _temporal_descriptor(feats)
                    if desc is not None and label:
                        by_label.setdefault(label, []).append(desc)
                except Exception as exc:
                    logger.debug("Skipping unreadable custom sample %s: %s", path.name, exc)

        prototypes: Dict[str, np.ndarray] = {}
        counts: Dict[str, int] = {}
        for label, vecs in by_label.items():
            centroid = np.mean(np.stack(vecs, axis=0), axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm > 1e-6:
                prototypes[label] = (centroid / norm).astype(np.float32)
                counts[label] = len(vecs)

        with self._lock:
            self.prototypes = prototypes
            self.sample_counts = counts
        if prototypes:
            logger.info("Loaded %d custom sign prototypes: %s", len(prototypes), sorted(prototypes.keys()))
        return len(prototypes)

    @property
    def labels(self) -> List[str]:
        with self._lock:
            return sorted(self.prototypes.keys())

    def match_sequence(
        self,
        frames: Sequence[np.ndarray],
        min_frames: int = 12,
        threshold: float = 0.88,
    ) -> Optional[Tuple[str, float]]:
        """Match a live landmark sequence against loaded custom sign prototypes."""
        with self._lock:
            if not self.prototypes:
                return None
            protos = dict(self.prototypes)

        if len(frames) < min_frames:
            return None
        seq = np.asarray(frames[-min(len(frames), 30):], dtype=np.float32)
        desc = _temporal_descriptor(seq)
        if desc is None:
            return None

        best_label = ""
        best_score = -1.0
        for label, proto in protos.items():
            score = float(np.dot(desc, proto))
            if score > best_score:
                best_score = score
                best_label = label

        if best_score >= threshold and best_label:
            return best_label, round(best_score, 4)
        return None


custom_sign_matcher = CustomSignPrototypeMatcher()
