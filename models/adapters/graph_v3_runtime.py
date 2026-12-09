"""
SETU Phase 5 Runtime Adapter: Unrotated Graph v3 Static + SlowFast Conformer-CTC + Custom Prototypes.

Provides drop-in runtime inference compatible with WebSocket debouncing, homograph disambiguation,
rest/no-sign filtering, and Conformer hidden trajectory export for Pose-to-LLM Track-2 refinement.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from models.adapters.realsign import RealSignPrediction
from models.adapters.sequence_lstm import ISLSequencePrediction
from models.adapters.unified_static_moe import CROSS_DOMAIN_AMBIGUITY_PAIRS
from models.ctc_beam_decoder import (
    DEFAULT_CTC_TOKEN_ALIASES,
    ctc_prefix_beam_search,
    fold_alias_log_probs,
)
from models.graph_static_numeral import CLASSES_36, GraphStaticNumeralDiscriminator
from models.unified_conformer_ctc import UnifiedSlowFastConformerCTC
from training.features.graph_v3 import (
    GRAPH_V3_FLAT_DIM,
    extract_graph_v3_frame,
    fill_sequence_velocities,
    legacy_seq_to_graph_v3,
    pack_graph_v3_flat,
    unpack_graph_v3_flat,
)

logger = logging.getLogger("setu.models.graph_v3_runtime")

DEFAULT_GRAPH_STATIC_PATH = Path("models/weights/setu_graph_static_36class.pth")
DEFAULT_CONFORMER_CTC_PATH = Path("models/weights/setu_unified_conformer_ctc.pth")

_ALPHA_SET = frozenset(CLASSES_36[:26])
_DIGIT_SET = frozenset(CLASSES_36[26:])


class GraphV3StaticAdapter:
    """Real-time 36-class (A-Z, 0-9) spatial GCN + SO(3) orientation classifier."""

    def __init__(
        self,
        weights_path: Path | str = DEFAULT_GRAPH_STATIC_PATH,
        device: Optional[str] = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Graph v3 static checkpoint missing: {self.weights_path}")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        ckpt = torch.load(str(self.weights_path), map_location="cpu", weights_only=False)
        self.class_names: List[str] = [str(c) for c in ckpt.get("classes", CLASSES_36)]
        self.num_classes: int = len(self.class_names)
        self.input_dim: int = GRAPH_V3_FLAT_DIM
        arch = ckpt.get("arch") or {"gcn_dim": 112, "trunk_dim": 320, "dropout": 0.24}
        self.model = GraphStaticNumeralDiscriminator(**arch).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.model.eval()

        val_metrics = ckpt.get("val_metrics") or {}
        self.test_accuracy: Optional[float] = val_metrics.get("accuracy")
        self._ema_probs: Optional[np.ndarray] = None
        logger.info("Loaded GraphV3StaticAdapter from %s on %s", self.weights_path, self.device)

    def reset_smoothing(self) -> None:
        self._ema_probs = None

    def _empty_prediction(self) -> RealSignPrediction:
        return RealSignPrediction(
            letter="no_sign",
            confidence=0.0,
            is_known_sign=False,
            probabilities={},
            top_3=[],
            raw_class_idx=-1,
        )

    @torch.no_grad()
    def predict_landmarks(
        self,
        right_hand: Any = None,
        left_hand: Any = None,
        pose: Any = None,
        confidence_threshold: float = 0.45,
        apply_smoothing: bool = True,
        two_hands_webcam: bool = False,
        domain_context: Optional[str] = None,
        allow_context_prior: bool = True,
        **_unused: Any,
    ) -> RealSignPrediction:
        nodes, gvec = extract_graph_v3_frame(
            right_hand=right_hand,
            left_hand=left_hand,
            pose_landmarks=pose,
            canonicalize_single_left=not two_hands_webcam,
            has_camera_orientation=True,
        )
        if float(gvec[68]) < 0.5 and float(gvec[69]) < 0.5:
            self.reset_smoothing()
            return self._empty_prediction()

        flat = pack_graph_v3_flat(nodes[None, ...], gvec[None, ...])
        bx = torch.from_numpy(flat).to(self.device)
        z36, dom_logits, val_logit, _ = self.model.forward_all(bx)
        validity = float(torch.sigmoid(val_logit[0]).item())
        raw_max_p = float(F.softmax(z36[0].float(), dim=-1).max().item())
        if validity < 0.04 or (validity < 0.18 and raw_max_p < 0.45):
            return self._empty_prediction()

        logits = z36[0].float().clone()
        dom_probs = F.softmax(dom_logits[0].float(), dim=-1)
        alpha_p = float(dom_probs[0].item())
        digit_p = float(dom_probs[1].item())

        # Anatomically, numerals 0-9 in SETU are 1-handed; lock out digits when both hands sign a plausible letter
        numerals_locked = bool(two_hands_webcam and self.num_classes == 36 and (alpha_p >= 0.25 or float(logits[:26].max().item()) > float(logits[26:].max().item())))
        if numerals_locked:
            logits[26:36] = -1e9
        else:
            logits[:26] += float(np.log(max(alpha_p, 1e-4))) * 0.25
            logits[26:] += float(np.log(max(digit_p, 1e-4))) * 0.25
            if allow_context_prior and domain_context == "alpha":
                logits[:26] += 0.65
            elif allow_context_prior and domain_context == "num":
                logits[26:] += 0.65

        probs = F.softmax(logits, dim=-1).cpu().numpy()
        p_alpha_cond = F.softmax(z36[0, :26].float(), dim=-1).cpu().numpy()
        p_num_cond = F.softmax(z36[0, 26:].float(), dim=-1).cpu().numpy()
        if apply_smoothing:
            if self._ema_probs is None or self._ema_probs.shape != probs.shape:
                self._ema_probs = probs
            else:
                self._ema_probs = 0.65 * probs + 0.35 * self._ema_probs
            probs = self._ema_probs

        order = np.argsort(-probs)
        top1_i = int(order[0])
        top2_i = int(order[1]) if len(order) > 1 else top1_i
        top1_lbl = self.class_names[top1_i]
        top2_lbl = self.class_names[top2_i]
        top1_p = float(probs[top1_i])
        top2_p = float(probs[top2_i])

        is_known = top1_p >= float(confidence_threshold)
        # Residual homograph ambiguity trigger for 1-hand twins (e.g. V/2, O/0, S/0, W/5, U/2/5, L/7)
        is_amb = False
        amb_pair: Optional[Tuple[str, str]] = None
        if not numerals_locked and not two_hands_webcam and self.num_classes == 36 and not (allow_context_prior and domain_context in ("alpha", "num")):
            a_idx = int(np.argmax(p_alpha_cond))
            n_idx = int(np.argmax(p_num_cond))
            a_cand = self.class_names[a_idx]
            n_cand = self.class_names[26 + n_idx]
            a_cond_p = float(p_alpha_cond[a_idx])
            n_cond_p = float(p_num_cond[n_idx])
            pa_36 = float(probs[a_idx])
            pn_36 = float(probs[26 + n_idx])
            pair_match = n_cand in CROSS_DOMAIN_AMBIGUITY_PAIRS.get(a_cand, ())

            if is_known and (top1_p - top2_p) < 0.14:
                if top1_lbl in _ALPHA_SET and top2_lbl in CROSS_DOMAIN_AMBIGUITY_PAIRS.get(top1_lbl, ()):
                    is_amb = True
                    amb_pair = (top1_lbl, top2_lbl)
                elif top1_lbl in _DIGIT_SET and top1_lbl in CROSS_DOMAIN_AMBIGUITY_PAIRS.get(top2_lbl, ()):
                    is_amb = True
                    amb_pair = (top2_lbl, top1_lbl)
            if not is_amb and (is_known or max(pa_36, pn_36) >= 0.18):
                # 1-hand V and 2 are physically identical across signers; always offer Left (V) / Right (2) when 1-handed
                if top1_lbl in ("V", "2") and ("2" in CROSS_DOMAIN_AMBIGUITY_PAIRS.get(a_cand, ()) or top1_lbl == "2"):
                    is_amb = True
                    amb_pair = ("V", "2")
                elif top1_lbl in ("O", "0") and (n_cand == "0" or a_cand in ("O", "S")):
                    is_amb = True
                    amb_pair = ("O" if a_cand not in ("O", "S") else a_cand, "0")
                elif pair_match:
                    competing_twin = min(pa_36, pn_36) >= 0.06 and abs(pa_36 - pn_36) < 0.55
                    cond_twin = min(a_cond_p, n_cond_p) >= 0.22 and min(alpha_p, digit_p) >= 0.01
                    if competing_twin or cond_twin:
                        is_amb = True
                        amb_pair = (a_cand, n_cand)

        top_3 = [(self.class_names[int(idx)], round(float(probs[int(idx)]), 4)) for idx in order[:3]]
        prob_dict = {self.class_names[int(idx)]: round(float(probs[int(idx)]), 4) for idx in order}
        return RealSignPrediction(
            letter=top1_lbl if is_known else "unknown",
            confidence=round(top1_p, 4),
            is_known_sign=is_known,
            probabilities=prob_dict,
            top_3=top_3,
            raw_class_idx=top1_i,
            is_ambiguous=is_amb,
            ambiguity_candidates=amb_pair,
        )

    def warmup(self) -> None:
        dummy_rh = [{"x": 0.4 + 0.01 * i, "y": 0.5 - 0.01 * i, "z": 0.0} for i in range(21)]
        self.predict_landmarks(right_hand=dummy_rh, confidence_threshold=0.0, apply_smoothing=False)
        self.reset_smoothing()


def export_graph_v3_onnx(
    weights_path: Path | str = DEFAULT_GRAPH_STATIC_PATH,
    onnx_out: Path | str = Path("models/weights/setu_graph_static_36class.onnx"),
    frontend_out: Optional[Path | str] = Path("frontend/public/models/setu_graph_static_36class.onnx"),
    opset: int = 14,
) -> Path:
    """Export `GraphStaticNumeralDiscriminator` `(B, 648) -> (logits, domain_logits, valid_logit)` to opset-14 ONNX."""
    import shutil
    import onnx

    class _ExportWrapper(torch.nn.Module):
        def __init__(self, core: GraphStaticNumeralDiscriminator) -> None:
            super().__init__()
            self.core = core

        def forward(self, features_648d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            z36, dom, val, _ = self.core.forward_all(features_648d)
            return z36, dom, val

    adapter = GraphV3StaticAdapter(weights_path=weights_path, device="cpu")
    wrapper = _ExportWrapper(adapter.model.cpu().eval()).eval()
    out_path = Path(onnx_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, GRAPH_V3_FLAT_DIM, dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["features_648d"],
        output_names=["logits", "domain_logits", "valid_logit"],
        dynamic_axes={
            "features_648d": {0: "batch_size"},
            "logits": {0: "batch_size"},
            "domain_logits": {0: "batch_size"},
            "valid_logit": {0: "batch_size"},
        },
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(out_path)))
    if frontend_out is not None:
        fe_path = Path(frontend_out)
        fe_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_path, fe_path)
    return out_path


def export_conformer_ctc_onnx(
    weights_path: Path | str = DEFAULT_CONFORMER_CTC_PATH,
    onnx_out: Path | str = Path("models/weights/setu_unified_conformer_ctc.onnx"),
    frontend_out: Optional[Path | str] = Path("frontend/public/models/setu_unified_conformer_ctc.onnx"),
    opset: int = 14,
    window_len: int = 24,
) -> Path:
    """Export fixed-window Causal SlowFast Conformer-CTC `(1, 24, 648)` to opset-14 ONNX + vocab JSON."""
    import json
    import shutil
    import onnx

    adapter = GraphV3StreamAdapter(weights_path=weights_path, device="cpu")

    class _ConformerOnnxWrapper(torch.nn.Module):
        def __init__(self, core: UnifiedSlowFastConformerCTC) -> None:
            super().__init__()
            self.core = core

        def forward(self, x_flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            return self.core(x_flat, lengths=None)

    wrapper = _ConformerOnnxWrapper(adapter.model.cpu().eval()).eval()
    out_path = Path(onnx_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros((1, int(window_len), GRAPH_V3_FLAT_DIM), dtype=torch.float32)
    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["x_flat"],
        output_names=["ctc_logits", "state_logits"],
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(out_path)))
    vocab_meta = {"vocab": list(adapter.vocab), "window_len": int(window_len)}
    meta_path = out_path.with_suffix(".vocab.json")
    meta_path.write_text(json.dumps(vocab_meta), encoding="utf-8")
    if frontend_out is not None:
        fe_path = Path(frontend_out)
        fe_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_path, fe_path)
        shutil.copy2(meta_path, fe_path.with_suffix(".vocab.json"))
    return out_path


class GraphV3StreamAdapter:
    """
    Causal SlowFast Conformer-CTC runtime adapter over continuous Graph v3 streams.
    Keeps all dynamic classes un-suppressed (including previously excluded colliding words).
    """

    def __init__(
        self,
        weights_path: Path | str = DEFAULT_CONFORMER_CTC_PATH,
        device: Optional[str] = None,
    ) -> None:
        self.weights_path = Path(weights_path)
        if not self.weights_path.exists():
            raise FileNotFoundError(f"Conformer-CTC checkpoint missing: {self.weights_path}")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        ckpt = torch.load(str(self.weights_path), map_location="cpu", weights_only=False)
        self.vocab: List[str] = [str(v) for v in ckpt["vocab"]]
        self.token_to_id: Dict[str, int] = {t: i for i, t in enumerate(self.vocab)}
        arch = ckpt.get("arch") or {"gcn_dim": 80, "d_slow": 160, "d_fast": 96, "d_model": 224, "num_layers": 4, "n_heads": 4}
        self.model = UnifiedSlowFastConformerCTC(vocab_size=len(self.vocab), **arch).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.model.eval()

        self.dynamic_indices: List[int] = [
            idx
            for idx, tok in enumerate(self.vocab)
            if idx > 0 and tok != "no_sign" and len(tok) > 1 and tok not in DEFAULT_CTC_TOKEN_ALIASES
        ]
        self.no_sign_idx: int = self.token_to_id.get("no_sign", -1)
        logger.info(
            "Loaded GraphV3StreamAdapter from %s (%d tokens, %d dynamic words) on %s",
            self.weights_path,
            len(self.vocab),
            len(self.dynamic_indices),
            self.device,
        )

    def _empty_prediction(self) -> ISLSequencePrediction:
        return ISLSequencePrediction(
            label="no_sign",
            confidence=0.0,
            is_known_sign=False,
            probabilities={"no_sign": 1.0},
            top_3=[("no_sign", 1.0)],
            raw_class_idx=max(0, self.no_sign_idx),
        )

    @staticmethod
    def prepare_sequence_tensor(
        frames_flat_or_164d: np.ndarray,
        dt_array: Optional[Sequence[float]] = None,
    ) -> np.ndarray:
        arr = np.asarray(frames_flat_or_164d, dtype=np.float32)
        if arr.ndim != 2 or len(arr) == 0:
            return np.zeros((0, GRAPH_V3_FLAT_DIM), dtype=np.float32)
        if arr.shape[1] == GRAPH_V3_FLAT_DIM:
            nodes, gvec = unpack_graph_v3_flat(arr)
        else:
            nodes, gvec = legacy_seq_to_graph_v3(arr)
        nodes = fill_sequence_velocities(nodes, gvec, dt_array=dt_array)
        return pack_graph_v3_flat(nodes, gvec)

    @torch.no_grad()
    def encode_sequence(
        self,
        frames_flat_or_164d: np.ndarray,
        dt_array: Optional[Sequence[float]] = None,
    ) -> Optional[np.ndarray]:
        seq = self.prepare_sequence_tensor(frames_flat_or_164d, dt_array=dt_array)
        if len(seq) < 3:
            return None
        tx = torch.from_numpy(seq).unsqueeze(0).to(self.device)
        lengths = torch.tensor([len(seq)], device=self.device, dtype=torch.long)
        enc = self.model.encode(tx, lengths=lengths)[0].float().cpu().numpy()
        return enc

    @torch.no_grad()
    def predict_stream(
        self,
        frames_flat_or_164d: np.ndarray,
        dt_array: Optional[Sequence[float]] = None,
        confidence_threshold: float = 0.42,
        dynamic_only: bool = False,
        beam_width: int = 6,
    ) -> Tuple[ISLSequencePrediction, List[str], np.ndarray, Optional[np.ndarray]]:
        seq = self.prepare_sequence_tensor(frames_flat_or_164d, dt_array=dt_array)
        if len(seq) < 5:
            return self._empty_prediction(), [], np.zeros((0, 3), dtype=np.float32), None

        tx = torch.from_numpy(seq).unsqueeze(0).to(self.device)
        lengths = torch.tensor([len(seq)], device=self.device, dtype=torch.long)
        enc = self.model.encode(tx, lengths=lengths)
        ctc_logits = self.model.ctc_head(enc)
        state_logits = self.model.state_head(enc)

        lp_seq = fold_alias_log_probs(
            ctc_logits[0].float().log_softmax(dim=-1).cpu().numpy(),
            self.vocab,
            aliases=DEFAULT_CTC_TOKEN_ALIASES,
        ).astype(np.float32)
        state_probs = F.softmax(state_logits[0].float(), dim=-1).cpu().numpy()
        decoded_tokens, _ = ctc_prefix_beam_search(
            lp_seq,
            self.vocab,
            beam_width=beam_width,
            blank_id=0,
            insertion_penalty=1.4,
            lm_weight=0.12,
        )

        # Frame-level non-blank posterior weighted toward dynamic stroke frames
        probs_seq = np.exp(lp_seq)  # (T, V)
        stroke_w = np.clip(state_probs[:, 1] * 0.4 + state_probs[:, 2] * 1.0, 0.05, 1.0)
        non_blank = 1.0 - probs_seq[:, 0]
        active_w = stroke_w * non_blank
        if float(active_w.sum()) < 1e-4:
            return self._empty_prediction(), decoded_tokens, state_probs, enc[0].float().cpu().numpy()

        agg = np.sum(probs_seq * active_w[:, None], axis=0) / float(active_w.sum())
        agg[0] = 0.0  # exclude <blank> from label distribution
        if dynamic_only:
            mask = np.zeros_like(agg)
            if self.dynamic_indices:
                mask[self.dynamic_indices] = 1.0
            if self.no_sign_idx >= 0:
                mask[self.no_sign_idx] = 1.0
            agg = agg * mask

        total_mass = float(agg.sum())
        if total_mass > 1e-6:
            agg = agg / total_mass

        order = np.argsort(-agg)
        top1_i = int(order[0])
        top2_i = int(order[1]) if len(order) > 1 else top1_i
        top1_lbl = self.vocab[top1_i]
        top1_conf = float(agg[top1_i])

        # Prefer clean beam-decoded dynamic token when present in vocab with solid mass
        if dynamic_only:
            beam_dyn = [t for t in decoded_tokens if t in self.token_to_id and self.token_to_id[t] in self.dynamic_indices]
            if beam_dyn:
                cand_tok = beam_dyn[-1]
                cand_i = self.token_to_id[cand_tok]
                if float(agg[cand_i]) >= top1_conf * 0.65:
                    top1_i, top1_lbl = cand_i, cand_tok
                    top1_conf = max(top1_conf, float(agg[cand_i]))

        is_known = bool(
            top1_lbl not in ("<blank>", "no_sign", "")
            and top1_conf >= float(confidence_threshold)
        )
        top3 = [(self.vocab[int(i)], round(float(agg[int(i)]), 4)) for i in order[:3]]
        probs_dict = {self.vocab[int(i)]: round(float(agg[int(i)]), 4) for i in order[:6]}
        if self.no_sign_idx >= 0:
            probs_dict.setdefault("no_sign", round(float(agg[self.no_sign_idx]), 4))

        pred = ISLSequencePrediction(
            label=top1_lbl if is_known else "no_sign",
            confidence=round(top1_conf, 4),
            is_known_sign=is_known,
            probabilities=probs_dict,
            top_3=top3,
            raw_class_idx=top1_i,
            margin=round(float(top1_conf - float(agg[top2_i])), 4),
        )
        return pred, decoded_tokens, state_probs, enc[0].float().cpu().numpy()


class GraphV3CustomSignMatcher:
    """Few-shot prototype matcher using pooled Conformer embeddings (or normalized Graph v3 geometry)."""

    def __init__(
        self,
        stream_adapter: Optional[GraphV3StreamAdapter] = None,
        processed_dir: Path | str = Path("data/processed"),
    ) -> None:
        self.stream_adapter = stream_adapter
        self.processed_dir = Path(processed_dir)
        self.prototypes: Dict[str, np.ndarray] = {}
        self.reload()

    def _embed_clip(self, clip_arr: np.ndarray) -> Optional[np.ndarray]:
        if clip_arr.ndim != 2 or len(clip_arr) < 4:
            return None
        if self.stream_adapter is not None:
            enc = self.stream_adapter.encode_sequence(clip_arr)
            if enc is not None and len(enc) > 0:
                vec = np.concatenate([enc.mean(axis=0), enc.max(axis=0)], axis=0).astype(np.float32)
                norm = float(np.linalg.norm(vec))
                return (vec / norm).astype(np.float32) if norm > 1e-6 else None

        seq = GraphV3StreamAdapter.prepare_sequence_tensor(clip_arr)
        nodes, _ = unpack_graph_v3_flat(seq)
        hand_geom = nodes[:, :42, 3:9].reshape(len(seq), -1)
        vec = np.concatenate([hand_geom.mean(axis=0), hand_geom.std(axis=0)], axis=0).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        return (vec / norm).astype(np.float32) if norm > 1e-6 else None

    def reload(self) -> int:
        by_lbl: Dict[str, List[np.ndarray]] = {}
        if self.processed_dir.exists():
            for p in sorted(self.processed_dir.glob("custom_*.npz")):
                try:
                    with np.load(p, allow_pickle=True) as d:
                        feats = np.asarray(d["features"], dtype=np.float32)
                        lbl = str(d.get("label", "")).strip()
                    if not lbl:
                        lbl = p.stem.replace("custom_", "").rsplit("_", 1)[0]
                    lbl = lbl.upper().replace(" ", "_")
                    emb = self._embed_clip(feats)
                    if emb is not None and lbl:
                        by_lbl.setdefault(lbl, []).append(emb)
                except Exception:
                    continue

        protos: Dict[str, np.ndarray] = {}
        for lbl, vecs in by_lbl.items():
            mean_v = np.mean(np.stack(vecs, axis=0), axis=0)
            norm = float(np.linalg.norm(mean_v))
            if norm > 1e-6:
                protos[lbl] = (mean_v / norm).astype(np.float32)
        self.prototypes = protos
        return len(protos)

    def match_sequence(
        self,
        frames_flat_or_164d: Sequence[np.ndarray],
        min_frames: int = 10,
        threshold: float = 0.86,
    ) -> Optional[Tuple[str, float]]:
        if not self.prototypes or len(frames_flat_or_164d) < min_frames:
            return None
        arr = np.asarray(list(frames_flat_or_164d)[-min(len(frames_flat_or_164d), 32):], dtype=np.float32)
        emb = self._embed_clip(arr)
        if emb is None:
            return None
        best_lbl, best_s = "", -1.0
        for lbl, proto in self.prototypes.items():
            if proto.shape != emb.shape:
                continue
            s = float(np.dot(emb, proto))
            if s > best_s:
                best_s = s
                best_lbl = lbl
        if best_s >= threshold and best_lbl:
            return best_lbl, round(best_s, 4)
        return None
