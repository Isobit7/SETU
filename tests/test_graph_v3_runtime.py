"""Unit tests for Phase 5 Graph v3 + Conformer-CTC runtime adapter & custom sign prototype matcher."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from models.adapters.dynamic_unified import STATIC_COLLIDING_DYNAMIC_EXCLUSIONS
from models.adapters.graph_v3_runtime import (
    GraphV3CustomSignMatcher,
    GraphV3StaticAdapter,
    GraphV3StreamAdapter,
)
from models.graph_static_numeral import CLASSES_36, GraphStaticNumeralDiscriminator
from models.unified_conformer_ctc import UnifiedSlowFastConformerCTC


def _sample_hand_dict(cx: float = 0.4, cy: float = 0.5) -> list[dict[str, float]]:
    pts = []
    for i in range(21):
        pts.append({
            "x": cx + 0.015 * (i % 5),
            "y": cy - 0.025 * (i // 5) - (0.08 if i == 9 else 0.0),
            "z": -0.01 * (i % 3),
        })
    return pts


def test_graph_v3_static_adapter_contract_and_two_hand_lockout(tmp_path: Path) -> None:
    arch = {"gcn_dim": 48, "trunk_dim": 128, "dropout": 0.1}
    mdl = GraphStaticNumeralDiscriminator(**arch)
    # Force valid logit strongly positive and boost digit '9' (idx 35) vs letter 'Q' (idx 16)
    with torch.no_grad():
        mdl.head_static_valid.bias.fill_(5.0)
        mdl.head_domain.bias.zero_()
        mdl.head_36.bias.zero_()
        mdl.head_36.bias[35] = 8.0   # '9'
        mdl.head_36.bias[16] = 4.0   # 'Q'
    ckpt = tmp_path / "static_test.pth"
    torch.save({"model_state_dict": mdl.state_dict(), "classes": list(CLASSES_36), "arch": arch}, ckpt)

    adapter = GraphV3StaticAdapter(weights_path=ckpt, device="cpu")
    rh = _sample_hand_dict(0.35, 0.5)
    lh = _sample_hand_dict(0.65, 0.5)

    res_empty = adapter.predict_landmarks(right_hand=None, left_hand=None)
    assert res_empty.is_known_sign is False
    assert res_empty.letter == "no_sign"

    res_1h = adapter.predict_landmarks(right_hand=rh, left_hand=None, two_hands_webcam=False, confidence_threshold=0.2)
    assert res_1h.letter == "9"

    # Two hands lock out numerals 0-9 -> must suppress digit '9' and choose letter 'Q'
    adapter.reset_smoothing()
    res_2h = adapter.predict_landmarks(right_hand=rh, left_hand=lh, two_hands_webcam=True, confidence_threshold=0.2)
    assert res_2h.letter == "Q"

    # One-hand V / 2 physical homograph must always trigger Left ('V') / Right ('2') disambiguation
    with torch.no_grad():
        mdl_v2 = GraphStaticNumeralDiscriminator(**arch)
        mdl_v2.head_static_valid.bias.fill_(5.0)
        mdl_v2.head_domain.bias.copy_(torch.tensor([3.0, -3.0]))
        mdl_v2.head_36.bias.zero_()
        mdl_v2.head_36.bias[21] = 7.0  # 'V'
        mdl_v2.head_36.bias[28] = 6.5  # '2'
    ckpt_v2 = tmp_path / "static_v2.pth"
    torch.save({"model_state_dict": mdl_v2.state_dict(), "classes": list(CLASSES_36), "arch": arch}, ckpt_v2)
    adapter_v2 = GraphV3StaticAdapter(weights_path=ckpt_v2, device="cpu")
    res_v2 = adapter_v2.predict_landmarks(right_hand=rh, left_hand=None, two_hands_webcam=False, confidence_threshold=0.2)
    assert res_v2.is_ambiguous is True
    assert res_v2.ambiguity_candidates == ("V", "2")


def test_graph_v3_stream_adapter_preserves_restored_colliding_words(tmp_path: Path) -> None:
    vocab = ["<blank>", "A", "B", "0", "hello", "umbrella", "bird", "no_sign"]
    arch = {"gcn_dim": 48, "d_slow": 96, "d_fast": 64, "d_model": 128, "num_layers": 2, "n_heads": 4}
    mdl = UnifiedSlowFastConformerCTC(vocab_size=len(vocab), **arch)
    # Bias 'umbrella' (idx 5, previously in STATIC_COLLIDING_DYNAMIC_EXCLUSIONS) strongly
    with torch.no_grad():
        mdl.ctc_head.bias.zero_()
        mdl.ctc_head.bias[5] = 6.0
        mdl.state_head.bias.copy_(torch.tensor([-2.0, -1.0, 4.0]))

    assert "umbrella" in STATIC_COLLIDING_DYNAMIC_EXCLUSIONS
    ckpt = tmp_path / "conformer_test.pth"
    torch.save({"model_state_dict": mdl.state_dict(), "vocab": vocab, "arch": arch}, ckpt)

    stream = GraphV3StreamAdapter(weights_path=ckpt, device="cpu")
    # Also test automatic upconversion from 164-D frames + custom matcher
    rng = np.random.default_rng(7)
    clip_164 = rng.normal(0.0, 0.15, size=(16, 164)).astype(np.float32)
    clip_164[:, 146] = 1.0  # right-hand flag
    pred, toks, st_probs, enc = stream.predict_stream(clip_164, dynamic_only=True, confidence_threshold=0.3)
    assert pred.is_known_sign is True
    assert pred.label == "umbrella"
    assert enc is not None and enc.shape == (16, 128)
    assert st_probs.shape == (16, 3)

    # Custom sign few-shot prototype matcher
    custom_dir = tmp_path / "custom"
    custom_dir.mkdir()
    np.savez_compressed(custom_dir / "custom_namaskar_1.npz", features=clip_164, label="namaskar")
    matcher = GraphV3CustomSignMatcher(stream_adapter=stream, processed_dir=custom_dir)
    match = matcher.match_sequence(clip_164, min_frames=10, threshold=0.80)
    assert match is not None and match[0] == "NAMASKAR" and match[1] >= 0.99


def test_graph_v3_onnx_parity_and_frontend_bundle() -> None:
    import onnx
    import onnxruntime as ort

    onnx_backend = Path("models/weights/setu_graph_static_36class.onnx")
    onnx_frontend = Path("frontend/public/models/setu_graph_static_36class.onnx")
    pth_path = Path("models/weights/setu_graph_static_36class.pth")
    assert onnx_backend.exists()
    assert onnx_frontend.exists()
    onnx.checker.check_model(onnx.load(str(onnx_backend)))

    adapter = GraphV3StaticAdapter(weights_path=pth_path, device="cpu")
    sess = ort.InferenceSession(str(onnx_backend), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(99)
    batch = rng.normal(0.0, 0.25, size=(12, 648)).astype(np.float32)
    batch[:, 644] = 1.0
    batch[:, 647] = 1.0
    with torch.no_grad():
        py_z, py_d, py_v, _ = adapter.model.forward_all(torch.from_numpy(batch))
    ort_z, ort_d, ort_v = sess.run(None, {"features_648d": batch})
    assert float(np.max(np.abs(py_z.numpy() - ort_z))) < 1e-4
    assert float(np.max(np.abs(py_d.numpy() - ort_d))) < 1e-4
    assert float(np.max(np.abs(py_v.numpy() - ort_v))) < 1e-4
    assert np.array_equal(np.argmax(py_z.numpy(), axis=1), np.argmax(ort_z, axis=1))


def test_ws_unified_conformer_restored_colliding_and_custom_sign() -> None:
    from unittest.mock import patch
    from fastapi.testclient import TestClient
    import cv2

    from backend.app.main import app
    from backend.app.services.pipeline_manager import pipeline
    from backend.app.services.vision.landmarks import HolisticLandmarkerResult
    from models.adapters.sequence_lstm import ISLSequencePrediction
    from tests.test_unified_continuous import _vec126_to_holistic_hands

    rs = np.load("data/processed/realsign_dualhand_126d.npz", allow_pickle=True)
    a_idx = np.where((rs["y"] == list(rs["classes"]).index("A")) & (rs["splits"] == "test"))[0][0]
    vec_a = rs["X"][a_idx]
    ok, buf = cv2.imencode(".jpg", np.zeros((480, 640, 3), dtype=np.uint8))
    assert ok
    jpeg = buf.tobytes()

    current_hl = [_vec126_to_holistic_hands(vec_a, dx=0.0)]
    bird_pred = (
        ISLSequencePrediction(
            label="bird",
            confidence=0.88,
            is_known_sign=True,
            probabilities={"bird": 0.88, "no_sign": 0.04},
            top_3=[("bird", 0.88)],
            raw_class_idx=1,
        ),
        ["bird"],
        np.zeros((10, 3), dtype=np.float32),
        np.zeros((10, 224), dtype=np.float32),
    )

    with TestClient(app) as client:
        assert pipeline.graph_static_adapter is not None
        assert pipeline.graph_stream_adapter is not None
        cat = {m["id"]: m for m in client.get("/api/v1/models").json()["models"]}
        assert cat["unified"]["graph_v3_ready"] is True
        assert cat["unified"]["conformer_ctc_ready"] is True
        assert cat["unified"]["colliding_exclusions_count"] == 0

        # 1. Restored colliding dynamic word ('bird' in STATIC_COLLIDING_DYNAMIC_EXCLUSIONS) emits cleanly
        with patch("backend.app.websocket.ws_frame._detect_holistic", side_effect=lambda _: current_hl[0]), \
             patch("backend.app.websocket.ws_frame._detect_hands", return_value=None), \
             patch("backend.app.websocket.ws_frame._detect_face_84d", return_value=None), \
             patch.object(pipeline.graph_stream_adapter, "predict_stream", return_value=bird_pred):
            with client.websocket_connect("/api/v1/ws/recognize") as ws:
                for step in range(9):
                    current_hl[0] = _vec126_to_holistic_hands(vec_a, dx=0.03 * step)
                    ws.send_bytes(jpeg)
                    ws.receive_json()
                resps = []
                for _ in range(3):
                    ws.send_bytes(jpeg)
                    resps.append(ws.receive_json())
                assert any(r["unified_branch"] == "dynamic" and r["label"] == "bird" for r in resps)

        # 2. Custom sign fallback path executes without ISLSequencePrediction signature error
        no_match = (
            pipeline.graph_stream_adapter._empty_prediction(),
            [],
            np.zeros((10, 3), dtype=np.float32),
            np.zeros((10, 224), dtype=np.float32),
        )
        with patch("backend.app.websocket.ws_frame._detect_holistic", side_effect=lambda _: current_hl[0]), \
             patch("backend.app.websocket.ws_frame._detect_hands", return_value=None), \
             patch("backend.app.websocket.ws_frame._detect_face_84d", return_value=None), \
             patch.object(pipeline.graph_stream_adapter, "predict_stream", return_value=no_match), \
             patch.object(pipeline.graph_custom_matcher, "match_sequence", return_value=("CUSTOM_GREET", 0.94)):
            with client.websocket_connect("/api/v1/ws/recognize") as ws:
                for step in range(11):
                    current_hl[0] = _vec126_to_holistic_hands(vec_a, dx=0.025 * step)
                    ws.send_bytes(jpeg)
                    ws.receive_json()
                cust_resps = []
                for _ in range(3):
                    ws.send_bytes(jpeg)
                    cust_resps.append(ws.receive_json())
                assert any(r["label"] == "CUSTOM_GREET" and r["unified_branch"] == "dynamic" for r in cust_resps)
