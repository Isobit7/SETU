"""Regression tests for CORS tightening, model readiness, lazy loading, WS modularization, and matrix metadata."""

from __future__ import annotations

import os
import pytest
from fastapi.testclient import TestClient

from backend.app.api.security import reset_rate_limiter
from backend.app.main import app
from backend.app.services.model_matrices import scan_and_generate_model_matrices
from backend.app.services.pipeline_manager import pipeline
from backend.app.websocket.recognize import MAX_WS_FRAME_BYTES
from backend.app.websocket.ws_common import VALID_MODELS, normalize_model_name


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_cors_blocks_unknown_origin_and_allows_local_vite(client):
    allowed = client.options(
        "/health",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:5173"

    blocked = client.options(
        "/health",
        headers={
            "Origin": "https://untrusted.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert blocked.headers.get("access-control-allow-origin") is None


def test_pipeline_centralized_ownership_and_real_model_catalog(client):
    assert pipeline.unified_dynamic is not None and pipeline.unified_dynamic.is_loaded
    assert pipeline.numerals_classifier is not None
    # Deferred heavy optional models should stay unloaded at default startup
    if os.getenv("SETU_EAGER_LOAD_DETECTOR", "0") not in ("1", "true", "yes"):
        assert pipeline.object_detector is None

    res = client.get("/api/v1/models")
    assert res.status_code == 200
    by_id = {m["id"]: m for m in res.json()["models"]}

    assert by_id["isl_numerals"]["classes_count"] == 10
    assert by_id["isl_numerals"]["is_ready"] is True
    assert "isl_hindi_vowels" not in by_id
    assert by_id["dynamic_unified"]["classes_count"] == 287
    assert by_id["dynamic_unified"]["is_ready"] is True
    assert by_id["isl_mvp"]["is_ready"] is True


def test_ws_model_normalization():
    assert normalize_model_name("dynamic_master") == "dynamic_unified"
    assert normalize_model_name("digits") == "isl_numerals"
    assert normalize_model_name("vowels", fallback="") not in VALID_MODELS
    assert normalize_model_name("unknown_xyz", fallback="") not in VALID_MODELS


def test_onnx_matrices_have_real_params_and_companion_metrics():
    master = scan_and_generate_model_matrices()
    models = master["models"]
    for onnx_id in ("realsign_multisigner", "isl_numerals"):
        assert onnx_id in models
        entry = models[onnx_id]
        assert entry["total_parameters"] > 20000
        assert "test_accuracy" in entry["evaluation_metrics"]
        assert "macro_f1" in entry["evaluation_metrics"]


def test_optional_api_key_enforcement_when_configured(client, monkeypatch):
    reset_rate_limiter()
    # Unset -> frictionless local access on write/refresh endpoints
    monkeypatch.delenv("SETU_API_KEY", raising=False)
    res_open = client.post("/api/v1/dataset/feedback", json={"label": "A", "user_consent": False})
    assert res_open.status_code == 200

    # Configured -> reject missing/wrong key, accept X-API-Key or Bearer token
    monkeypatch.setenv("SETU_API_KEY", "setu-secret-test-key")
    for path, body in (
        ("/api/v1/dataset/feedback", {"label": "A", "user_consent": False}),
        ("/api/v1/dataset/record_sample", {"label": ""}),
        ("/api/v1/models/matrices/refresh", {}),
    ):
        assert client.post(path, json=body).status_code == 401
        assert client.post(path, json=body, headers={"X-API-Key": "wrong"}).status_code == 401

    assert (
        client.post(
            "/api/v1/dataset/feedback",
            json={"label": "A", "user_consent": False},
            headers={"X-API-Key": "setu-secret-test-key"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/v1/dataset/feedback",
            json={"label": "B", "user_consent": False},
            headers={"Authorization": "Bearer setu-secret-test-key"},
        ).status_code
        == 200
    )


def test_write_rate_limit_blocks_excessive_bursts(client, monkeypatch):
    reset_rate_limiter()
    monkeypatch.delenv("SETU_API_KEY", raising=False)
    monkeypatch.setenv("SETU_WRITE_RATE_LIMIT", "2")
    assert client.post("/api/v1/dataset/feedback", json={"label": "A", "user_consent": False}).status_code == 200
    assert client.post("/api/v1/dataset/feedback", json={"label": "B", "user_consent": False}).status_code == 200
    blocked = client.post("/api/v1/dataset/feedback", json={"label": "C", "user_consent": False})
    assert blocked.status_code == 429
    assert "retry-after" in blocked.headers
    reset_rate_limiter()


def test_websocket_rejects_oversized_frame_and_unauthorized_handshake(client, monkeypatch):
    monkeypatch.delenv("SETU_API_KEY", raising=False)
    with client.websocket_connect("/api/v1/ws/recognize") as ws:
        ws.send_bytes(b"\xFF" * (MAX_WS_FRAME_BYTES + 1))
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "payload_too_large"

    monkeypatch.setenv("SETU_API_KEY", "ws-secret-123")
    with pytest.raises(Exception):
        with client.websocket_connect("/api/v1/ws/recognize"):
            pass
    with client.websocket_connect("/api/v1/ws/recognize?api_key=ws-secret-123") as ws:
        ws.send_text('{"action": "reset"}')
        ack = ws.receive_json()
        assert ack["type"] == "info"
