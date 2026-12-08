"""
SETU — WebSocket Real-Time ISL Recognition Entrypoint
Connects client video streams to ws_frame (inference/debouncing) and ws_control (JSON commands).
"""

from __future__ import annotations

import asyncio
import logging
from typing import Optional

from fastapi import WebSocket, WebSocketDisconnect

from backend.app.api.security import is_websocket_authorized
from backend.app.services.pipeline_manager import pipeline
from backend.app.websocket.ws_common import RecognitionSessionState, normalize_model_name
from backend.app.websocket.ws_control import handle_control_text
from backend.app.websocket.ws_frame import (
    check_subtitle_collision,
    get_positioning_guidance,
    process_video_frame,
    serialize_landmarks,
)
from models.adapters.dynamic_unified import UnifiedDynamicAdapter
from models.adapters.include import StreamingIncludeAdapter

logger = logging.getLogger("setu.backend.ws")
MAX_WS_FRAME_BYTES = 2 * 1024 * 1024  # 2 MB hard cap per binary JPEG frame

__all__ = [
    "websocket_recognize",
    "serialize_landmarks",
    "check_subtitle_collision",
    "get_positioning_guidance",
]


async def websocket_recognize(
    websocket: WebSocket,
    model: Optional[str] = None,
    threshold: Optional[float] = None,
) -> None:
    """Low-latency WebSocket endpoint for live camera frames and streaming predictions."""
    if not is_websocket_authorized(websocket):
        await websocket.close(code=1008, reason="Unauthorized")
        return

    await websocket.accept()
    if not pipeline.is_ready:
        try:
            pipeline.load()
        except Exception as e:
            await websocket.send_json({
                "type": "error",
                "message": f"Pipeline initialization failed: {e}",
            })
            await websocket.close()
            return

    active_model = normalize_model_name(model or "unified")
    streaming_include = (
        StreamingIncludeAdapter(service=pipeline.include_service)
        if pipeline.include_service is not None
        else None
    )
    unified_dynamic_clf = pipeline.unified_dynamic or UnifiedDynamicAdapter.get_instance()

    client_threshold: Optional[float] = None
    if threshold is not None:
        try:
            client_threshold = max(0.10, min(0.95, float(threshold)))
        except (ValueError, TypeError):
            client_threshold = None

    state = RecognitionSessionState(
        active_model=active_model,
        streaming_include=streaming_include,
        client_threshold=client_threshold,
    )

    logger.info("Client connected to SETU recognition WebSocket. Active model: %s", state.active_model)
    loop = asyncio.get_running_loop()

    try:
        while True:
            message = await websocket.receive()

            if "bytes" in message and message["bytes"]:
                # Drain queued stale frames while honoring any interleaved control messages
                while True:
                    try:
                        next_msg = await asyncio.wait_for(websocket.receive(), timeout=0.0002)
                        if "bytes" in next_msg and next_msg["bytes"]:
                            message = next_msg
                        elif "text" in next_msg and next_msg["text"]:
                            await handle_control_text(state, websocket, next_msg["text"])
                    except (asyncio.TimeoutError, TimeoutError):
                        break

                frame_bytes = message["bytes"]
                if len(frame_bytes) > MAX_WS_FRAME_BYTES:
                    await websocket.send_json({
                        "type": "error",
                        "code": "payload_too_large",
                        "message": f"Frame payload exceeds {MAX_WS_FRAME_BYTES // (1024 * 1024)} MB limit.",
                    })
                    continue

                await process_video_frame(state, websocket, frame_bytes, loop, unified_dynamic_clf)

            elif "text" in message and message["text"]:
                await handle_control_text(state, websocket, message["text"])

    except (WebSocketDisconnect, RuntimeError):
        logger.info("WebSocket disconnected normally.")
    except Exception as e:
        logger.error("WebSocket session error: %s", e)
    finally:
        state.rolling_features.clear()
        state.gesture_sequence_buffer.clear()
        state.gesture_hand_centers.clear()
        if state.streaming_include is not None:
            state.streaming_include.reset()
        state.accumulator.reset()
