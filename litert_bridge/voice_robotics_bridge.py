#!/usr/bin/env python3
"""Local Voice/TTS + Reachy Mini / Robotics Commentary Bridge.

Receives live commentary events from the Flutter Edge AI app (Live Commentator tab)
or Gemma 4 CLI over HTTP/WebSocket, optionally speaks them using local OS TTS
(Windows SAPI, macOS `say`, Linux `espeak-ng`), and broadcasts structured emotion/gesture
commands to connected WebSocket clients (e.g., Reachy Mini SDK adapter or overlay HUD).
"""

from __future__ import annotations

import argparse
import asyncio
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn


class CommentaryEvent(BaseModel):
    text: str
    mood: str = "excited"  # excited | analytical | surprised | calm
    source: str = "flutter_edge_lab"
    speak: bool = True


def _speak_local_tts(text: str) -> bool:
    """Best-effort zero-dependency local OS text-to-speech."""
    sys_name = platform.system()
    cleaned = text.replace('"', " ").replace("'", " ").strip()
    if not cleaned:
        return False
    try:
        if sys_name == "Darwin" and shutil.which("say"):
            subprocess.Popen(["say", cleaned])
            return True
        if sys_name == "Windows":
            ps = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f'$s.Speak("{cleaned}")'
            )
            subprocess.Popen(["powershell", "-NoProfile", "-Command", ps])
            return True
        if shutil.which("espeak-ng"):
            subprocess.Popen(["espeak-ng", cleaned])
            return True
        if shutil.which("espeak"):
            subprocess.Popen(["espeak", cleaned])
            return True
    except Exception:
        return False
    return False


# Reachy Mini antenna & head gesture presets mapped from Gemma 4 commentary mood
REACHY_GESTURES: dict[str, dict[str, Any]] = {
    "excited": {"antennas_deg": [45, -45], "head_pitch_deg": -8, "head_yaw_deg": 12, "duration_s": 0.45},
    "surprised": {"antennas_deg": [65, 65], "head_pitch_deg": -15, "head_yaw_deg": 0, "duration_s": 0.35},
    "analytical": {"antennas_deg": [15, -5], "head_pitch_deg": 6, "head_yaw_deg": -10, "duration_s": 0.8},
    "calm": {"antennas_deg": [0, 0], "head_pitch_deg": 0, "head_yaw_deg": 0, "duration_s": 0.9},
}


def create_bridge_app(enable_tts: bool = False) -> FastAPI:
    app = FastAPI(title="Gemma 4 Voice & Reachy Mini Commentary Bridge")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    clients: set[WebSocket] = set()
    history: list[dict[str, Any]] = []

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "tts_enabled": enable_tts,
            "connected_robots_or_overlays": len(clients),
            "events_received": len(history),
        }

    @app.post("/commentary")
    async def post_commentary(event: CommentaryEvent) -> dict[str, Any]:
        gesture = REACHY_GESTURES.get(event.mood, REACHY_GESTURES["calm"])
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "text": event.text,
            "mood": event.mood,
            "source": event.source,
            "reachy_mini_command": gesture,
        }
        history.append(record)
        if len(history) > 100:
            history.pop(0)

        spoken = False
        if enable_tts and event.speak:
            spoken = await asyncio.to_thread(_speak_local_tts, event.text)

        dead: list[WebSocket] = []
        for ws in clients:
            try:
                await ws.send_json(record)
            except Exception:
                dead.append(ws)
        for ws in dead:
            clients.discard(ws)

        return {"delivered_to": len(clients), "spoken": spoken, "record": record}

    @app.websocket("/ws/reachy")
    async def ws_reachy(ws: WebSocket) -> None:
        await ws.accept()
        clients.add(ws)
        try:
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            clients.discard(ws)

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="Gemma 4 Live Commentary TTS & Reachy Mini Bridge")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--tts", action="store_true", help="Lokális OS TTS felolvasás bekapcsolása")
    args = parser.parse_args()

    app = create_bridge_app(enable_tts=args.tts)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
