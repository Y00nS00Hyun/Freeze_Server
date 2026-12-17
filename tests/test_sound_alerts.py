"""라즈베리파이 오디오 → (가짜) YAMNet·Whisper → 앱·ESP32 로 가는 경로 테스트.

실제 app.py 의 FastAPI 앱에 /ws/app, /ws/esp32, /ws/audio 를 연결하고 오디오를 보낸다.
모델만 가짜이고 yamnet_module·whisper_module·runtime·audio_ws 의 판정 로직은 실제 코드가 돈다.
"""
import asyncio
import math
import struct
import sys

import numpy as np
import pytest

import fakes
import runtime
from asgi_ws import freeze_connections

SR = 16000


def tone(seconds=0.2, amplitude=3000.0, freq=440.0):
    """16 kHz mono int16 PCM. 기본 진폭이면 약 -24 dBFS."""
    t = np.arange(int(SR * seconds)) / SR
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype("<i2").tobytes()


def raw_frame(amplitude=3000.0):
    """헤더 없는 RAW 프레임: 200 ms = 6400 바이트(README 의 라즈베리파이 전송 형식). 방향 정보 없음."""
    return tone(0.2, amplitude)


def aiod_frame(direction, amplitude=3000.0, seq=1):
    """방향이 들어 있는 바이너리 프레임: b'AIOD' + seq, ts_ms, direction, flags, ch 헤더 + PCM."""
    header = struct.pack("<4sIIhBB", b"AIOD", seq, 0, direction, 0, 1)
    return header + tone(0.2, amplitude)


def is_yamnet_event(message):
    return message.get("type") == "event" and message.get("source") == "yamnet"


def test_siren_reaches_app_and_esp32_vibration(freeze_app):
    fakes.STATE.yamnet_scores = {"Siren": 0.9}

    async def scenario():
        async with freeze_connections(freeze_app) as (app_ws, esp_ws, audio):
            await audio.send_bytes(aiod_frame(direction=90))
            event = await app_ws.wait_for(is_yamnet_event)
            vibrate = await esp_ws.wait_for(lambda m: m.get("t") == "vibrate")
            danger = await esp_ws.wait_for(lambda m: m.get("t") == "danger")
            return event, vibrate, danger

    event, vibrate, danger = asyncio.run(scenario())
    assert (event["event"], event["label"], event["direction"]) == ("danger", "사이렌", 90)
    assert event["ms"] > 0
    assert vibrate["angle"] == 90 and vibrate["ms"] > 0
    assert danger["dir"] == 90 and danger["dang"] is True


def test_safe_sound_does_not_vibrate(freeze_app):
    fakes.STATE.yamnet_scores = {"Speech": 0.8, "Siren": 0.03, "Fire alarm": 0.02}

    async def scenario():
        async with freeze_connections(freeze_app) as (app_ws, esp_ws, audio):
            await audio.send_bytes(aiod_frame(direction=90))
            event = await app_ws.wait_for(is_yamnet_event)
        return event, esp_ws.drain()  # 연결을 모두 닫은 뒤(오디오 처리가 끝난 뒤) ESP32 가 받은 것

    event, esp_messages = asyncio.run(scenario())
    assert (event["event"], event["label"], event["ms"]) == ("info", "safe", 0)
    assert [m["t"] for m in esp_messages] == ["hello"]


def test_keyword_speech_reaches_app_as_text(freeze_app):
    fakes.STATE.yamnet_scores = {"Speech": 0.85}
    fakes.STATE.whisper_text = "불이야 도와줘"
    # WhisperAccumulator 는 프레임마다 AUDIO_SLICE_SEC 씩 쌓아 WHISPER_INTERVAL 에 이르면 Whisper 를 부른다
    frames = math.ceil(runtime.WHISPER_INTERVAL / runtime.AUDIO_SLICE_SEC)

    async def scenario():
        async with freeze_connections(freeze_app) as (app_ws, esp_ws, audio):
            # 각도 메시지를 한 번도 보내지 않은 상태에서 말소리만 보낸다
            for _ in range(frames):
                await audio.send_bytes(raw_frame())
            return await app_ws.wait_for(lambda m: m.get("source") == "whisper")

    message = asyncio.run(scenario())
    assert message["event"] == "whisper_hit"
    assert message["transcript"] == "불이야 도와줘"


def test_angle_message_sets_vibration_direction(freeze_app):
    """각도 메시지로 받은 방향이 방향 정보 없는 오디오의 진동 방향이 된다."""
    fakes.STATE.yamnet_scores = {"Siren": 0.9}

    async def scenario():
        async with freeze_connections(freeze_app) as (app_ws, esp_ws, audio):
            await audio.send_json({"type": "angle", "dir_deg": 270})
            await audio.send_bytes(raw_frame())
            return await esp_ws.wait_for(lambda m: m.get("t") == "vibrate")

    vibrate = asyncio.run(scenario())
    assert vibrate["angle"] == 270


@pytest.mark.parametrize(
    ("direction", "expected"),
    [(-1, -1), (-90, -1), (None, -1), ("?", -1), (0, 0), (90, 90), (359, 359), (360, 0), (450, 90)],
)
def test_norm_direction_keeps_unknown_as_minus_one(direction, expected):
    """음수(방향 모름)는 -1 로 두고, 0 이상은 0~359 로 맞춘다."""
    assert runtime._norm_direction(direction) == expected


def test_unknown_direction_goes_to_app_as_minus_one_and_esp32_uses_fallback(freeze_app, monkeypatch):
    """방향을 모르면 앱에는 -1 을 보내고, ESP32 진동은 ANGLE_FALLBACK 방향으로 낸다."""
    monkeypatch.setattr(runtime, "ANGLE_FALLBACK", 180)  # 기본값 0 과 구분되는 값
    fakes.STATE.yamnet_scores = {"Siren": 0.9}

    async def scenario():
        async with freeze_connections(freeze_app) as (app_ws, esp_ws, audio):
            await audio.send_bytes(raw_frame())  # 방향 정보 없는 RAW 프레임, 각도 메시지도 보내지 않음
            event = await app_ws.wait_for(is_yamnet_event)
            vibrate = await esp_ws.wait_for(lambda m: m.get("t") == "vibrate")
            danger = await esp_ws.wait_for(lambda m: m.get("t") == "danger")
            return event, vibrate, danger

    event, vibrate, danger = asyncio.run(scenario())
    assert (event["event"], event["direction"], event["angle"]) == ("danger", -1, -1)
    assert vibrate["angle"] == 180
    assert danger["dir"] == 180


def test_quiet_siren_below_dbfs_floor_does_not_vibrate(freeze_app):
    """YAMNet 이 위험으로 판정해도 -50 dBFS 보다 작은 소리는 진동하지 않는다."""
    fakes.STATE.yamnet_scores = {"Siren": 0.9}

    async def scenario():
        async with freeze_connections(freeze_app) as (app_ws, esp_ws, audio):
            await audio.send_bytes(aiod_frame(direction=90, amplitude=20.0))  # 약 -67 dBFS
            event = await app_ws.wait_for(is_yamnet_event)
        return event, esp_ws.drain()

    event, esp_messages = asyncio.run(scenario())
    assert event["dbfs"] < -50
    assert (event["event"], event["label"], event["ms"]) == ("info", "사이렌", 0)
    assert [m["t"] for m in esp_messages] == ["hello"]


def test_vibration_continues_when_app_hub_import_fails(freeze_app, monkeypatch):
    """앱 허브를 가져오지 못하면 앱 전송만 건너뛰고 ESP32 진동은 그대로 나간다."""
    monkeypatch.setitem(sys.modules, "routes.routes_ws.utils", None)  # 이 import 가 실패하게 만든다
    fakes.STATE.yamnet_scores = {"Siren": 0.9}

    async def scenario():
        async with freeze_connections(freeze_app) as (app_ws, esp_ws, audio):
            await audio.send_bytes(aiod_frame(direction=90))
            vibrate = await esp_ws.wait_for(lambda m: m.get("t") == "vibrate")
        return vibrate, app_ws.drain()

    vibrate, app_messages = asyncio.run(scenario())
    assert vibrate["angle"] == 90
    assert app_messages == []
