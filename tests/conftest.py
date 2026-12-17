"""FREEZE 서버 테스트 공통 준비.

- YAMNet·Whisper·YOLO 모델은 내려받지 않고 tests/fakes.py 의 가짜로 바꾼다.
- 루프백이 아닌 주소로의 연결은 막는다(코드에 적힌 외부 서버 주소 포함).
- 개발자 PC 의 환경변수·.env 가 결과를 바꾸지 않도록, 동작에 영향을 주는 설정은 지우고 코드 기본값으로 시험한다.
- 파일 출력(clips, uploads, last_in.wav)은 임시 폴더로 보낸다.
"""
import asyncio
import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import fakes  # noqa: E402

BEHAVIOR_ENV = (
    "VIBRATE_MS", "VIBRATE_DEBOUNCE_MS", "DISABLE_DEBOUNCE", "DEFAULT_ESP32_ID", "MIRROR_EVENTS_TO_ESP",
    "ESP_COMPAT_KEYS", "AUDIO_SLICE_SEC", "WHISPER_INTERVAL", "OVERLAP_SEC", "DBFS_GATE",
    "SPEECH_GATE_CONF", "SPEECH_RAW_GATE_CONF", "WHISPER_ASYNC", "WS_TOPIC", "ANGLE_FALLBACK",
    "DANGER_COOLDOWN_MS", "EDGE_TRIGGER_DANGER", "DANGER_MIN_CONF", "ANGLE_BUCKET_DEG", "USE_WEBRTCVAD",
    "DANGER_T_SIREN", "DANGER_T_ALARM", "DANGER_THRESH", "CAT_THRESH", "CAT_FLOOR", "FRAME_AGG", "TOPK",
    "YAMNET_HUB_URL", "WHISPER_TRIGGER_ONLY", "WHISPER_COMPUTE", "WHISPER_COMPUTE_FAST", "WHISPER_KEYWORDS",
    "WHISPER_CAPTURE_TRIGGERS", "WHISPER_DBFS_GATE", "WHISPER_MIN_DUR_SECS", "WHISPER_LIVE_PARTIAL",
    "FOCUS_HOTWORDS", "FOCUS_WINDOW_MS", "AUDIO_WS_DEFAULT_MODE", "SAVE_AUDIO", "BASE_URL",
)

_TMP = Path(tempfile.mkdtemp(prefix="freeze-tests-"))
atexit.register(shutil.rmtree, _TMP, ignore_errors=True)

for _key in BEHAVIOR_ENV:
    os.environ.pop(_key, None)
os.environ.update({
    "OUTPUT_DIR": str(_TMP / "clips"),
    "UPLOAD_DIR": str(_TMP / "uploads"),
    "TFHUB_CACHE_DIR": str(_TMP / "tfhub"),
    "YAMNET_LABELS_CSV": str(fakes.write_yamnet_labels(_TMP / "yamnet_labels.csv")),
    # camera_module 은 주소에 '<APP>' 가 있으면 업로드하지 않는다(연결 차단과 별개로 한 번 더 막음)
    "APP_SNAPSHOT_URL": "<APP>",
    "APP_VIDEO_URL": "<APP>",
})
fakes.install()

# 개발자 PC 의 .env 가 결과를 바꾸지 않도록 앱을 import 하는 동안만 load_dotenv 를 끈다.
# (.env 가 적용되는지는 test_settings.py 가 별도 프로세스에서 확인한다)
import dotenv  # noqa: E402

_real_load_dotenv = dotenv.load_dotenv
dotenv.load_dotenv = lambda *args, **kwargs: False
try:
    import app as freeze_app_module  # noqa: E402
finally:
    dotenv.load_dotenv = _real_load_dotenv

import routes.routes_ws.audio_ws as audio_ws_module  # noqa: E402
import routes.routes_ws.utils as ws_utils  # noqa: E402
import runtime  # noqa: E402
import whisper_module  # noqa: E402

_AUDIO_STATE_DEFAULTS = {
    "last_direction": -1, "last_group_label": "", "last_group_conf": 0.0,
    "last_raw_idx": -1, "last_raw_label": "", "last_raw_conf": 0.0,
    "last_energy_rms": 0.0, "last_dbfs": -120.0, "last_transcript": "", "last_updated_ms": 0,
}


@pytest.fixture
def freeze_app():
    return freeze_app_module.app


@pytest.fixture(autouse=True)
def fresh_state():
    """테스트끼리 영향을 주지 않도록 진동 가드·연결 목록·오디오/Whisper 상태를 초기화한다."""
    fakes.reset_state()
    runtime._last_vibrate_ts = 0
    runtime._last_danger_ts = 0
    runtime._last_danger_key = None
    runtime.esp32_conns.clear()
    ws_utils._app_clients.clear()
    for name, value in _AUDIO_STATE_DEFAULTS.items():
        setattr(audio_ws_module, name, value)
    audio_ws_module._focus_until_ms = 0
    audio_ws_module._audio_ring = bytearray()
    audio_ws_module._last_ring_at_ms = 0
    whisper_module._EVENT = whisper_module._EventCapture()
    whisper_module._model_final = None
    whisper_module._model_live = None
    whisper_module._LAST_HASH, whisper_module._LAST_AT = "", 0.0
    # asyncio.Lock 은 처음 경합한 이벤트 루프에 묶이므로, 테스트마다(asyncio.run 마다) 새로 만든다
    runtime.state_lock = audio_ws_module.state_lock = asyncio.Lock()
    runtime.send_lock = asyncio.Lock()
    ws_utils._app_lock = asyncio.Lock()
    audio_ws_module._focus_lock = asyncio.Lock()
