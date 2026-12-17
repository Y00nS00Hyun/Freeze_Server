"""테스트용 가짜 모델과 가짜 라이브러리.

실제 모델(YAMNet·Whisper·YOLO)을 내려받지 않도록 모델을 불러오는 라이브러리를 가짜로 바꾸고,
이 저장소가 import 하는 무거운 라이브러리(tensorflow, torch, cv2 등)도 가짜 모듈로 채운다.
가짜 모델이 무엇을 돌려줄지는 테스트가 STATE 로 정한다.
"""
import csv
import socket
import sys
import types

import numpy as np

# 가짜 YAMNet 이 다루는 클래스(AudioSet 표시 이름 일부). 점수 벡터의 열 순서와 같다.
YAMNET_LABELS = ["Speech", "Siren", "Civil defense siren", "Fire alarm", "Music", "Silence"]

# 테스트가 정하는 가짜 모델의 출력과 장치
STATE = types.SimpleNamespace(
    cuda=False,        # 가짜 torch.cuda.is_available(), 가짜 CTranslate2 가 보는 GPU 유무
    yamnet_scores={},  # {YAMNet 라벨: 점수}
    whisper_text="",   # 가짜 Whisper 가 돌려줄 문장
)


def reset_state():
    STATE.cuda = False
    STATE.yamnet_scores = {}
    STATE.whisper_text = ""


def write_yamnet_labels(path):
    """yamnet_module 이 읽는 라벨 CSV(index, mid, display_name)를 만든다."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "mid", "display_name"])
        for i, name in enumerate(YAMNET_LABELS):
            writer.writerow([i, f"/m/fake{i}", name])
    return path


class _Tensor:
    """tf.Tensor 흉내. yamnet_module 은 .numpy() 만 쓴다."""

    def __init__(self, value):
        self._value = value

    def numpy(self):
        return self._value


class FakeYamnet:
    """tensorflow_hub.load(YAMNet 주소) 대신 돌려주는 가짜 모델. 프레임마다 STATE.yamnet_scores 를 낸다."""

    def __call__(self, waveform):
        row = np.zeros(len(YAMNET_LABELS), dtype=np.float32)
        for name, score in STATE.yamnet_scores.items():
            row[YAMNET_LABELS.index(name)] = score
        scores = np.tile(row, (2, 1))  # [frames, classes]
        return _Tensor(scores), _Tensor(np.zeros((2, 1024), np.float32)), _Tensor(np.zeros((2, 64), np.float32))


class FakeWhisperModel:
    """faster_whisper.WhisperModel 대신. 모델 파일을 읽지 않고 STATE.whisper_text 를 돌려준다.

    CTranslate2 처럼 CPU 에서는 float16 계열 연산 타입을 거부한다(ValueError).
    """

    def __init__(self, model_size_or_path, device="auto", compute_type="default", **kwargs):
        self.device = ("cuda" if STATE.cuda else "cpu") if device == "auto" else device
        if self.device == "cpu" and compute_type in ("float16", "int8_float16"):
            raise ValueError(
                f"Requested {compute_type} compute type, but the target device or backend "
                f"do not support efficient {compute_type} computation."
            )
        self.model_size_or_path = model_size_or_path
        self.compute_type = compute_type

    def transcribe(self, audio, **kwargs):
        segments = [types.SimpleNamespace(text=STATE.whisper_text)] if STATE.whisper_text else []
        return iter(segments), types.SimpleNamespace(language=kwargs.get("language"))


class FakeYOLO:
    """ultralytics.YOLO 대신. 가중치 파일을 읽거나 내려받지 않는다."""

    def __init__(self, model_path, *args, **kwargs):
        self.model_path = model_path

    def predict(self, *args, **kwargs):
        raise AssertionError("이 테스트에서는 YOLO 가 호출되면 안 된다")


class FakeVad:
    """webrtcvad.Vad 대신. 모든 프레임을 음성으로 본다."""

    def __init__(self, mode=0):
        self.mode = mode

    def is_speech(self, frame, sample_rate):
        return True


def _module(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    return module


def _unsupported(*args, **kwargs):
    raise NotImplementedError("테스트용 가짜 라이브러리가 지원하지 않는 호출")


def _blocked_request(*args, **kwargs):
    raise RuntimeError("테스트 중에는 HTTP 요청을 보내지 않는다")


_LOOPBACK = {"127.0.0.1", "::1", "localhost"}
_installed = False


def _block_external_connections():
    """루프백이 아닌 주소로의 소켓 연결을 막는다(코드에 적힌 외부 서버 주소 포함)."""
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def check(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6) and address[0] not in _LOOPBACK:
            raise RuntimeError(f"테스트 중 외부 연결 차단: {address!r}")

    def connect(self, address):
        check(self, address)
        return real_connect(self, address)

    def connect_ex(self, address):
        check(self, address)
        return real_connect_ex(self, address)

    socket.socket.connect = connect
    socket.socket.connect_ex = connect_ex


def install():
    """가짜 모듈을 sys.modules 에 넣고 외부 연결을 막는다. 프로젝트 모듈을 import 하기 전에 부른다."""
    global _installed
    if _installed:
        return
    _installed = True
    sys.modules.update({
        "tensorflow": _module(
            "tensorflow",
            float32=np.float32,
            zeros=lambda shape, dtype=np.float32: np.zeros(shape, dtype=dtype),
            convert_to_tensor=_unsupported,
            signal=types.SimpleNamespace(resample=_unsupported),
            audio=types.SimpleNamespace(decode_wav=_unsupported),
        ),
        "tensorflow_hub": _module("tensorflow_hub", load=lambda handle, *args, **kwargs: FakeYamnet()),
        "torch": _module("torch", cuda=types.SimpleNamespace(is_available=lambda: STATE.cuda)),
        "faster_whisper": _module("faster_whisper", WhisperModel=FakeWhisperModel),
        "ultralytics": _module("ultralytics", YOLO=FakeYOLO),
        "webrtcvad": _module("webrtcvad", Vad=FakeVad),
        "cv2": _module("cv2"),
        "requests": _module("requests", post=_blocked_request, get=_blocked_request),
    })
    _block_external_connections()
