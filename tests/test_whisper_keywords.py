"""Whisper 기본 키워드 판정 테스트.

(가짜) Whisper 가 돌려준 문장이 실제 whisper_module 의 후처리·키워드 매칭을 거쳐
어떤 키워드로 걸리는지(hits) 확인한다. hits 가 있으면 앱에 whisper_hit 이벤트가 나간다.
"""
import io
import wave

import numpy as np
import pytest

import fakes
import whisper_module

SR = 16000


def speech_wav(seconds=1.0, amplitude=3000.0):
    """Whisper 에 넘길 16 kHz mono WAV. 무음 판정(-55 dBFS)에 걸리지 않을 크기."""
    t = np.arange(int(SR * seconds)) / SR
    pcm = (amplitude * np.sin(2 * np.pi * 440.0 * t)).astype("<i2").tobytes()
    bio = io.BytesIO()
    with wave.open(bio, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm)
    return bio.getvalue()


@pytest.mark.parametrize(
    ("text", "expected_hits"),
    [
        ("불편해", []),
        ("불러줘", []),
        ("불고기 먹자", []),
        ("불이야", ["불이야"]),
        ("불났어요", ["불났"]),
        ("불 났어", ["불 났"]),
        ("불이 났어요", ["불이 났"]),
        ("불이났어요", ["불이났"]),
        ("불이 나갔어", []),  # 전등이 꺼졌다는 뜻
        ("화재 발생했어요", ["화재"]),
        ("화재입니다 모두 나가세요", ["화재"]),
    ],
)
def test_fire_keyword_hits_only_fire_phrases(text, expected_hits):
    """'불'로 시작하는 일상 표현은 걸리지 않고, 불이 났다거나 화재라고 말하는 문장만 걸린다."""
    fakes.STATE.whisper_text = text
    result = whisper_module.transcribe_audio(speech_wav())
    assert result["text"] == text
    assert result["hits"] == expected_hits
