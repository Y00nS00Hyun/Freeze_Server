"""설정 수정 확인: .env 적용 순서(app.py), Whisper 연산 타입 기본값(whisper_module.py)."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import fakes

REPO = Path(__file__).resolve().parent.parent
TESTS = Path(__file__).resolve().parent


def test_dotenv_settings_are_applied(tmp_path):
    """app.py 옆 .env 의 값이 각 모듈이 import 시점에 읽는 설정에 반영돼야 한다.

    실제 app.py 를 임시 폴더에 복사해 옆에 .env 를 두고 새 파이썬 프로세스에서 실행한다.
    저장소의 .env 는 읽지도 건드리지도 않는다.
    """
    shutil.copy(REPO / "app.py", tmp_path / "app.py")
    (tmp_path / ".env").write_text(
        "VIBRATE_MS=777\nWHISPER_COMPUTE=float32\nFOCUS_WINDOW_MS=1234\n", encoding="utf-8"
    )
    script = textwrap.dedent(f"""
        import json, runpy, sys
        sys.path[:0] = [{str(TESTS)!r}, {str(REPO)!r}]
        import fakes
        fakes.install()
        runpy.run_path({str(tmp_path / "app.py")!r})
        import runtime, whisper_module
        from routes.routes_ws import config
        print(json.dumps({{
            "VIBRATE_MS": runtime.VIBRATE_MS,
            "WHISPER_COMPUTE": whisper_module.COMPUTE_TYPE,
            "FOCUS_WINDOW_MS": config.FOCUS_WINDOW_MS,
        }}))
    """)
    env = {k: v for k, v in os.environ.items() if k not in ("VIBRATE_MS", "WHISPER_COMPUTE", "FOCUS_WINDOW_MS")}
    env["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(
        [sys.executable, "-c", script], cwd=tmp_path, env=env,
        capture_output=True, text=True, encoding="utf-8", timeout=120,
    )
    assert result.returncode == 0, result.stderr
    values = json.loads(result.stdout.strip().splitlines()[-1])
    assert values == {"VIBRATE_MS": 777, "WHISPER_COMPUTE": "float32", "FOCUS_WINDOW_MS": 1234}


def load_fresh_whisper_module(monkeypatch, *, cuda, env):
    """whisper_module.py 를 별도 모듈로 새로 실행해 import 시점 설정을 본다(다른 테스트에 영향 없음)."""
    for key in ("WHISPER_COMPUTE", "WHISPER_COMPUTE_FAST"):
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(fakes.STATE, "cuda", cuda)
    name = "whisper_module_under_test"
    spec = importlib.util.spec_from_file_location(name, REPO / "whisper_module.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("cuda", "env", "expected"),
    [
        pytest.param(False, {}, ("int8", "int8"), id="cpu-default"),
        pytest.param(True, {}, ("int8_float16", "int8_float16"), id="gpu-default"),
        pytest.param(False, {"WHISPER_COMPUTE": "float32"}, ("float32", "float32"), id="cpu-env"),
        pytest.param(True, {"WHISPER_COMPUTE": "int8"}, ("int8", "int8"), id="gpu-env"),
        pytest.param(False, {"WHISPER_COMPUTE_FAST": "int8_float32"}, ("int8", "int8_float32"), id="cpu-env-fast"),
        pytest.param(False, {"WHISPER_COMPUTE": "int8_float16"}, ("int8_float16", "int8_float16"), id="cpu-env-kept"),
    ],
)
def test_whisper_compute_type_default_and_env(monkeypatch, cuda, env, expected):
    module = load_fresh_whisper_module(monkeypatch, cuda=cuda, env=env)
    assert (module.COMPUTE_TYPE, module.COMPUTE_TYPE_FAST) == expected


def test_whisper_default_compute_type_loads_model_on_cpu(monkeypatch):
    """GPU 없는 서버에서 기본값으로 모델을 불러도 ValueError 가 나지 않아야 한다(가짜 모델은 CTranslate2 규칙을 따름)."""
    module = load_fresh_whisper_module(monkeypatch, cuda=False, env={})
    assert module._get_model_final().compute_type == "int8"
    assert module._get_model_live().compute_type == "int8"
