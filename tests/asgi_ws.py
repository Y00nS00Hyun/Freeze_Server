"""FastAPI 앱에 ASGI 로 직접 붙는 테스트용 WebSocket 클라이언트.

소켓이나 별도 스레드 없이, 테스트와 같은 이벤트 루프에서 실제 라우팅과 핸들러를 실행한다.
메시지를 기다릴 때는 제한 시간을 둬서 수정 전 코드에서도 테스트가 멈추지 않고 실패한다.
"""
import asyncio
import json
from contextlib import asynccontextmanager

WAIT_SEC = 5.0


class WsClient:
    def __init__(self, app, path, query=""):
        self.app = app
        self.path = path
        self.query = query
        self.received = []  # 받은 JSON 메시지 전부(기다리는 동안 지나간 것 포함)
        self._to_app = asyncio.Queue()
        self._from_app = asyncio.Queue()
        self._task = None

    async def connect(self):
        scope = {
            "type": "websocket",
            "asgi": {"version": "3.0"},
            "scheme": "ws",
            "http_version": "1.1",
            "path": self.path,
            "raw_path": self.path.encode(),
            "root_path": "",
            "query_string": self.query.encode(),
            "headers": [(b"host", b"testserver")],
            "client": ("127.0.0.1", 50000),
            "server": ("testserver", 80),
            "subprotocols": [],
            "state": {},
        }
        self._task = asyncio.create_task(self.app(scope, self._to_app.get, self._from_app.put))
        await self._to_app.put({"type": "websocket.connect"})
        message = await asyncio.wait_for(self._from_app.get(), WAIT_SEC)
        assert message["type"] == "websocket.accept", f"{self.path} 연결 실패: {message}"

    async def send_bytes(self, data):
        await self._to_app.put({"type": "websocket.receive", "bytes": data})

    async def send_json(self, obj):
        await self._to_app.put({"type": "websocket.receive", "text": json.dumps(obj)})

    def _take(self, message):
        if message.get("type") == "websocket.send" and message.get("text"):
            obj = json.loads(message["text"])
            self.received.append(obj)
            return obj
        return None

    async def wait_for(self, predicate, timeout=WAIT_SEC):
        """predicate 를 만족하는 JSON 메시지를 받을 때까지 기다린다."""

        async def next_match():
            while True:
                obj = self._take(await self._from_app.get())
                if obj is not None and predicate(obj):
                    return obj

        try:
            return await asyncio.wait_for(next_match(), timeout)
        except TimeoutError:
            raise AssertionError(
                f"{self.path}: {timeout:.0f}초 안에 기대한 메시지가 오지 않음. 받은 메시지: {self.received}"
            ) from None

    def drain(self):
        """지금까지 받은 JSON 메시지를 모두 돌려준다(기다리지 않는다)."""
        while not self._from_app.empty():
            self._take(self._from_app.get_nowait())
        return list(self.received)

    async def close(self):
        if self._task is None:
            return
        await self._to_app.put({"type": "websocket.disconnect", "code": 1000})
        try:
            await asyncio.wait_for(self._task, WAIT_SEC)
        except Exception as e:  # 핸들러 종료 문제가 원래 실패 원인을 가리지 않도록 기록만 한다
            self._task.cancel()
            print(f"[test] {self.path} 핸들러 종료 중 예외: {e!r}")


@asynccontextmanager
async def freeze_connections(app):
    """앱(/ws/app?topic=public), ESP32(/ws/esp32, 기본 id), 오디오(/ws/audio) 순서로 연결한다.

    끝나면 오디오 → ESP32 → 앱 순서로 닫는다. 오디오 핸들러가 끝날 때까지 기다리므로,
    닫은 뒤에 ESP32·앱이 받은 메시지를 보면 그 오디오의 처리 결과가 모두 들어 있다.
    """
    app_ws = WsClient(app, "/ws/app", "topic=public")
    esp_ws = WsClient(app, "/ws/esp32")
    audio = WsClient(app, "/ws/audio")
    opened = []
    try:
        for ws in (app_ws, esp_ws, audio):
            await ws.connect()
            opened.append(ws)
        await esp_ws.wait_for(lambda m: m.get("t") == "hello")
        yield app_ws, esp_ws, audio
    finally:
        for ws in reversed(opened):
            await ws.close()
