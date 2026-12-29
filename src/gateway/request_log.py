"""请求日志：每个请求一行 JSON，按天写入 <LOG_DIR>/YYYY-MM-DD.log。

RequestLogMiddleware 包住整个应用，在响应完全发送完（包括流式响应结束、客户端中途断开）后记录，
所以 duration 是请求的完整耗时。处理函数可以通过 request.state 补充字段（用户、模型、排队时间等）。
"""
import json
import logging
import threading
import time
from datetime import datetime
from pathlib import Path

log = logging.getLogger(__name__)


class RequestLogger:
    def __init__(self, log_dir: str):
        self._dir = Path(log_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._date: str | None = None
        self._file = None
        self._lock = threading.Lock()

    def write(self, record: dict) -> None:
        now = datetime.now().astimezone()
        record = {"time": now.isoformat(timespec="milliseconds"), **record}
        line = json.dumps(record, ensure_ascii=False) + "\n"
        try:
            with self._lock:
                self._file_for(now.strftime("%Y-%m-%d")).write(line)
                self._file.flush()
        except OSError:
            log.exception("写请求日志失败")

    def _file_for(self, day: str):
        # 跨天时切换到新文件
        if day != self._date or self._file is None:
            if self._file:
                self._file.close()
            self._file = open(self._dir / f"{day}.log", "a", encoding="utf-8")
            self._date = day
        return self._file

    def close(self) -> None:
        with self._lock:
            if self._file:
                self._file.close()
                self._file = None


class RequestLogMiddleware:
    """纯 ASGI 中间件，记录每个 HTTP 请求。"""

    def __init__(self, app, logger: RequestLogger):
        self.app = app
        self.logger = logger

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        start = time.monotonic()
        status = None
        disconnected = False

        async def send_wrapper(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except OSError:
            disconnected = True
            raise
        finally:
            state = scope.get("state") or {}
            client = scope.get("client")
            api_key = state.get("api_key")
            self.logger.write({
                "client": client[0] if client else None,
                "method": scope["method"],
                "path": scope["path"],
                "query": scope.get("query_string", b"").decode() or None,
                "status": status,
                "duration": round(time.monotonic() - start, 3),
                "key_id": api_key.id if api_key else None,
                "user": api_key.name if api_key else None,
                "level": api_key.level.name if api_key else None,
                "model": state.get("model"),
                "queued": state.get("queued"),
                "wait": state.get("wait"),
                "blocked": state.get("blocked") or None,
                "gpu": state.get("gpu"),
                "prompt_tokens": state.get("prompt_tokens"),
                "completion_tokens": state.get("completion_tokens"),
                "disconnected": disconnected or state.get("disconnected") or None,
            })
