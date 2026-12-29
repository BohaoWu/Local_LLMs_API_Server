"""网关测试：在进程内调用真实的 gateway.main，Ollama 和 nvidia-smi 用模拟的，不监听端口。

运行：cd src && /opt/gateway-venv/bin/python -m unittest discover -s ../tests -v
"""
import asyncio
import json
import logging
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

_tmp = tempfile.TemporaryDirectory()
TMP = Path(_tmp.name)
(TMP / "users.yaml").write_text("users:\n  - name: tester\n    key: test-key\n    level: THESIS\n")
# main.py 在导入时读取环境变量，必须先设好；全部指向临时目录，不碰真实的密钥、日志和微调数据
with mock.patch.dict(os.environ, {
    "OLLAMA_BACKENDS": "GPU-0=http://ollama-0", "USERS_FILE": str(TMP / "users.yaml"),
    "KEY_STATS_FILE": str(TMP / "stats.json"), "LOG_DIR": str(TMP / "log"), "FINETUNE_DIR": str(TMP / "ft"),
    "CONFIG_FILE": str(TMP / "none.yaml"), "MAX_CONCURRENCY": "1", "MAX_ACTIVE_GPUS": "1", "MODEL_MIN_DWELL": "7",
    "MAX_QUEUE_WAIT": "300", "PUBLIC_URL": "http://gateway",
}):
    from gateway import main
from gateway.gpus import GPUStatus  # noqa: E402

logging.disable(logging.CRITICAL)
BODY = b'{"usage": {"prompt_tokens": 3, "completion_tokens": 2}}'


class GatewayTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.seen = []  # 上游收到的推理请求
        self.delay = 0.0
        self.status = 200
        self.others = 0  # 别人占用的显存（MiB）
        self.backend = main.backends[0]
        self.backend.client = httpx.AsyncClient(base_url="http://ollama-0", transport=httpx.MockTransport(self.ollama))
        main.context_limits._client = self.backend.client
        for patcher in (
            mock.patch.object(main.gpu_monitor, "status", self.gpu_status),
            mock.patch.object(main.scheduler, "_dispatch_lock", asyncio.Lock()),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.client = httpx.AsyncClient(
            base_url="http://gateway", transport=httpx.ASGITransport(main.app, raise_app_exceptions=False),
            headers={"Authorization": "Bearer test-key"},
        )

    async def asyncTearDown(self):
        await self.client.aclose()
        await self.backend.client.aclose()
        self.assertEqual((main.scheduler.running, main.scheduler.waiting), (0, 0), "名额泄漏")

    async def gpu_status(self):
        return {"GPU-0": GPUStatus(0, "GPU-0", self.others, 0, 0)}

    async def ollama(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"model_info": {"general.architecture": "x", "x.context_length": 32768},
                                             "parameters": "num_ctx 32768"})
        self.seen.append(request)
        await asyncio.sleep(self.delay)

        async def body():  # 用 json= 构造的响应已经被读过，网关无法再流式读取
            yield BODY
        return httpx.Response(self.status, content=body())

    def chat(self, model="m:1", **kwargs):
        return self.client.post("/v1/chat/completions", json={"model": model, "messages": []}, **kwargs)

    @staticmethod
    def last_log() -> dict:
        path = max((TMP / "log").glob("*.log"))
        return json.loads(path.read_text().splitlines()[-1])

    def test_dwell_setting_is_used(self):
        self.assertEqual(main.scheduler._min_dwell, 7)

    async def test_log_fields(self):
        resp = await self.chat()
        self.assertEqual((resp.status_code, resp.content), (200, BODY))
        record = self.last_log()
        self.assertEqual((record["gpu"], record["blocked"], record["prompt_tokens"]), (0, None, 3))
        self.delay = 0.2
        await asyncio.gather(self.chat(), self.chat())
        record = self.last_log()
        self.assertEqual(record["blocked"], {"0": ["full"]})
        self.assertGreater(record["wait"], 0.1)

    async def test_waits_while_gpus_taken(self):
        """所有卡都被别人占用时先排队，卡空出来就执行；一直不空出来，等满 GPU_BUSY_WAIT 才返回 503。"""
        self.assertEqual(main.scheduler._busy_wait, 60)
        dispatcher = asyncio.create_task(main.scheduler.run_dispatcher())
        self.addCleanup(dispatcher.cancel)
        with mock.patch.object(main.scheduler, "_busy_wait", 0.5), \
                mock.patch("gateway.scheduler.DISPATCH_INTERVAL", 0.05):
            self.others = 5000
            asyncio.get_running_loop().call_later(0.2, setattr, self, "others", 0)
            self.assertEqual((await self.chat()).status_code, 200)
            self.assertEqual(self.last_log()["blocked"], {"0": ["others_memory"]})
            self.others = 5000
            resp = await self.chat()
            self.assertEqual((resp.status_code, resp.headers["retry-after"]), (503, "30"))
            self.assertGreaterEqual(self.last_log()["wait"], 0.5)

    async def test_failed_request_does_not_confirm_model(self):
        self.status = 404
        self.assertEqual((await self.chat("typo:1")).status_code, 404)
        self.assertEqual((self.backend.confirmed, self.backend.last_model), (False, None))
        self.status = 200
        await self.chat("m:1")
        self.assertEqual((self.backend.confirmed, self.backend.last_model), (True, "m:1"))

    async def test_non_ascii_header(self):
        """请求头里有非 ASCII 字符时照常转发，不会报错并永久占住名额。"""
        value = "浮世絵".encode()
        resp = await self.chat(headers=[(b"x-title", value)])
        self.assertEqual(resp.status_code, 200)
        self.assertIn((b"x-title", value), self.seen[-1].headers.raw)

    async def test_unexpected_error_releases_slot(self):
        with mock.patch.object(main, "_send_upstream", side_effect=ZeroDivisionError):
            self.assertEqual((await self.chat()).status_code, 500)
        self.assertEqual(main.scheduler.running, 0)

    async def test_slot_granted_while_giving_up(self):
        """决定放弃排队的那一刻刚好分到卡，名额要还回去。"""
        req = main.LLMRequest(api_key=next(iter(main.api_keys)), method="POST", path="x", body=b"", model="m:1")
        acquire = asyncio.create_task(main.scheduler.acquire(req))
        await asyncio.wait({acquire})
        self.assertEqual(main.scheduler.running, 1)
        await main._abandon(acquire)
        self.assertEqual(main.scheduler.running, 0)


if __name__ == "__main__":
    unittest.main()
