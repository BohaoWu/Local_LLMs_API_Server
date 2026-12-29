"""带优先级调度的 Ollama 网关。

请求 -> 用密钥识别用户 -> 包装成 LLMRequest -> 按优先级排队、分配 GPU -> 转发给该卡的 Ollama（支持流式）

环境变量：
  OLLAMA_BACKENDS   每张 GPU 一个 Ollama 实例，格式 <GPU UUID>=<地址>,...，由 entrypoint.sh 生成；
                    第一个实例同时处理模型列表等不需要排队的请求
  USERS_FILE        密钥定义文件，默认 /root/Local_LLMs_API_Server/users.yaml
  KEY_STATS_FILE    密钥使用指标文件，默认 /root/Local_LLMs_API_Server/api_key_stats.json
  LOG_DIR           请求日志目录，每天一个文件，默认 /root/Local_LLMs_API_Server/log
  MAX_CONCURRENCY   每张 GPU 同时执行的推理请求数，默认 1，应与 OLLAMA_NUM_PARALLEL 一致
  GPU_MAX_MEMORY_OTHERS  别人占用的显存（MiB）低于此值才算空闲，默认 1024
  GPU_MAX_UTILIZATION    别人的 GPU 利用率（%）低于此值才算空闲，默认 10
  GPU_BUSY_WAIT     所有 GPU 都被别人占用时，推理请求最多排队等待的秒数，仍没有卡可用就返回 503；0 为立即返回，默认 60
  MAX_ACTIVE_GPUS   同一时刻最多占用的 GPU 数（推理和微调合计），默认 1
  MODEL_MIN_DWELL   一张卡换上新模型后至少连续服务的秒数，减少来回换模型，0 为关闭，默认 60，见 gateway/scheduler.py
  MAX_QUEUE_WAIT    推理请求最长排队时间（秒），超时返回 503，默认 300
  MAX_REQUEST_SECONDS  单次推理最长执行时间（秒，不含排队），超时断开上游，默认 900
  MAX_OUTPUT_TOKENS    单次推理最多生成的 token 数，没传时补上，超过时压到此值，默认 8192
  PUBLIC_URL        对外访问地址（如 http://<主机名>:8000），取自仓库根目录 .env；未设置时为 http://localhost:8000
  MANUAL_DIR        用户手册所在目录，默认仓库的 docs/，见 gateway/manual.py
  微调相关的环境变量见 finetune/__init__.py

私有模型：名称以 ft- 开头的是微调模型，只有所有者能在模型列表中看到、调用和查看；
其他人访问时一律当作模型不存在（404），不暴露模型是否存在。
"""
import asyncio
import contextlib
import json
import logging
import os
import re
import struct
import time

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.background import BackgroundTask

from finetune import config as ft_config
from finetune.api import make_router as make_finetune_router, model_endpoints
from finetune.manager import FinetuneManager
from finetune.store import Store as FinetuneStore

from .api_keys import APIKey, APIKeyStore
from .context import (
    EMBED_PATHS, PRECHECK_PATHS, ContextLimits, embed_inputs, embed_request, exceeded_response, is_embed_exceeded,
    max_embed_tokens, max_tokens_of, openai_embeddings, parse_exceeded, precheck_request,
)
from .llm_request import LLMRequest
from .llms import LLMs
from .manual import make_router as make_manual_router
from .request_log import RequestLogger, RequestLogMiddleware
from .gpus import GPUMonitor
from .scheduler import GPUBackend, GPUQueryError, NoGPUAvailable, PriorityScheduler

logging.basicConfig(level=logging.INFO, format="[gateway %(asctime)s] %(levelname)s %(message)s")
log = logging.getLogger("gateway")
logging.getLogger("httpx").setLevel(logging.WARNING)

OLLAMA_BACKENDS = os.environ.get("OLLAMA_BACKENDS", "")
USERS_FILE = os.environ.get("USERS_FILE", "/root/Local_LLMs_API_Server/users.yaml")
KEY_STATS_FILE = os.environ.get("KEY_STATS_FILE", "/root/Local_LLMs_API_Server/api_key_stats.json")
LOG_DIR = os.environ.get("LOG_DIR", "/root/Local_LLMs_API_Server/log")
STATS_SAVE_INTERVAL = 10
MAX_CONCURRENCY = int(os.environ.get("MAX_CONCURRENCY", "1"))
PUBLIC_URL = (os.environ.get("PUBLIC_URL") or "http://localhost:8000").rstrip("/")
GPU_MAX_MEMORY_OTHERS = int(os.environ.get("GPU_MAX_MEMORY_OTHERS", "1024"))
GPU_MAX_UTILIZATION = int(os.environ.get("GPU_MAX_UTILIZATION", "10"))
GPU_BUSY_WAIT = float(os.environ.get("GPU_BUSY_WAIT", "60"))
MAX_QUEUE_WAIT = float(os.environ.get("MAX_QUEUE_WAIT", "300"))
MAX_ACTIVE_GPUS = int(os.environ.get("MAX_ACTIVE_GPUS", "1"))
MODEL_MIN_DWELL = float(os.environ.get("MODEL_MIN_DWELL", "60"))
MAX_REQUEST_SECONDS = float(os.environ.get("MAX_REQUEST_SECONDS", "900"))
MAX_OUTPUT_TOKENS = int(os.environ.get("MAX_OUTPUT_TOKENS", "8192"))
RETRY_AFTER_SECONDS = "30"

# 需要排队的推理接口
QUEUED_PATHS = {
    "api/generate",
    "api/chat",
    "api/embed",
    "api/embeddings",
    "v1/chat/completions",
    "v1/completions",
    "v1/embeddings",
}
# 模型管理接口，由 model_sync 负责，不对外开放
BLOCKED_PATHS = {"api/pull", "api/push", "api/create", "api/copy", "api/delete", "api/blobs"}
# 允许直接转发的 POST 接口。Ollama 的其他 POST 接口（/v1/responses、/v1/messages 等）会绕过排队和超长检查，不开放
UNQUEUED_POST_PATHS = {"api/show"}
# 不转发给上游的请求头
HOP_HEADERS = {"host", "authorization", "x-api-key", "content-length", "connection", "transfer-encoding"}

api_keys = APIKeyStore(USERS_FILE, KEY_STATS_FILE)
request_logger = RequestLogger(LOG_DIR)


def _make_backends(spec: str) -> list[GPUBackend]:
    backends = []
    for item in filter(None, (s.strip() for s in spec.split(","))):
        uuid, _, url = item.partition("=")
        client = httpx.AsyncClient(base_url=url, timeout=httpx.Timeout(None, connect=10))
        backends.append(GPUBackend(uuid=uuid, url=url, client=client))
    if not backends:
        raise RuntimeError("OLLAMA_BACKENDS 为空，应由 entrypoint.sh 设置")
    return backends


backends = _make_backends(OLLAMA_BACKENDS)
gpu_monitor = GPUMonitor(GPU_MAX_MEMORY_OTHERS, GPU_MAX_UTILIZATION)
scheduler = PriorityScheduler(backends, gpu_monitor, MAX_CONCURRENCY, MAX_ACTIVE_GPUS, MODEL_MIN_DWELL, GPU_BUSY_WAIT)
# 不需要排队的请求（模型列表、健康检查等）交给第一个实例，各实例共用同一个模型目录
client = backends[0].client
llms = LLMs(client)
context_limits = ContextLimits(client)
ft_store = FinetuneStore(ft_config.FINETUNE_DIR / "finetune.db")
ft_manager = FinetuneManager(ft_store, scheduler, gpu_monitor)


async def _save_stats_periodically() -> None:
    while True:
        await asyncio.sleep(STATS_SAVE_INTERVAL)
        api_keys.save_stats()


@contextlib.asynccontextmanager
async def lifespan(_: FastAPI):
    log.info("对外地址：%s，模型列表：%s/llms_list", PUBLIC_URL, PUBLIC_URL)
    if not os.environ.get("PUBLIC_URL"):
        log.warning("没有设置 PUBLIC_URL（仓库根目录 .env），返回给用户的链接和手册里的地址都是 %s", PUBLIC_URL)
    log.info("GPU 后端：%s", ", ".join(f"{b.uuid}={b.url}" for b in backends))
    if MODEL_MIN_DWELL >= MAX_QUEUE_WAIT:
        log.warning("MODEL_MIN_DWELL（%g）不小于 MAX_QUEUE_WAIT（%g），等着换模型的请求会排队超时", MODEL_MIN_DWELL, MAX_QUEUE_WAIT)
    if GPU_BUSY_WAIT >= MAX_QUEUE_WAIT:
        log.warning("GPU_BUSY_WAIT（%g）不小于 MAX_QUEUE_WAIT（%g），所有卡都被别人占用时会先排队超时", GPU_BUSY_WAIT, MAX_QUEUE_WAIT)
    await scheduler.detect_loaded_models()
    tasks = [
        asyncio.create_task(_save_stats_periodically()),
        asyncio.create_task(scheduler.run_dispatcher()),
        asyncio.create_task(ft_manager.run()),
    ]
    yield
    for task in tasks:
        task.cancel()
    await ft_manager.shutdown()
    api_keys.save_stats()
    request_logger.close()
    for b in backends:
        await b.client.aclose()


app = FastAPI(title="Local LLMs API Gateway", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
app.add_middleware(RequestLogMiddleware, logger=request_logger)


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def _busy(message: str) -> JSONResponse:
    """暂时无法处理：带 Retry-After，提示客户端退避后重试。"""
    return JSONResponse({"error": message}, status_code=503, headers={"Retry-After": RETRY_AFTER_SECONDS})


def _authenticate(request: Request, llm_call: bool = False, key: str | None = None) -> APIKey | None:
    """支持 Authorization: Bearer <key>（OpenAI 兼容）和 X-API-Key: <key>。通过后计入使用次数。
    key 是调用方用其他方式取得的密钥（如 /manual 的 HTTP Basic）。"""
    key = key or request.headers.get("x-api-key")
    auth = request.headers.get("authorization", "")
    if not key and auth.lower().startswith("bearer "):
        key = auth[7:].strip()
    api_key = api_keys.get(key) if key else None
    if api_key:
        api_keys.record_request(api_key, llm_call=llm_call)
        request.state.api_key = api_key
    return api_key


# ---- 私有模型（微调模型）访问控制 ----

def _ft_name(model: str) -> str | None:
    """模型名是微调模型时返回规范化名称（小写、去掉仓库前缀、补 :latest），否则返回 None。"""
    short = model.strip().lower().rsplit("/", 1)[-1]
    if not short.startswith(ft_config.FT_PREFIX):
        return None
    return short if ":" in short else f"{short}:latest"


def _model_visible(model: str, api_key: APIKey) -> bool:
    """非微调模型所有人可见；微调模型只有所有者可见。"""
    name = _ft_name(model)
    if name is None:
        return True
    rec = ft_store.get_model(name)
    return rec is not None and rec["owner"] == api_key.id


def _models_in_request(path: str, body: bytes) -> list[str]:
    """请求中涉及的模型名：JSON body 的 model/name/source/destination，以及 /v1/models/<模型> 路径。"""
    names = []
    if path.startswith("v1/models/"):
        names.append(path.removeprefix("v1/models/"))
    try:
        payload = json.loads(body) if body else None
    except ValueError:
        payload = None
    if isinstance(payload, dict):
        names += [v for k in ("model", "name", "source", "destination") if isinstance(v := payload.get(k), str)]
    return names


def _model_not_found(model: str) -> JSONResponse:
    return _error(404, f"model '{model}' not found")


# 返回模型列表的接口，结果要去掉别人的微调模型：路径 -> (列表字段, 模型名字段)
FILTERED_LISTS = {"api/tags": ("models", "name"), "v1/models": ("data", "id"), "api/ps": ("models", "name")}
# 模型列表每次请求都现查 Ollama，同时禁止浏览器和中间代理缓存，保证看到的是最新的
NO_CACHE = {"Cache-Control": "no-store"}


async def _forward_filtered(request: Request, path: str, api_key: APIKey) -> Response:
    list_field, name_field = FILTERED_LISTS[path]
    try:
        resp = await client.get(f"/{path}", params=request.query_params, timeout=30)
    except httpx.HTTPError as e:
        return _error(502, f"upstream error: {e}")
    try:
        data = resp.json()
    except ValueError:
        return Response(resp.content, status_code=resp.status_code, media_type=resp.headers.get("content-type"))
    if isinstance(data, dict) and isinstance(data.get(list_field), list):
        data[list_field] = [m for m in data[list_field] if _model_visible(str(m.get(name_field, "")), api_key)]
    return JSONResponse(data, status_code=resp.status_code, headers=NO_CACHE)


def _strip_keep_alive(body: bytes) -> bytes:
    """去掉客户端自带的 keep_alive，统一使用 OLLAMA_KEEP_ALIVE，防止模型长期占用显存。"""
    try:
        payload = json.loads(body) if body else None
    except ValueError:
        return body
    if not isinstance(payload, dict) or "keep_alive" not in payload:
        return body
    del payload["keep_alive"]
    return json.dumps(payload, ensure_ascii=False).encode()


def _clamp_tokens(params: dict, keys: tuple[str, ...]) -> None:
    """把 params 中的 token 上限压到 MAX_OUTPUT_TOKENS，一个都没传时补上 keys[0]。负数在 Ollama 里表示不限制。"""
    present = [k for k in keys if params.get(k) is not None]
    for key in present:
        value = params[key]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if value < 0 or value > MAX_OUTPUT_TOKENS:
                params[key] = MAX_OUTPUT_TOKENS
    if not present:
        params[keys[0]] = MAX_OUTPUT_TOKENS


def _limit_tokens(path: str, body: bytes) -> bytes:
    """限制生成长度：模型停不下来时，Ollama 默认要生成到上下文的 10 倍才结束，会长时间占住 GPU。
    原生接口同时带上 truncate=false，输入超长时报错而不是截断（/v1 不支持，见 _precheck）。
    embedding 不生成，只给 /api/embed 加 truncate=false；/api/embeddings 本来就不截断。"""
    if path in EMBED_PATHS and path != "api/embed":
        return body
    try:
        payload = json.loads(body) if body else None
    except ValueError:
        return body
    if not isinstance(payload, dict):
        return body
    if path == "api/embed":
        payload["truncate"] = False
    elif path.startswith("v1/"):
        _clamp_tokens(payload, ("max_tokens", "max_completion_tokens"))
    else:
        options = payload.setdefault("options", {})
        if not isinstance(options, dict):
            return body  # 格式错误交给 Ollama 报错
        _clamp_tokens(options, ("num_predict",))
        payload["truncate"] = False
    return json.dumps(payload, ensure_ascii=False).encode()


class QueueTimeout(Exception):
    """排队超过 MAX_QUEUE_WAIT。"""


class UpstreamTimeout(Exception):
    """推理执行超过 MAX_REQUEST_SECONDS。"""


async def _abandon(acquire: asyncio.Task) -> None:
    """放弃排队。取消的同时可能刚好分到卡，这时 cancel() 不起作用，要把名额还回去。"""
    acquire.cancel()
    with contextlib.suppress(asyncio.CancelledError, NoGPUAvailable, GPUQueryError):
        scheduler.release(await acquire, ok=False)


async def _wait_for_slot(req: LLMRequest, request: Request) -> GPUBackend | None:
    """排队等待分配 GPU；客户端在排队期间断开则放弃排队，返回 None。
    所有 GPU 被别人占用超过 GPU_BUSY_WAIT 秒时抛出 NoGPUAvailable，排队超时抛出 QueueTimeout。"""
    acquire = asyncio.create_task(scheduler.acquire(req))
    while True:
        done, _ = await asyncio.wait({acquire}, timeout=1)
        if done:
            return acquire.result()
        if await request.is_disconnected():
            await _abandon(acquire)
            log.info("客户端排队时断开 %r", req)
            request.state.disconnected = True
            return None
        if req.waited > MAX_QUEUE_WAIT:
            await _abandon(acquire)
            log.info("排队超时 %r", req)
            raise QueueTimeout()


# token 用量在响应末尾：Ollama 的 prompt_eval_count/eval_count，OpenAI 兼容接口的 usage。
# JSON 字符串里的引号会被转义，模型输出的文本不会匹配这些模式。
_USAGE_PATTERNS = {
    "prompt_tokens": re.compile(rb'"(?:prompt_eval_count|prompt_tokens)"\s*:\s*(\d+)'),
    "completion_tokens": re.compile(rb'"(?:eval_count|completion_tokens)"\s*:\s*(\d+)'),
}
USAGE_TAIL_BYTES = 4096


def _record_usage(request: Request, tail: bytes) -> None:
    for field, pattern in _USAGE_PATTERNS.items():
        matches = pattern.findall(tail)
        if matches:
            setattr(request.state, field, int(matches[-1]))


async def _send_upstream(
    request: Request, upstream_client: httpx.AsyncClient, upstream_req: httpx.Request, deadline: float | None
) -> httpx.Response | None:
    """发送请求并等待响应头；客户端断开时放弃并返回 None，超过 deadline 时抛出 UpstreamTimeout。
    非流式请求要等全部生成完才有响应头，这段时间必须主动检查，放弃时取消发送，关闭连接让 Ollama 停止生成。"""
    send = asyncio.create_task(upstream_client.send(upstream_req, stream=True))
    try:
        while True:
            done, _ = await asyncio.wait({send}, timeout=1)
            if done:
                return send.result()
            if await request.is_disconnected():
                request.state.disconnected = True
                return None
            if deadline is not None and time.monotonic() > deadline:
                raise UpstreamTimeout()
    finally:
        if not send.done():
            send.cancel()
            # 取消的同时可能刚好收到响应，要关闭它
            with contextlib.suppress(asyncio.CancelledError, httpx.HTTPError):
                await (await send).aclose()


async def _forward(
    request: Request, path: str, body: bytes, on_finish=None, upstream_client: httpx.AsyncClient = client,
    record_usage: bool = False, timeout: float | None = None, started: float | None = None,
) -> Response:
    """转发请求并以流式返回响应。on_finish(ok) 在响应结束或客户端断开时调用，ok 表示模型确实处理了请求；
    本函数抛出异常时不保证调用过，由调用方处理。
    record_usage 时从响应末尾取 token 用量写入请求日志（OpenAI 流式响应默认不带用量，记为空）。
    timeout 是从 started（默认现在）算起的总时限（秒），响应已开始后超时只能中断连接。"""
    finished = False
    deadline = (started or time.monotonic()) + timeout if timeout is not None else None

    async def finish(ok: bool | None = None) -> None:
        nonlocal finished
        if finished:
            return
        finished = True
        try:
            await upstream.aclose()
        finally:
            if on_finish:
                on_finish(upstream.status_code < 400 if ok is None else ok)

    # 用原始字节转发：httpx 只能把 str 按 ASCII 编码，头里有中文等字符时会抛异常
    headers = [(k, v) for k, v in request.headers.raw if k.decode("latin-1").lower() not in HOP_HEADERS]
    upstream_req = upstream_client.build_request(
        request.method, f"/{path}", params=request.query_params, headers=headers, content=body
    )
    try:
        upstream = await _send_upstream(request, upstream_client, upstream_req, deadline)
    except UpstreamTimeout:
        if on_finish:
            on_finish(False)
        log.warning("推理超时 /%s，超过 %gs，已断开上游", path, timeout)
        return _error(504, f"request timeout: generation exceeded {timeout:g}s")
    except httpx.HTTPError as e:
        if on_finish:
            on_finish(False)
        log.error("上游请求失败 /%s：%s", path, e)
        return _error(502, f"upstream error: {e}")
    if upstream is None:
        if on_finish:
            on_finish(False)
        log.info("客户端断开，已取消上游请求 /%s", path)
        return Response(status_code=499)
    # 超长错误改写成统一的 400；旧接口 /api/embeddings 超长时返回的是 500
    if record_usage and (upstream.status_code == 400 or (upstream.status_code == 500 and path in EMBED_PATHS)):
        exceeded, embed_exceeded = None, False
        try:
            content = await upstream.aread()
            exceeded = parse_exceeded(content)
            embed_exceeded = path in EMBED_PATHS and is_embed_exceeded(content)
        except httpx.HTTPError as e:
            return _error(502, f"upstream error: {e}")
        finally:
            await finish(bool(exceeded) or embed_exceeded)  # 能数出 token 说明模型已加载
        if exceeded:
            return _too_long(request, path, *exceeded)
        if embed_exceeded:
            return await _embed_too_long(request, path)
        return Response(content, status_code=upstream.status_code, media_type=upstream.headers.get("content-type"))

    async def stream():
        completed = False
        tail = b""
        chunks = upstream.aiter_raw()
        try:
            while True:
                remaining = None if deadline is None else deadline - time.monotonic()
                try:
                    chunk = await asyncio.wait_for(anext(chunks), remaining)
                except StopAsyncIteration:
                    break
                except TimeoutError:
                    # 响应头已发出，无法再改状态码；抛异常让连接中断，客户端才知道内容不完整
                    log.warning("推理超时 /%s，超过 %gs，已断开上游", path, timeout)
                    raise UpstreamTimeout() from None
                if record_usage:
                    tail = (tail + chunk)[-USAGE_TAIL_BYTES:]
                yield chunk
            completed = True
            if record_usage and "content-encoding" not in upstream.headers:
                _record_usage(request, tail)
        finally:
            if not completed:
                request.state.disconnected = True
            # 客户端断开时这里会被取消，关闭上游连接让 Ollama 停止生成
            await finish()

    resp_headers = {k: v for k, v in upstream.headers.items() if k.lower() not in HOP_HEADERS}
    return StreamingResponse(
        stream(), status_code=upstream.status_code, headers=resp_headers, background=BackgroundTask(finish)
    )


def _too_long(request: Request, path: str, tokens: int | None, limit: int) -> Response:
    model = request.state.model
    log.info("输入超长，已拒绝：用户 %s，模型 %s，%s > %d", request.state.api_key.name, model, tokens or "?", limit)
    request.state.prompt_tokens = tokens
    return exceeded_response(path, model, tokens, limit)


async def _embed_too_long(request: Request, path: str) -> Response:
    """embedding 接口超长：Ollama 不给 token 数，上下文长度自己查。"""
    return _too_long(request, path, None, await context_limits.get(request.state.model or "", minus_system=False))


async def _check_upstream(
    request: Request, backend: GPUBackend, path: str, native_path: str, native: dict, started: float
) -> tuple[int, bytes] | Response | None:
    """发送预检用的原生请求，返回 (状态码, 响应体)；超时、客户端断开时返回响应，连不上时返回 None（照常转发）。"""
    try:
        resp = await _send_upstream(
            request, backend.client, backend.client.build_request("POST", native_path, json=native),
            started + MAX_REQUEST_SECONDS,
        )
        if resp is None:
            return Response(status_code=499)
        try:
            return resp.status_code, await resp.aread()
        finally:
            await resp.aclose()
    except UpstreamTimeout:
        return _error(504, f"request timeout: generation exceeded {MAX_REQUEST_SECONDS:g}s")
    except httpx.HTTPError as e:
        log.warning("超长预检失败 /%s：%s", path, e)
        return None


async def _precheck(request: Request, path: str, body: bytes, backend: GPUBackend, started: float) -> Response | None:
    """/v1 请求的超长检查（见 context.py），要在已分到的卡上进行。返回响应时不再转发：超长、超时、客户端断开，
    或者 /v1/embeddings 已经用原生接口算好了结果。返回 None 时照常转发。"""
    if path == "v1/embeddings":
        return await _precheck_embeddings(request, body, backend, started)
    if path not in PRECHECK_PATHS:
        return None
    try:
        payload = json.loads(body)
        if max_tokens_of(payload) <= await context_limits.get(payload["model"]):
            return None
        check = precheck_request(path, payload)
    except (ValueError, KeyError, TypeError, AttributeError):
        return None  # 格式错误交给 Ollama 报错
    if check is None:
        return None
    result = await _check_upstream(request, backend, path, *check, started)
    if not isinstance(result, tuple):
        return result
    status, content = result
    exceeded = parse_exceeded(content) if status == 400 else None
    return _too_long(request, path, *exceeded) if exceeded else None


async def _precheck_embeddings(request: Request, body: bytes, backend: GPUBackend, started: float) -> Response | None:
    """/v1/embeddings 可能超长时改用 /api/embed（truncate=false）计算：超长返回 400，放得下直接返回转换后的结果。"""
    path = "v1/embeddings"
    try:
        payload = json.loads(body)
        inputs = embed_inputs(payload)
        if inputs is None or max_embed_tokens(inputs) <= await context_limits.get(payload["model"], minus_system=False):
            return None
    except (ValueError, KeyError, TypeError, AttributeError):
        return None
    result = await _check_upstream(request, backend, path, "/api/embed", embed_request(payload, inputs), started)
    if not isinstance(result, tuple):
        return result
    status, content = result
    if status == 400 and is_embed_exceeded(content):
        return await _embed_too_long(request, path)
    if status != 200:
        return None  # 其他错误交给正式请求，由 Ollama 按 OpenAI 格式报错
    try:
        converted = openai_embeddings(json.loads(content), payload)
    except (ValueError, KeyError, TypeError, struct.error):
        return None
    request.state.prompt_tokens = converted["usage"]["prompt_tokens"]
    return JSONResponse(converted)


@app.get("/health")
async def health() -> Response:
    """实际可用性检查，无需密钥：GPU 状态查询失败时返回 503（GET / 只说明 ollama 进程还活着）。"""
    status = await gpu_monitor.status()
    if gpu_monitor.error is not None:
        return JSONResponse({"status": "gpu_error", "error": gpu_monitor.error}, status_code=503)
    return JSONResponse({
        "status": "ok", "gpus": len(status), "running": scheduler.running, "waiting": scheduler.waiting,
    })


@app.get("/llms_list")
async def llms_list(request: Request) -> Response:
    """返回当前可用的 LLM 列表。"""
    if _authenticate(request) is None:
        return _error(401, "invalid or missing API key")
    try:
        await llms.refresh()
    except httpx.HTTPError as e:
        log.error("获取模型列表失败：%s", e)
        return _error(502, f"upstream error: {e}")
    api_key = request.state.api_key
    return JSONResponse(
        {"llms": [m for m in llms.to_list() if _model_visible(m["name"], api_key)]}, headers=NO_CACHE
    )


@app.get("/key_info")
async def key_info(request: Request) -> Response:
    """返回当前密钥的信息和使用指标（不含明文密钥）。"""
    api_key = _authenticate(request)
    if api_key is None:
        return _error(401, "invalid or missing API key")
    return JSONResponse(api_key.to_dict())


# ---- 用户手册 ----

app.include_router(make_manual_router(_authenticate, PUBLIC_URL))


# ---- 微调 ----

app.include_router(make_finetune_router(_authenticate, ft_store, ft_manager, PUBLIC_URL))


def _ft_model_info(rec: dict) -> dict:
    job = ft_store.get_job(rec["job_id"]) or {}
    return {
        "name": rec["name"],
        "base": rec["base"],
        "format": rec["format"],
        "created_at": rec["created_at"],
        "job_id": rec["job_id"],
        "hyperparameters": job.get("hyperparameters"),
        "progress": job.get("progress"),
        "endpoints": model_endpoints(PUBLIC_URL, rec["name"]),
    }


@app.get("/ft")
async def ft_list(request: Request) -> Response:
    """自己的微调模型列表。"""
    api_key = _authenticate(request)
    if api_key is None:
        return _error(401, "invalid or missing API key")
    return JSONResponse({"models": [_ft_model_info(m) for m in ft_store.list_models(api_key.id)]})


@app.api_route("/ft/{model}", methods=["GET", "DELETE"])
async def ft_model(model: str, request: Request) -> Response:
    """GET 查看微调模型信息；DELETE 删除（同时从 ollama 删除）。仅所有者。"""
    api_key = _authenticate(request)
    if api_key is None:
        return _error(401, "invalid or missing API key")
    name = _ft_name(model)
    rec = ft_store.get_model(name) if name else None
    if rec is None or rec["owner"] != api_key.id:
        return _model_not_found(model)
    if request.method == "GET":
        return JSONResponse(_ft_model_info(rec))
    try:
        resp = await client.request("DELETE", "/api/delete", json={"model": name}, timeout=60)
    except httpx.HTTPError as e:
        return _error(502, f"upstream error: {e}")
    if resp.status_code not in (200, 404):
        return _error(502, f"ollama delete failed: {resp.text}")
    ft_store.delete_model(name)
    log.info("用户 %s 删除微调模型 %s", api_key.name, name)
    return JSONResponse({"id": name, "object": "model", "deleted": True})


@app.post("/ft/{model}/{path:path}")
async def ft_infer(model: str, path: str, request: Request) -> Response:
    """微调模型的专用调用接口：请求体里的 model 一律替换成 URL 中的模型，仅所有者可调用。
    OpenAI SDK 用法：OpenAI(base_url=f"{PUBLIC_URL}/ft/<模型名>/v1", api_key=<密钥>)。"""
    path = path.rstrip("/")
    if path not in QUEUED_PATHS:
        return _error(404, f"unsupported path /{path}, available: {', '.join(sorted(QUEUED_PATHS))}")
    api_key = _authenticate(request, llm_call=True)
    if api_key is None:
        return _error(401, "invalid or missing API key")
    name = _ft_name(model)
    rec = ft_store.get_model(name) if name else None
    if rec is None or rec["owner"] != api_key.id:
        return _model_not_found(model)
    try:
        payload = json.loads(await request.body() or b"{}")
        assert isinstance(payload, dict)
    except (ValueError, AssertionError):
        return _error(400, "request body must be a JSON object")
    payload["model"] = name
    return await _infer(request, path, json.dumps(payload, ensure_ascii=False).encode(), api_key)


async def _infer(request: Request, path: str, body: bytes, api_key: APIKey) -> Response:
    """推理请求：按优先级排队，分配空闲 GPU 后转发。"""
    path = path.rstrip("/")
    body = _limit_tokens(path, _strip_keep_alive(body))
    req = LLMRequest.from_http(api_key, request.method, path, body)
    request.state.model = req.model
    request.state.queued = True
    request.state.blocked = req.blocked  # 同一个 dict，排队期间由调度器填写
    try:
        backend = await _wait_for_slot(req, request)
    except NoGPUAvailable:
        request.state.wait = round(req.waited, 3)
        return _busy("no GPU resources available: all GPUs are in use, please retry later")
    except QueueTimeout:
        request.state.wait = round(req.waited, 3)
        return _busy(f"queue timeout: waited more than {MAX_QUEUE_WAIT:g}s for a GPU, please retry later")
    except GPUQueryError as e:
        request.state.wait = round(req.waited, 3)
        return JSONResponse(
            {"error": f"GPU error: {e}. The server cannot access its GPUs; please contact the administrator.",
             "code": "gpu_error"},
            status_code=500,
        )
    request.state.wait = round(req.waited, 3)
    if backend is None:
        return Response(status_code=499)
    request.state.gpu = backend.index
    log.info("执行 %r 于 %r，等待 %.1fs", req, backend, req.waited)
    started = time.monotonic()
    released = False

    def release(ok: bool) -> None:
        nonlocal released
        if not released:
            released = True
            scheduler.release(backend, ok)

    try:
        early = await _precheck(request, path, body, backend, started)
        if early is not None:
            release(early.status_code <= 400)  # 200 算好了 embedding，400 输入超长：模型都已加载
            return early
        return await _forward(
            request, path, body, on_finish=release, upstream_client=backend.client,
            record_usage=True, timeout=MAX_REQUEST_SECONDS, started=started,
        )
    except BaseException:
        release(False)
        raise


# 必须放在最后，其余路径都转发给 Ollama
@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS"])
async def proxy(path: str, request: Request) -> Response:
    # 根路径用作健康检查，不需要密钥
    if path == "" and request.method in ("GET", "HEAD"):
        return await _forward(request, path, b"")

    queued = path.rstrip("/") in QUEUED_PATHS
    api_key = _authenticate(request, llm_call=queued)
    if api_key is None:
        return _error(401, "invalid or missing API key")
    if path.rstrip("/") in BLOCKED_PATHS or path.startswith("api/blobs/"):
        return _error(403, "model management is not allowed through the gateway")
    if request.method == "POST" and not queued and path.rstrip("/") not in UNQUEUED_POST_PATHS:
        return _error(404, f"unsupported path /{path}, available: {', '.join(sorted(QUEUED_PATHS))}")

    body = await request.body()
    for model in _models_in_request(path, body):
        if not _model_visible(model, api_key):
            return _model_not_found(model)
    if not queued:
        if request.method == "GET" and path.rstrip("/") in FILTERED_LISTS:
            return await _forward_filtered(request, path.rstrip("/"), api_key)
        return await _forward(request, path, body)
    return await _infer(request, path, body, api_key)
