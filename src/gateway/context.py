"""超长输入检查：输入超过模型的上下文长度时返回 400，而不是让 Ollama 悄悄丢掉前面的内容。

Ollama 默认会截断：单条超长时只留最后约半个窗口（任务说明、system 提示会丢），多轮对话则从最早的消息开始整条丢。
- 原生接口（/api/chat、/api/generate）：网关强制带上 truncate=false，由 Ollama 返回 400，这里只改写错误信息。
- /v1 接口不支持这个参数，转发前先把请求换成等价的原生请求预检（只生成 1 个 token）。超长时 Ollama 数完 token 就拒绝，
  不会计算；没超长时算好的 prompt 留在缓存里，随后的正式请求直接复用。
  一个 token 至少对应 1 个字节，所以按字节数算肯定放得下的请求（大多数）不用预检。
- embedding 接口：/api/embed 默认也截断，网关同样强制 truncate=false；旧接口 /api/embeddings 不截断，
  但超长时返回 500，网关改成 400。/v1/embeddings 同样不支持这个参数，可能超长时改用 /api/embed（truncate=false）计算，
  超长就拒绝，放得下就把结果转成 OpenAI 格式直接返回（与 Ollama 自己的转换相同），不用再算一遍。
  这几个接口超长时 Ollama 只说超长、不给 token 数，所以错误里没有 prompt_tokens。
"""
import base64
import json
import os
import re
import struct
import time

import httpx
from fastapi.responses import JSONResponse

from model_config import parse_parameters

PRECHECK_PATHS = {"v1/chat/completions": "/api/chat", "v1/completions": "/api/generate"}
EMBED_PATHS = {"api/embed", "api/embeddings", "v1/embeddings"}
_EXCEEDED = re.compile(r"request \((\d+) tokens\) exceeds the available context size \((\d+) tokens\)")
_EMBED_EXCEEDED = b"the input length exceeds the context length"
# embedding 每条输入另加的特殊 token（如 [CLS]、[SEP]），留有余量
EMBED_OVERHEAD = 16
# 一张图片最多占的 token 数（取各模型中的上限，留有余量）
MAX_IMAGE_TOKENS = 5000
# 对话模板的开销：固定部分、每条消息、工具说明
BASE_OVERHEAD, MESSAGE_OVERHEAD, TOOLS_OVERHEAD = 64, 32, 1024
CACHE_SECONDS = 30


class ContextLimits:
    """各模型实际的上下文长度，从 Ollama 查询（配置文件的 num_ctx 和模型自身上限中较小的），缓存 30 秒。"""

    def __init__(self, client: httpx.AsyncClient):
        self._client = client
        self._cache: dict[str, tuple[float, int, int]] = {}  # 模型 -> (查询时间, 上下文长度, 默认 system 提示字节数)

    async def get(self, model: str, minus_system: bool = True) -> int:
        """能放心使用的 token 数（默认扣除默认 system 提示，embedding 不带 system，传 minus_system=False）；
        查不到时返回 0，即一律预检。"""
        cached = self._cache.get(model)
        if cached and time.monotonic() - cached[0] < CACHE_SECONDS:
            return cached[1] - (cached[2] if minus_system else 0)
        try:
            resp = await self._client.post("/api/show", json={"model": model}, timeout=10)
            resp.raise_for_status()
            show = resp.json()
        except (httpx.HTTPError, ValueError):
            return 0
        info = show.get("model_info") or {}
        native = info.get(f"{info.get('general.architecture')}.context_length")
        num_ctx = parse_parameters((show.get("parameters") or "").splitlines()).get("num_ctx")
        num_ctx = num_ctx or int(os.environ.get("OLLAMA_CONTEXT_LENGTH") or 0)
        limit, system = min(num_ctx, native or num_ctx), len((show.get("system") or "").encode())
        self._cache[model] = (time.monotonic(), limit, system)
        return limit - (system if minus_system else 0)


def _size(value) -> int:
    if value is None:
        return 0
    return len((value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)).encode())


def max_tokens_of(payload: dict) -> int:
    """输入 token 数的上界，只按长度估算，不分词。"""
    total = BASE_OVERHEAD + _size(payload.get("prompt")) + _size(payload.get("suffix"))
    if payload.get("tools"):
        total += TOOLS_OVERHEAD + 2 * _size(payload["tools"])
    for msg in payload.get("messages") or []:
        total += MESSAGE_OVERHEAD
        for key, value in msg.items():
            if key == "content" and isinstance(value, list):
                for part in value:
                    is_image = isinstance(part, dict) and part.get("type") == "image_url"
                    total += MESSAGE_OVERHEAD + (MAX_IMAGE_TOKENS if is_image else _size(part))
            else:
                total += _size(value)
    return total


def _native_message(msg: dict) -> list[dict]:
    """OpenAI 格式的一条消息 -> 原生格式。与 Ollama 的转换方式一致：content 的每一段各成一条消息。"""
    role, content = msg["role"], msg.get("content")
    if isinstance(content, list):
        out = []
        for part in content:
            if part["type"] == "text":
                out.append({"role": role, "content": part["text"]})
            else:
                url = part["image_url"]
                url = url["url"] if isinstance(url, dict) else url
                head, _, data = url.partition(",")
                if not head.startswith("data:") or not data:
                    raise ValueError("图片不是 data URI")
                out.append({"role": role, "content": "", "images": [data]})
        return out
    native = {"role": role, "content": content or ""}
    if msg.get("tool_calls"):
        native["tool_calls"] = [
            {"function": {"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"] or "{}")}}
            for c in msg["tool_calls"]
        ]
    if msg.get("name") or msg.get("tool_call_id"):
        native["tool_name"] = msg.get("name") or ""
    if reasoning := msg.get("reasoning"):
        native["thinking"] = reasoning
    return [native]


def precheck_request(path: str, payload: dict) -> tuple[str, dict] | None:
    """把 /v1 请求换成等价的原生预检请求 (路径, body)；格式不对无法转换时返回 None，交给正式请求去报错。"""
    native = {"model": payload.get("model"), "stream": False, "truncate": False, "options": {"num_predict": 1}}
    try:
        if path == "v1/completions":
            if not isinstance(payload["prompt"], str):
                return None
            native |= {"prompt": payload["prompt"], "suffix": payload.get("suffix") or ""}
        else:
            native["messages"] = [m for msg in payload["messages"] for m in _native_message(msg)]
            if payload.get("tools"):
                native["tools"] = payload["tools"]
            if payload.get("reasoning_effort") == "none":
                native["think"] = False
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    return PRECHECK_PATHS[path], native


def embed_inputs(payload: dict) -> list[str] | None:
    """/v1/embeddings 的输入，统一成字符串列表；格式不对时返回 None，交给 Ollama 报错（它也不支持 token 数组）。"""
    value = payload.get("input")
    inputs = [value] if isinstance(value, str) else value
    if not isinstance(inputs, list) or not inputs or not all(isinstance(x, str) for x in inputs):
        return None
    return inputs


def max_embed_tokens(inputs: list[str]) -> int:
    """每条输入单独受上下文长度限制，取其中最长的一条的 token 数上界。"""
    return max(len(x.encode()) for x in inputs) + EMBED_OVERHEAD


def embed_request(payload: dict, inputs: list[str]) -> dict:
    """/v1/embeddings -> 等价的原生 /api/embed 请求，超长时报错而不是截断。"""
    native = {"model": payload.get("model"), "input": inputs, "truncate": False}
    if payload.get("dimensions") is not None:
        native["dimensions"] = payload["dimensions"]
    return native


def openai_embeddings(native: dict, payload: dict) -> dict:
    """原生 /api/embed 的结果 -> /v1/embeddings 的格式。base64 是 float32 小端字节，与 Ollama 相同。"""
    as_base64 = payload.get("encoding_format") == "base64"
    data = []
    for i, vector in enumerate(native["embeddings"]):
        embedding = base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode() if as_base64 else vector
        data.append({"object": "embedding", "embedding": embedding, "index": i})
    tokens = native.get("prompt_eval_count", 0)
    return {"object": "list", "data": data, "model": payload.get("model"),
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}


def is_embed_exceeded(body: bytes) -> bool:
    return _EMBED_EXCEEDED in body


def parse_exceeded(body: bytes) -> tuple[int, int] | None:
    """从 Ollama 的错误信息中取出 (输入 token 数, 上下文长度)；不是超长错误时返回 None。"""
    m = _EXCEEDED.search(body.decode(errors="replace"))
    return (int(m[1]), int(m[2])) if m else None


def exceeded_response(path: str, model: str | None, tokens: int | None, limit: int) -> JSONResponse:
    """tokens 为 None 时是 embedding 接口：只知道超长，不知道具体 token 数。limit 为 0 表示查不到上下文长度。"""
    if tokens is None:
        size = f" ({limit} tokens)" if limit else ""
        message = (
            f"input too long: an input exceeds the context length of '{model}'{size}. Nothing was computed. "
            "Shorten or split the input, or use a model with a longer context (see GET /llms_list)."
        )
        detail = {"code": "context_length_exceeded", **({"context_length": limit} if limit else {})}
    else:
        message = (
            f"input too long: {tokens} tokens, but the context length of '{model}' is {limit} tokens "
            f"(shared by input and output), {tokens - limit} over the limit. Nothing was generated. "
            "Shorten or split the input, use fewer examples, or use a model with a longer context (see GET /llms_list)."
        )
        detail = {"code": "context_length_exceeded", "prompt_tokens": tokens, "context_length": limit}
    if path.startswith("v1/"):  # OpenAI 的错误格式，openai SDK 抛出 BadRequestError，e.code 为 context_length_exceeded
        param = {"v1/completions": "prompt", "v1/embeddings": "input"}.get(path, "messages")
        return JSONResponse(
            {"error": {"message": message, "type": "invalid_request_error", "param": param, **detail}}, status_code=400
        )
    return JSONResponse({"error": message, **detail}, status_code=400)
