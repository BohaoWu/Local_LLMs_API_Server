"""把每个模型的配置文件（见 model_config.py）写进 Ollama 中的模型，缺少配置文件时自动生成一份。

做法是 FROM <模型自己> 加上配置文件内容重新 ollama create：只改参数，不动权重，几秒内完成。
已应用的配置记在 STATE_FILE 里；配置文件改了，或模型被重新拉取、导入过，就再应用一次。
"""
import contextlib
import json
import logging
import os
import re
import subprocess
import tempfile
import urllib.request
from pathlib import Path

from model_config import ModelConfig, parse_parameters

from . import share_blobs

log = logging.getLogger(__name__)

STATE_FILE = Path(os.environ.get("MODEL_CONFIG_STATE", "/root/.ollama/model-config-state.json"))
DEFAULT_NUM_CTX = int(os.environ.get("OLLAMA_CONTEXT_LENGTH") or 32768)
_errors: dict[str, str] = {}  # 模型 -> 上次记录的错误，同一个错误不每轮重复记日志


def _api(path: str, body: dict | None = None) -> dict:
    host = os.environ.get("OLLAMA_HOST") or "127.0.0.1:11434"
    url = host if host.startswith("http") else f"http://{host}"
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"{url}{path}", data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def show(name: str) -> dict:
    return _api("/api/show", {"model": name})


def model_id(name: str) -> str | None:
    """与 ollama list 的 ID 一致：清单摘要的前 12 位。"""
    return next((m["digest"][:12] for m in _api("/api/tags")["models"] if m["name"] == name), None)


def _generate(name: str) -> None:
    """按模型当前实际的参数生成配置文件：只是把现有的值写出来，不改变模型行为。"""
    shown = show(name)
    info, details = shown.get("model_info") or {}, shown.get("details") or {}
    limit = info.get(f"{info.get('general.architecture')}.context_length")
    lines = [line.strip() for line in (shown.get("parameters") or "").splitlines() if line.strip()]
    if "num_ctx" not in parse_parameters(lines):
        lines.insert(0, f"num_ctx {min(limit or DEFAULT_NUM_CTX, DEFAULT_NUM_CTX)}")
    desc = "，".join(filter(None, (details.get("parameter_size"), details.get("quantization_level"))))
    text = (
        f"# {name.removesuffix(':latest')}（{desc}），模型自身的上下文上限 {limit or '未知'}\n"
        "# num_ctx 写得比上限大不会生效；写大后显存按 num_ctx × 并行数增加。修改后约 30 秒内自动应用\n"
        "# /v1 接口不使用这里的 temperature 和 top_p，请求里不传时按 1 处理\n"
        + "".join(f"PARAMETER {' '.join(line.split(None, 1))}\n" for line in lines)
    )
    if limit and info.get("general.architecture") == "qwen2" and "vision" not in (shown.get("capabilities") or []):
        text += (
            "# YARN on：用 YaRN 把上下文扩展到后面的长度，另外生成一个 -yarn 模型，原模型不变；off：删除 -yarn 模型\n"
            f"YARN off {limit * 4}\n"
        )
    path = ModelConfig.path_for(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    log.info("已生成配置文件 %s", path)


def load_state() -> dict:
    try:
        state = json.loads(STATE_FILE.read_text())
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=1, ensure_ascii=False))


def _uses_share(modelfile: str) -> bool:
    """Modelfile 的 FROM（文件或已有模型）是否用到共享盘上的权重。"""
    src = re.search(r"^\s*FROM\s+(\S+)", modelfile, re.M | re.I)
    if src is None:
        return False
    paths = [src[1]] if src[1].startswith("/") else re.findall(r"^FROM (/\S+)$", show(src[1]).get("modelfile", ""), re.M)
    return any(share_blobs.share_target(Path(p)) for p in paths)


def ollama_create(name: str, modelfile: str) -> None:
    # 用到共享盘上的权重时，create 期间临时换成本地替身（见 share_blobs.py）
    guard = share_blobs.writable() if _uses_share(modelfile) else contextlib.nullcontext()
    # 放在空目录里：FROM 后面的名字若与同目录的文件重名，会被当成文件
    with tempfile.TemporaryDirectory() as d, guard:
        path = Path(d) / "Modelfile"
        path.write_text(modelfile, encoding="utf-8")
        proc = subprocess.run(["ollama", "create", name, "-f", str(path)], capture_output=True, text=True, cwd=d)
    if proc.returncode != 0:
        raise ValueError(f"ollama create 失败：{(proc.stderr.strip().splitlines() or [proc.returncode])[-1]}")


def apply_once(name: str, func) -> None:
    """执行 func，失败时记日志（同一个错误只记一次），模型保持原样，下一轮重试。"""
    try:
        func()
        _errors.pop(name, None)
    except share_blobs.Busy as e:  # 暂时的，下一轮再试
        if _errors.get(name) != str(e):
            _errors[name] = str(e)
            log.info("%s 暂不应用配置：%s", name, e)
    except (OSError, ValueError) as e:
        if _errors.get(name) != str(e):
            _errors[name] = str(e)
            log.error("应用配置失败：%s（%s），模型保持原样", name, e)


def sync_config(name: str, installed_id: str) -> None:
    """让已安装的模型 name 与它的配置文件一致。installed_id 为 ollama list 中的 ID。"""
    def run() -> None:
        if not ModelConfig.path_for(name).exists():
            _generate(name)
        config = ModelConfig.load(name)
        if load_state().get(name) != [config.digest, installed_id]:
            _apply(config)

    apply_once(name, run)


def _apply(config: ModelConfig) -> None:
    name = config.name
    ollama_create(name, f"FROM {name}\n{config.modelfile}")
    save_state({**load_state(), name: [config.digest, model_id(name)]})
    log.info("已应用配置：%s %s", name, config.parameters)
    left = parse_parameters((show(name).get("parameters") or "").splitlines()).keys() - config.parameters.keys()
    if left:
        log.warning("%s 的 %s 不在配置文件里，但模型中原有的值仍然有效；要改请在文件里明确写出", name, sorted(left))
