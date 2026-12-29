"""ModelConfig：单个模型的配置文件 modelfiles/<模型名>.Modelfile，每个模型一个。

文件名为模型名去掉 :latest，再把 : 和 / 换成 -，如 qwen2.5vl:7b-fp16 -> qwen2.5vl-7b-fp16.Modelfile。
内容是 Ollama Modelfile 语法，只写 PARAMETER / TEMPLATE / SYSTEM，不能写 FROM（权重由 config.yaml 决定）。

- YARN on/off <上下文长度>：是否用 YaRN 另外生成一个上下文更长的 -yarn 模型（model_sync/yarn.py），默认 off。
- 网关的 LLM 对象创建时会同时加载它（gateway/llms.py），/llms_list 里能看到上下文长度和参数。
- 删掉一行 PARAMETER 不会清除模型里原有的值，要改请明确写出新值。
- /v1 接口不使用这里的 temperature 和 top_p（Ollama 在请求没传时固定按 1 处理），只对 /api/* 有效。
- model_sync 把它写进 Ollama 中的模型（model_sync/config_sync.py），所以模型每次加载到显卡时都带着这份配置。
"""
import hashlib
import logging
import os
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

log = logging.getLogger(__name__)

MODELFILES_DIR = Path(os.environ.get("MODELFILES_DIR", Path(__file__).resolve().parent / "modelfiles"))

_BLOCK = re.compile(r'(""".*?""")', re.S)  # 多行的 TEMPLATE / SYSTEM，里面的内容不是指令
_PARAMETER = re.compile(r"^\s*PARAMETER\s+(\S+)\s+(.+?)\s*$", re.I)
_YARN = re.compile(r"^[ \t]*YARN\b[ \t]*(.*?)[ \t]*(?:#.*)?(?:\n|\Z)", re.I | re.M)
_FORBIDDEN = re.compile(r"^\s*(FROM|ADAPTER)\s", re.I | re.M)


def _value(text: str) -> int | float | bool | str:
    if len(text) >= 2 and text[0] == text[-1] == '"':
        return text[1:-1]
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def parse_parameters(lines: list[str]) -> dict:
    """解析 "<参数> <值>" 形式的行（Ollama /api/show 的 parameters 也是这种格式）。stop 可以有多个，为列表。"""
    params: dict = {}
    for line in lines:
        key, _, raw = line.strip().partition(" ")
        if not key or not raw.strip():
            continue
        key = key.lower()
        if key == "stop":
            params.setdefault(key, []).append(str(_value(raw.strip())))
        else:
            params[key] = _value(raw.strip())
    return params


def yarn_name(name: str) -> str:
    """YaRN 扩展版的模型名：qwen2.5:7b -> qwen2.5:7b-yarn，gollie-7b-tf:latest -> gollie-7b-tf-yarn:latest。"""
    return f"{name.removesuffix(':latest')}-yarn:latest" if name.endswith(":latest") else f"{name}-yarn"


@dataclass(frozen=True)
class ModelConfig:
    name: str
    modelfile: str  # 交给 Ollama 的内容，已去掉自定义的 YARN 行
    parameters: dict = field(default_factory=dict)
    yarn: int | None = None  # YARN on 时为扩展后的上下文长度

    @staticmethod
    def path_for(name: str) -> Path:
        base = name.removesuffix(":latest").replace(":", "-").replace("/", "-")
        return MODELFILES_DIR / f"{base}.Modelfile"

    @classmethod
    def from_text(cls, name: str, text: str) -> "ModelConfig":
        """内容不合法时抛出 ValueError。"""
        body = _BLOCK.sub('""', text)
        yarn = None
        for line in _YARN.findall(body):
            switch, _, context = line.lower().partition(" ")
            if switch not in ("on", "off") or not context.strip().isdigit():
                raise ValueError(f"YARN 应写成 YARN on <上下文长度> 或 YARN off <上下文长度>：YARN {line}")
            yarn = int(context) if switch == "on" else None
        if m := _FORBIDDEN.search(body):
            raise ValueError(f"配置文件里不能写 {m.group(1).upper()}")
        found = (_PARAMETER.match(line) for line in body.splitlines())
        return cls(
            name=name, yarn=yarn,
            # 奇数段是 """...""" 里的内容，原样保留
            modelfile="".join(s if i % 2 else _YARN.sub("", s) for i, s in enumerate(_BLOCK.split(text))),
            parameters=parse_parameters([f"{m[1]} {m[2]}" for m in found if m]),
        )

    @classmethod
    def load(cls, name: str) -> "ModelConfig | None":
        """读取模型的配置文件，没有时返回 None。每次都重新读，修改后无需重启。
        -yarn 模型没有自己的文件，沿用原模型的配置，只是上下文更长。"""
        if (base := re.sub(r"-yarn(:latest)?$", r"\1", name)) != name and not cls.path_for(name).exists():
            config = cls.load(base)
            if config is None or config.yarn is None:
                return None
            return replace(config, name=name, yarn=None, parameters={**config.parameters, "num_ctx": config.yarn})
        try:
            text = cls.path_for(name).read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        return cls.from_text(name, text)

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.modelfile.encode()).hexdigest()

    @property
    def num_ctx(self) -> int | None:
        value = self.parameters.get("num_ctx")
        return value if isinstance(value, int) else None
