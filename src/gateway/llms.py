"""LLMs：对 Ollama 中所有可用模型的包装。

可用模型以 Ollama 实际已安装的为准（/api/tags）；config.yaml 中列出但还在下载的模型不算可用。
"""
import logging
from dataclasses import asdict, dataclass, field

import httpx

from model_config import ModelConfig

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class LLM:
    name: str
    family: str | None
    parameter_size: str | None
    quantization: str | None
    size: int
    modified_at: str | None
    # 来自模型的配置文件（model_config.py），创建对象时一起加载；没有配置文件的（如微调模型）为空
    context_length: int | None = None
    parameters: dict = field(default_factory=dict)

    @classmethod
    def from_ollama(cls, data: dict) -> "LLM":
        details = data.get("details") or {}
        try:
            config = ModelConfig.load(data["name"])
        except (OSError, ValueError) as e:
            log.warning("读取 %s 的配置文件失败：%s", data["name"], e)
            config = None
        return cls(
            name=data["name"],
            family=details.get("family"),
            parameter_size=details.get("parameter_size"),
            quantization=details.get("quantization_level"),
            size=int(data.get("size") or 0),
            modified_at=data.get("modified_at"),
            context_length=config.num_ctx if config else None,
            parameters=config.parameters if config else {},
        )

    def to_dict(self) -> dict:
        return asdict(self)


class LLMs:
    def __init__(self, client: httpx.AsyncClient):
        self._client = client
        self._llms: dict[str, LLM] = {}

    async def refresh(self) -> "LLMs":
        """从 Ollama 重新拉取已安装的模型列表。"""
        resp = await self._client.get("/api/tags", timeout=10)
        resp.raise_for_status()
        llms = (LLM.from_ollama(m) for m in resp.json().get("models") or [])
        self._llms = {llm.name: llm for llm in sorted(llms, key=lambda m: m.name)}
        return self

    def get(self, name: str) -> LLM | None:
        # 与 Ollama 一致，没写 tag 视为 :latest
        return self._llms.get(name) or self._llms.get(f"{name}:latest")

    def __contains__(self, name: str) -> bool:
        return self.get(name) is not None

    def __iter__(self):
        return iter(self._llms.values())

    def __len__(self) -> int:
        return len(self._llms)

    def to_list(self) -> list[dict]:
        return [llm.to_dict() for llm in self]
