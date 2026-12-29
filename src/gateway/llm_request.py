"""LLMRequest：对一次推理请求的包装，携带用户和优先级，用于在调度队列中排序。"""
import itertools
import json
import time
from dataclasses import dataclass, field

from .api_keys import APIKey

_seq = itertools.count()


@dataclass(eq=False)
class LLMRequest:
    api_key: APIKey
    method: str
    path: str
    body: bytes
    model: str | None = None
    created_at: float = field(default_factory=time.monotonic)
    # 同优先级按到达顺序先来先服务
    seq: int = field(default_factory=lambda: next(_seq))
    # 排队期间每张卡没分给它的原因，{GPU 编号: [原因, ...]}，由调度器填写
    blocked: dict[str, list[str]] = field(default_factory=dict)

    @property
    def priority(self) -> int:
        return self.api_key.priority

    @property
    def sort_key(self) -> tuple[int, int]:
        """越小越先执行：优先级高的在前，同优先级先到的在前。"""
        return (-self.priority, self.seq)

    def __lt__(self, other: "LLMRequest") -> bool:
        return self.sort_key < other.sort_key

    @property
    def waited(self) -> float:
        return time.monotonic() - self.created_at

    @classmethod
    def from_http(cls, api_key: APIKey, method: str, path: str, body: bytes) -> "LLMRequest":
        model = None
        try:
            payload = json.loads(body) if body else None
            if isinstance(payload, dict) and isinstance(payload.get("model"), str):
                model = payload["model"]
        except ValueError:
            pass
        return cls(api_key=api_key, method=method, path=path, body=body, model=model)

    def __repr__(self) -> str:
        return (
            f"LLMRequest(#{self.seq} user={self.api_key.name} level={self.api_key.level.name} "
            f"priority={self.priority} {self.method} /{self.path} model={self.model})"
        )
