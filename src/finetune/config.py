"""微调相关配置：环境变量和 config.yaml 中的基座白名单。"""
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

log = logging.getLogger(__name__)

CONFIG_FILE = os.environ.get("CONFIG_FILE", "/app/config.yaml")
FINETUNE_DIR = Path(os.environ.get("FINETUNE_DIR", "/root/.ollama/finetune"))
FINETUNE_MIN_LEVEL = os.environ.get("FINETUNE_MIN_LEVEL", "DOMESTIC_CONFERENCE")
MAX_FILE_MB = int(os.environ.get("FINETUNE_MAX_FILE_MB", "200"))
MAX_ACTIVE_JOBS = int(os.environ.get("FINETUNE_MAX_ACTIVE_JOBS", "2"))
MAX_HOURS = float(os.environ.get("FINETUNE_MAX_HOURS", "24"))
TRAIN_PYTHON = os.environ.get("TRAIN_PYTHON", "/opt/train-venv/bin/python")
CONVERT_PYTHON = os.environ.get("CONVERT_PYTHON", "/opt/convert-venv/bin/python")
CONVERT_HF_SCRIPT = os.environ.get("CONVERT_SCRIPT", "/opt/llama.cpp/convert_hf_to_gguf.py")
# 微调模型导出精度：f16 与训练精度基本无损；q8_0 体积减半，精度损失很小
GGUF_OUTTYPE = os.environ.get("FINETUNE_GGUF_OUTTYPE", "f16")
TRAIN_SCRIPT = str(Path(__file__).with_name("train.py"))
# 实验室共享模型目录（只读），local: 基座直接从这里读权重训练，不下载、不复制（与 model_sync 相同）
LOCAL_MODELS_DIR = Path(os.environ.get("LOCAL_MODELS_DIR", "/mnt/lab-data/models"))

# 微调模型名前缀，保留给微调模型使用：带这个前缀的模型只有所有者能看到和调用
FT_PREFIX = "ft-"


@dataclass(frozen=True)
class Base:
    id: str        # 用户创建任务时填的 model，同时也是 ollama 中的基座模型名（不含 :latest）
    repo: str      # <组织>/<仓库>，训练用其 safetensors 权重
    revision: str  # hf: 为 HF 分支/revision，local: 为共享目录中的版本目录（如 v1.0）
    local_dir: Path | None = None  # local: 基座在共享目录中的位置；None 表示从 HF 下载

    @property
    def source(self) -> str:
        return "local" if self.local_dir else "hf"

    @property
    def ollama_name(self) -> str:
        return f"{self.id}:latest"


def base_id(entry: str) -> str:
    """与 model_sync.local_name 规则一致：hf:<org>/<Repo>@rev、local:<org>/<Repo>/<版本> -> repo 名小写。"""
    if entry.startswith("local:"):
        parts = [p for p in entry.removeprefix("local:").split("/") if p]
        return (parts[1] if len(parts) > 1 else parts[0]).lower()
    return entry.removeprefix("hf:").split("@", 1)[0].rsplit("/", 1)[-1].lower()


def _parse(entry: str) -> Base | None:
    if entry.startswith("hf:"):
        repo, _, rev = entry.removeprefix("hf:").partition("@")
        return Base(id=base_id(entry), repo=repo, revision=rev or "main")
    if entry.startswith("local:"):
        rel = entry.removeprefix("local:").strip("/")
        parts = [p for p in rel.split("/") if p]
        root = LOCAL_MODELS_DIR.resolve()
        path = (LOCAL_MODELS_DIR / rel).resolve()
        if len(parts) < 2 or not path.is_relative_to(root) or rel.endswith(".gguf"):
            log.warning("finetune.bases 的 local: 条目应为 local:<组织>/<仓库>/<版本>（HF 权重目录），已忽略：%s", entry)
            return None
        return Base(id=base_id(entry), repo="/".join(parts[:2]), revision="/".join(parts[2:]), local_dir=path)
    log.warning("finetune.bases 只支持 hf: 和 local: 条目，已忽略：%s", entry)
    return None


def load_bases() -> dict[str, Base]:
    """每次调用都重新读 config.yaml，修改白名单无需重启。"""
    try:
        with open(CONFIG_FILE, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError) as e:
        log.error("读取 %s 失败：%s", CONFIG_FILE, e)
        return {}
    entries = ((data.get("finetune") or {}).get("bases") or []) if isinstance(data, dict) else []
    bases = {}
    for entry in entries:
        b = _parse(str(entry).strip())
        if b is not None:
            bases[b.id] = b
    return bases
