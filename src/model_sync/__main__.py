import fcntl
import logging
import os
import re
import subprocess
import sys
import time

import yaml

from .config_sync import sync_config
from .hf import ALLOW_LOCAL_MODELS, import_hf, import_local, local_pending, needs_local_disk
from .yarn import sync_yarn

logging.basicConfig(level=logging.INFO, format="[model_sync %(asctime)s] %(levelname)s %(message)s")
log = logging.getLogger("model_sync")

CONFIG_FILE = os.environ.get("CONFIG_FILE", "/app/config.yaml")
SCAN_INTERVAL = int(os.environ.get("SCAN_INTERVAL", "30"))
LOCK_FILE = os.environ.get("LOCK_FILE", "/tmp/sync_models.lock")


def load_models(path: str) -> list[str]:
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        data = {}
    models = data.get("models")
    if not isinstance(models, list):
        log.warning("%s 中没有 models 列表", path)
        models = []
    # 可微调的基座也要导入 ollama（微调模型以 FROM 基座 + ADAPTER 的方式创建）
    bases = (data.get("finetune") or {}).get("bases") if isinstance(data.get("finetune"), dict) else None
    if isinstance(bases, list):
        models = models + bases
    entries = [str(m).strip() for m in models if m is not None and str(m).strip()]
    return list(dict.fromkeys(entries))


def local_name(entry: str) -> str:
    """配置条目对应的本地模型名，没写 tag 的补上 :latest，与 ollama list 的输出保持一致。"""
    name = entry
    if name.startswith("hf:"):
        name = name.removeprefix("hf:").split("@", 1)[0].rsplit("/", 1)[-1].lower()
    elif name.startswith("local:"):
        # local:<组织>/<仓库>/<版本> -> 仓库名小写，与 hf: 条目一致；GGUF 仓库去掉名字末尾的 -GGUF
        parts = [p for p in name.removeprefix("local:").split("/") if p]
        name = re.sub(r"[-_]gguf$", "", (parts[1] if len(parts) > 1 else parts[0]).removesuffix(".gguf").lower())
    return name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"


def installed_models() -> dict[str, str] | None:
    """已安装的模型：{模型名: ID}。"""
    proc = subprocess.run(["ollama", "list"], capture_output=True, text=True)
    if proc.returncode != 0:
        return None
    return {cols[0]: cols[1] for line in proc.stdout.splitlines()[1:] if len(cols := line.split()) > 1}


def wait_for_server() -> None:
    while installed_models() is None:
        log.info("等待 ollama 服务就绪...")
        time.sleep(2)


_pending: dict[str, str | None] = {}  # local: 条目 -> 上次记录的等待原因
_refused: set[str] = set()  # 因为要占用本地盘而跳过的条目，只记一次日志


def sync_once() -> None:
    try:
        models = load_models(CONFIG_FILE)
    except (OSError, yaml.YAMLError) as e:
        log.error("读取配置失败：%s（%s）", CONFIG_FILE, e)
        return

    installed = installed_models()
    if installed is None:
        return

    for model in models:
        name = local_name(model)
        if name in installed:
            sync_config(name, installed[name])
            sync_yarn(name, installed)
            continue
        if model.startswith("local:"):
            reason = local_pending(model)
            if reason != _pending.get(model):  # 等待期间每轮都会检查，原因变化时才记日志
                if reason:
                    log.info("等待共享盘：%s（%s）", model, reason)
                _pending[model] = reason
            if reason:
                continue
        if not ALLOW_LOCAL_MODELS and needs_local_disk(model):
            if model not in _refused:
                log.error("跳过 %s：导入它要往本地盘下载或转换模型，本地盘不再存放模型。请把 GGUF 放到共享盘并改用 "
                          "local: 条目；确实要放本地时设置 ALLOW_LOCAL_MODELS=1", model)
                _refused.add(model)
            continue
        log.info("开始下载：%s", model)
        if model.startswith("hf:"):
            ok = import_hf(model, name)
        elif model.startswith("local:"):
            ok = import_local(model, name)
        else:
            ok = subprocess.run(["ollama", "pull", model]).returncode == 0
        if ok:
            log.info("下载完成：%s", model)
            sync_config(name, (installed_models() or {}).get(name, ""))
        else:
            log.error("下载失败：%s（下一轮重试）", model)


def main() -> None:
    # 防止重复启动多个实例；锁随进程退出自动释放
    lock = open(LOCK_FILE, "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log.info("已有实例在运行，退出")
        sys.exit(0)

    log.info("监听 %s，间隔 %ds", CONFIG_FILE, SCAN_INTERVAL)
    wait_for_server()
    while True:
        sync_once()
        time.sleep(SCAN_INTERVAL)


if __name__ == "__main__":
    main()
