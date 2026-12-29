"""GPU 状态：用 nvidia-smi 判断每张卡有没有被别人占用。

这些卡与其他人共用。本容器里的 ollama 进程（及其 llama-server 子进程）和微调训练进程算“自己的”，其余都算“别人的”：
  别人的显存 = 整卡已用显存 - 自己进程的显存
  别人的利用率 = 整卡利用率（自己在这张卡上跑请求时，以及刚跑完的几秒内，利用率主要是自己的，不参考）
别人的显存和利用率都低于阈值，这张卡才算空闲。
"""
import asyncio
import logging
import time
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

NVIDIA_SMI_TIMEOUT = 10


@dataclass(frozen=True)
class GPUStatus:
    index: int
    uuid: str
    memory_used: int  # MiB，整卡
    memory_ours: int  # MiB，本容器 ollama 进程占用
    utilization: int  # %，整卡

    @property
    def memory_others(self) -> int:
        return max(self.memory_used - self.memory_ours, 0)


# 微调训练进程命令行中带有这个标记（见 finetune/manager.py）
FINETUNE_MARKER = b"--gateway-finetune-job"


def _is_ours(pid: int) -> bool:
    """进程在本容器内且是 ollama 相关进程或微调训练进程。别的容器的进程在这里看不到 /proc/<pid>。"""
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    return b"ollama" in cmdline or FINETUNE_MARKER in cmdline


async def _nvidia_smi(*args: str) -> list[list[str]]:
    proc = await asyncio.create_subprocess_exec(
        "nvidia-smi", *args, "--format=csv,noheader,nounits",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), NVIDIA_SMI_TIMEOUT)
    except asyncio.TimeoutError:
        proc.kill()
        raise RuntimeError("nvidia-smi 超时")
    if proc.returncode != 0:
        # NVML 初始化失败等错误信息，nvidia-smi 可能写到 stdout 而不是 stderr
        detail = (err.decode().strip() or out.decode().strip() or f"退出码 {proc.returncode}")
        raise RuntimeError(f"nvidia-smi 失败：{detail}")
    return [[c.strip() for c in line.split(",")] for line in out.decode().splitlines() if line.strip()]


async def query_gpus() -> dict[str, GPUStatus]:
    """返回 {uuid: GPUStatus}。"""
    gpus = await _nvidia_smi("--query-gpu=index,uuid,memory.used,utilization.gpu")
    apps = await _nvidia_smi("--query-compute-apps=gpu_uuid,pid,used_memory")
    ours: dict[str, int] = {}
    for uuid, pid, mem in apps:
        if pid.isdigit() and mem.isdigit() and _is_ours(int(pid)):
            ours[uuid] = ours.get(uuid, 0) + int(mem)
    return {
        uuid: GPUStatus(int(index), uuid, int(mem), ours.get(uuid, 0), int(util) if util.isdigit() else 0)
        for index, uuid, mem, util in gpus
    }


class GPUMonitor:
    """缓存 nvidia-smi 结果，避免每个请求都调用一次。"""

    def __init__(self, max_memory_others: int, max_utilization: int, cache_ttl: float = 1.0):
        self.max_memory_others = max_memory_others
        self.max_utilization = max_utilization
        self._ttl = cache_ttl
        self._status: dict[str, GPUStatus] = {}
        self._updated = 0.0
        self._lock = asyncio.Lock()
        self.error: str | None = None  # 最近一次查询失败的原因，查询成功时为 None

    async def status(self) -> dict[str, GPUStatus]:
        async with self._lock:
            if time.monotonic() - self._updated >= self._ttl:
                try:
                    self._status = await query_gpus()
                    if self.error is not None:
                        log.info("GPU 状态查询已恢复")
                    self.error = None
                except (OSError, RuntimeError, ValueError) as e:  # ValueError：显存等显示为 [N/A]
                    # 查询失败时保守处理：所有卡都视为不可用
                    if str(e) != self.error:  # 同一错误只记一次，避免日志刷屏
                        log.error("查询 GPU 状态失败：%s", e)
                    self.error = str(e)
                    self._status = {}
                self._updated = time.monotonic()
            return self._status

    def is_free(self, gpu: GPUStatus | None, ignore_utilization: bool) -> bool:
        """这张卡别人没在用。ignore_utilization 为 True 时（自己正在用这张卡）只看显存。"""
        if gpu is None:
            return False
        if gpu.memory_others >= self.max_memory_others:
            return False
        return ignore_utilization or gpu.utilization < self.max_utilization
