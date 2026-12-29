"""微调任务管理：排队 -> 准备基座 -> 预留空闲 GPU -> 训练 -> 导出为 ollama 私有模型 -> 冒烟测试。

- 任务按密钥级别排队，同级别先到先训；只用空闲卡（规则同推理，见 PriorityScheduler.reserve），推理队列有请求在等时不启动训练。
- 基座的 HF 权重下载到 FINETUNE_DIR/bases/<基座> 并长期缓存，下载期间不占 GPU。
- 训练进程独立 session，取消/超时/网关退出时整组终止；网关重启后运行中的任务回到排队，从 checkpoint 继续。
- 导出：LoRA 合并进基座 -> GGUF（FINETUNE_GGUF_OUTTYPE）-> ollama create，并沿用基座在 ollama 中的
  TEMPLATE / SYSTEM / PARAMETER。ollama 0.40 起不再支持 ADAPTER，所以每个微调模型都是一份完整权重（7B f16 约 15GB）。
"""
import asyncio
import contextlib
import json
import logging
import os
import re
import secrets
import shutil
import signal
import time
from datetime import datetime
from pathlib import Path

import httpx

from . import config
from .config import Base
from .data import first_sample
from .store import Store

log = logging.getLogger("finetune")

TICK_SECONDS = 5
UNLOAD_TIMEOUT = 120
OURS_MEMORY_IDLE_MIB = 1024  # 卸载推理模型后，这张卡上自己的显存低于此值才开始训练
SMOKE_TEST_TIMEOUT = 600

DEFAULT_HYPERPARAMETERS = {
    "n_epochs": 3,
    "batch_size": 8,
    "micro_batch_size": 4,
    "learning_rate": 2e-4,
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "max_seq_length": 2048,
    "save_steps": 200,
}
# (类型, 最小值, 最大值)
_HP_RANGES = {
    "n_epochs": (int, 1, 50),
    "batch_size": (int, 1, 256),
    "micro_batch_size": (int, 1, 64),
    "learning_rate": (float, 1e-7, 1e-2),
    "lora_r": (int, 1, 256),
    "lora_alpha": (int, 1, 1024),
    "lora_dropout": (float, 0.0, 0.5),
    "max_seq_length": (int, 128, 32768),
    "save_steps": (int, 10, 100000),
}


def normalize_hyperparameters(raw: dict | None) -> dict:
    """合并默认值并校验范围。兼容 OpenAI 的 "auto" 和 learning_rate_multiplier（乘以默认学习率）。"""
    hp = dict(DEFAULT_HYPERPARAMETERS)
    raw = dict(raw or {})
    if "learning_rate_multiplier" in raw:
        mult = raw.pop("learning_rate_multiplier")
        if mult != "auto":
            raw.setdefault("learning_rate", DEFAULT_HYPERPARAMETERS["learning_rate"] * float(mult))
    for k, v in raw.items():
        if k not in _HP_RANGES:
            raise ValueError(f"未知的超参数：{k}，可选：{', '.join(_HP_RANGES)}")
        if v == "auto" or v is None:
            continue
        typ, lo, hi = _HP_RANGES[k]
        try:
            v = typ(v)
        except (TypeError, ValueError):
            raise ValueError(f"超参数 {k} 必须是 {typ.__name__}")
        if not lo <= v <= hi:
            raise ValueError(f"超参数 {k} 应在 [{lo}, {hi}] 范围内")
        hp[k] = v
    return hp


def _slug(text: str, max_len: int) -> str:
    s = re.sub(r"[^a-z0-9._-]+", "-", text.lower()).strip("-._")
    return re.sub(r"-{2,}", "-", s)[:max_len].strip("-._")


def make_model_name(store: Store, base: str, user: str, suffix: str | None) -> str:
    """ft-<基座>-<用户>[-<suffix>]:<YYYYMMDD-HHMM>，日本时间（容器 TZ）；同一分钟重名时加 -2、-3。"""
    parts = [config.FT_PREFIX.rstrip("-"), _slug(base, 60), _slug(user, 32) or "user"]
    if suffix and _slug(suffix, 32):
        parts.append(_slug(suffix, 32))
    name = "-".join(parts)
    tag = datetime.now().astimezone().strftime("%Y%m%d-%H%M")
    candidate, n = f"{name}:{tag}", 2
    while store.model_name_taken(candidate):
        candidate, n = f"{name}:{tag}-{n}", n + 1
    return candidate


class FinetuneManager:
    def __init__(self, store: Store, scheduler, monitor):
        self.store = store
        self.scheduler = scheduler
        self.monitor = monitor
        self.jobs_dir = config.FINETUNE_DIR / "jobs"
        self.bases_dir = config.FINETUNE_DIR / "bases"
        self.files_dir = config.FINETUNE_DIR / "files"
        for d in (self.jobs_dir, self.bases_dir, self.files_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._running: dict[str, asyncio.Task] = {}
        self._base_tasks: dict[str, asyncio.Task] = {}
        self._cancel: set[str] = set()

    # ---- 对外接口 ----

    def file_path(self, file_id: str) -> Path:
        return self.files_dir / f"{file_id}.jsonl"

    def cancel(self, job_id: str) -> str:
        """返回取消后的状态。排队中的直接取消；运行中的通知训练循环终止。"""
        job = self.store.get_job(job_id)
        if job["status"] == "queued":
            self.store.update_job(job_id, status="cancelled", stage="cancelled", finished_at=int(time.time()))
            self.store.add_event(job_id, "任务已取消")
            return "cancelled"
        if job_id in self._running:
            self._cancel.add(job_id)
            return "cancelling"
        return job["status"]

    async def run(self) -> None:
        for job_id in self.store.requeue_interrupted():
            self.store.add_event(job_id, "网关重启，任务回到排队状态，将从最近的 checkpoint 继续", "warning")
        while True:
            try:
                await self._tick()
            except Exception:
                log.exception("微调调度出错")
            await asyncio.sleep(TICK_SECONDS)

    async def shutdown(self) -> None:
        for task in list(self._running.values()) + list(self._base_tasks.values()):
            task.cancel()
        for task in list(self._running.values()):
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    # ---- 调度 ----

    async def _tick(self) -> None:
        jobs = [j for j in self.store.queued_jobs() if j["id"] not in self._running]
        if not jobs:
            return
        bases = config.load_bases()
        installed = await self._ollama_models()
        for job in jobs:
            base = bases.get(job["base"])
            if base is None:
                self._fail(job["id"], f"基座 {job['base']} 已不在 finetune.bases 白名单中")
                continue
            if not self._base_ready(base):
                if base.local_dir:
                    self._fail(job["id"], f"共享目录中找不到基座 {base.id} 的完整模型权重（safetensors 或 pytorch_model*.bin）：{base.local_dir}"
                                          f"（检查 {config.LOCAL_MODELS_DIR} 是否已挂载、路径是否正确）")
                    continue
                self._ensure_base(base, job["id"])
                continue  # 基座还在下载，不占 GPU，让后面的任务先用
            if base.ollama_name not in installed:
                # 微调模型沿用基座在 ollama 中的模板和参数，要等 model_sync 把基座导入 ollama
                self._set_stage(job, "waiting_base_import",
                                f"等待 model_sync 把基座 {base.ollama_name} 导入 ollama（首次使用该基座时需要）")
                continue
            backend = await self.scheduler.reserve(job["id"])
            if backend is None:
                return  # 没有空闲卡，保持优先级顺序，下一轮再试
            self._running[job["id"]] = asyncio.create_task(self._run_job(job, base, backend))

    async def _ollama_models(self) -> set[str]:
        try:
            resp = await self.scheduler.backends[0].client.get("/api/tags", timeout=30)
            resp.raise_for_status()
            return {m.get("name") for m in resp.json().get("models") or []}
        except (httpx.HTTPError, ValueError) as e:
            log.warning("获取 ollama 模型列表失败：%s", e)
            return set()

    def _set_stage(self, job: dict, stage: str, message: str) -> None:
        """更新排队中任务的阶段，同一阶段只记一次事件。"""
        if job["stage"] != stage:
            self.store.update_job(job["id"], stage=stage)
            self.store.add_event(job["id"], message)

    def _base_dir(self, base: Base) -> Path:
        # local: 基座直接用共享目录（只读），训练只读权重和 tokenizer，不会写入
        return base.local_dir or self.bases_dir / base.id

    def _base_ready(self, base: Base) -> bool:
        if base.local_dir:
            from model_sync.hf import has_weights
            try:
                return has_weights(base.local_dir) and not (base.local_dir / "adapter_config.json").is_file()
            except OSError:  # 共享盘暂时不可用
                return False
        return (self._base_dir(base) / ".complete").is_file()

    def _ensure_base(self, base: Base, job_id: str) -> None:
        self._set_stage(self.store.get_job(job_id), "downloading_base",
                        f"下载基座权重 {base.repo}@{base.revision}（首次使用该基座时需要）")
        task = self._base_tasks.get(base.id)
        if task and not task.done():
            return

        async def download() -> None:
            from model_sync.hf import download_repo  # 复用 model_sync 的断点续传下载

            dest = self._base_dir(base)
            ok = await asyncio.to_thread(download_repo, base.repo, base.revision, dest)
            if ok:
                (dest / ".complete").write_text(f"{base.repo}@{base.revision}\n")
                log.info("基座已就绪：%s", base.id)
            else:
                log.error("基座下载失败：%s，下一轮重试", base.repo)

        self._base_tasks[base.id] = asyncio.create_task(download())

    # ---- 单个任务 ----

    def _fail(self, job_id: str, message: str) -> None:
        log.error("微调任务 %s 失败：%s", job_id, message)
        self.store.update_job(job_id, status="failed", stage="failed", error=message, finished_at=int(time.time()))
        self.store.add_event(job_id, message, "error")

    async def _run_job(self, job: dict, base: Base, backend) -> None:
        job_id = job["id"]
        job_dir = self.jobs_dir / job_id
        job_dir.mkdir(exist_ok=True)
        gpu = backend.index
        self.store.update_job(job_id, status="running", stage="preparing", gpu=gpu,
                              started_at=job["started_at"] or int(time.time()))
        self.store.add_event(job_id, f"分配到 GPU{gpu}，准备训练")
        log.info("微调任务 %s 开始，GPU%s，基座 %s", job_id, gpu, base.id)
        requeue = False
        try:
            await self._unload(backend)
            await self._train(job, base, backend, job_dir)
            self.store.update_job(job_id, stage="exporting")
            self.store.add_event(job_id, f"转换为 GGUF（{config.GGUF_OUTTYPE}）并导入 ollama")
            await self._export(job, base, backend, job_dir)
            await self._smoke_test(job, backend)
            self.store.add_model({
                "name": job["model_name"], "owner": job["owner"], "base": base.id, "job_id": job_id,
                "format": job["format"], "created_at": int(time.time()),
            })
            self.store.update_job(job_id, status="succeeded", stage="succeeded", finished_at=int(time.time()))
            self.store.add_event(job_id, f"完成，模型 {job['model_name']} 已可调用")
            shutil.rmtree(job_dir / "checkpoints", ignore_errors=True)
            log.info("微调任务 %s 完成：%s", job_id, job["model_name"])
        except JobCancelled:
            self.store.update_job(job_id, status="cancelled", stage="cancelled", finished_at=int(time.time()))
            self.store.add_event(job_id, "任务已取消")
        except asyncio.CancelledError:
            requeue = True  # 网关退出：回到排队，重启后继续
            raise
        except JobError as e:
            self._fail(job_id, str(e))
        except Exception as e:
            log.exception("微调任务 %s 异常", job_id)
            self._fail(job_id, f"内部错误：{type(e).__name__}: {e}")
        finally:
            if requeue:
                self.store.update_job(job_id, status="queued", stage="queued", gpu=None)
            self._cancel.discard(job_id)
            self._running.pop(job_id, None)
            self.scheduler.unreserve(backend)

    async def _unload(self, backend) -> None:
        """卸载这张卡上 ollama 已加载的推理模型（网关会去掉客户端的 keep_alive，否则要等 OLLAMA_KEEP_ALIVE 才释放）。"""
        resp = await backend.client.get("/api/ps", timeout=30)
        for m in resp.json().get("models") or []:
            await backend.client.post("/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=60)
        deadline = time.monotonic() + UNLOAD_TIMEOUT
        while time.monotonic() < deadline:
            gpu = (await self.monitor.status()).get(backend.uuid)
            if gpu is not None and gpu.memory_ours < OURS_MEMORY_IDLE_MIB:
                return
            await asyncio.sleep(2)
        raise JobError("卸载推理模型超时，GPU 显存没有释放")

    async def _train(self, job: dict, base: Base, backend, job_dir: Path) -> None:
        job_id = job["id"]
        spec = {
            "base_dir": str(self._base_dir(base)),
            "train_file": str(self.file_path(job["training_file"])),
            "val_file": str(self.file_path(job["validation_file"])) if job["validation_file"] else None,
            "format": job["format"],
            "hyperparameters": job["hyperparameters"],
        }
        (job_dir / "job.json").write_text(json.dumps(spec, ensure_ascii=False, indent=2))
        progress_file = job_dir / "progress.jsonl"
        offset = progress_file.stat().st_size if progress_file.exists() else 0

        env = {**os.environ, "CUDA_VISIBLE_DEVICES": backend.uuid, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
               "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1"}
        with open(job_dir / "train.log", "ab") as logf:
            proc = await asyncio.create_subprocess_exec(
                config.TRAIN_PYTHON, config.TRAIN_SCRIPT, "--gateway-finetune-job", job_id, "--job-dir", str(job_dir),
                stdout=logf, stderr=logf, env=env, start_new_session=True,
            )
        self.store.update_job(job_id, stage="training")
        deadline = time.monotonic() + config.MAX_HOURS * 3600
        progress = dict(job.get("progress") or {})
        last_error = None
        try:
            while True:
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(proc.wait(), timeout=5)
                offset, progress, err = self._read_progress(job_id, progress_file, offset, progress)
                last_error = err or last_error
                if proc.returncode is not None:
                    break
                if job_id in self._cancel:
                    await _terminate(proc)
                    raise JobCancelled()
                if time.monotonic() > deadline:
                    await _terminate(proc)
                    raise JobError(f"训练超过 {config.MAX_HOURS:g} 小时上限，已终止")
        except asyncio.CancelledError:
            await asyncio.shield(_terminate(proc))
            raise
        if proc.returncode != 0:
            tail = _tail(job_dir / "train.log", 20)
            raise JobError(f"训练失败（退出码 {proc.returncode}）：{last_error or tail[-500:]}")
        if not (job_dir / "merged" / "config.json").is_file():
            raise JobError("训练结束但没有生成合并后的权重")

    def _read_progress(self, job_id: str, path: Path, offset: int, progress: dict) -> tuple[int, dict, str | None]:
        """读取训练脚本新写入的事件，更新任务进度；loss 事件按约 2% 的步数间隔记入事件表。"""
        if not path.exists():
            return offset, progress, None
        with open(path, encoding="utf-8") as f:
            f.seek(offset)
            chunk = f.read()
        complete = chunk[: chunk.rfind("\n") + 1]  # 只处理完整的行
        error = None
        for line in complete.splitlines():
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            kind = ev.pop("event", None)
            ev.pop("time", None)
            if kind == "data":
                self.store.add_event(job_id, f"数据集：{ev['samples']} 条，可训练 {ev['samples'] - ev['skipped']} 条，"
                                             f"截断 {ev['truncated']} 条，共 {ev['tokens']} tokens", data=ev)
            elif kind == "start":
                progress["total_steps"] = ev.get("total_steps")
                self.store.add_event(job_id, f"开始训练，共 {ev.get('total_steps')} 步"
                                     + (f"，从第 {ev['resumed_step']} 步继续" if ev.get("resumed_step") else ""), data=ev)
            elif kind == "log":
                step, total = ev.get("step") or 0, ev.get("total_steps") or 0
                progress.update({k: ev[k] for k in ("step", "total_steps", "epoch") if k in ev})
                for k in ("loss", "eval_loss", "learning_rate"):
                    if k in ev:
                        progress[k] = ev[k]
                every = max(1, total // 50)
                if "eval_loss" in ev or step % every == 0 or step == total:
                    metrics = {k: v for k, v in ev.items() if k in ("loss", "eval_loss", "learning_rate", "epoch")}
                    self.store.add_event(job_id, f"step {step}/{total} " + " ".join(
                        f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in metrics.items()), data=ev)
            elif kind == "merge":
                self.store.update_job(job_id, stage="merging")
                self.store.add_event(job_id, "训练完成，合并 LoRA 权重")
            elif kind == "done":
                progress["train_loss"] = ev.get("train_loss")
            elif kind == "error":
                error = ev.get("message")
                self.store.add_event(job_id, f"训练出错：{error}", "error")
        self.store.update_job(job_id, progress=progress)
        return offset + len(complete.encode("utf-8")), progress, error

    async def _export(self, job: dict, base: Base, backend, job_dir: Path) -> None:
        merged, gguf = job_dir / "merged", job_dir / f"model.{config.GGUF_OUTTYPE}.gguf"
        try:
            rc, out = await _run(
                config.CONVERT_PYTHON, config.CONVERT_HF_SCRIPT, str(merged),
                "--outtype", config.GGUF_OUTTYPE, "--outfile", str(gguf),
            )
            if rc != 0:
                raise JobError(f"转换 GGUF 失败：{out[-500:]}")
            modelfile = f"FROM {gguf}\n" + await self._inherit_from_base(backend, base, job["format"])
            (job_dir / "Modelfile").write_text(modelfile)
            rc, out = await _run("ollama", "create", job["model_name"], "-f", str(job_dir / "Modelfile"),
                                 env={**os.environ, "OLLAMA_HOST": backend.url.removeprefix("http://")})
            if rc != 0:
                raise JobError(f"ollama create 失败：{_strip_ansi(out)[-500:]}")
        finally:
            # 合并权重和 GGUF 都很大：ollama 已把权重复制进自己的 blobs，这里不再需要
            gguf.unlink(missing_ok=True)
            shutil.rmtree(merged, ignore_errors=True)

    @staticmethod
    async def _inherit_from_base(backend, base: Base, fmt: str) -> str:
        """沿用基座在 ollama 中的 TEMPLATE / SYSTEM / PARAMETER（如 modelfiles/ 中配置的 stop、num_ctx）。
        - completion 格式：模板固定为 {{ .Prompt }}（train.py 已从 GGUF 中去掉 chat template，否则 ollama 会优先用它）。
        - chat 格式：基座模板是 GGUF 自带的 Jinja 模板时不复制（合并后的 GGUF 带着同一份，而 Modelfile 的
          TEMPLATE 只接受 Go 模板）；只复制 modelfiles/ 中自定义的 Go 模板。"""
        resp = await backend.client.post("/api/show", json={"model": base.ollama_name}, timeout=30)
        resp.raise_for_status()
        info = resp.json()
        lines = []
        if fmt == "completion":
            lines.append('TEMPLATE """{{ .Prompt }}"""')
        else:
            template = info.get("template") or ""
            if template and "{%" not in template:
                lines.append(f'TEMPLATE """{template}"""')
            if info.get("system"):
                lines.append(f'SYSTEM """{info["system"]}"""')
        for line in (info.get("parameters") or "").splitlines():
            key, _, value = line.strip().partition(" ")
            if key and value.strip():
                lines.append(f"PARAMETER {key} {value.strip()}")
        return "".join(f"{line}\n" for line in lines)

    async def _smoke_test(self, job: dict, backend) -> None:
        """用训练集第一条样本在刚建好的模型上生成一次，结果记入事件，便于确认模板和停止符正常。"""
        sample = first_sample(self.file_path(job["training_file"])) or {}
        options = {"temperature": 0, "num_predict": 128}
        if job["format"] == "completion":
            path, body = "/api/generate", {"model": job["model_name"], "prompt": sample.get("prompt", ""),
                                           "stream": False, "keep_alive": 0, "options": options}
        else:
            msgs = sample.get("messages", [])
            last_asst = max(i for i, m in enumerate(msgs) if m["role"] == "assistant")
            path, body = "/api/chat", {"model": job["model_name"], "messages": msgs[:last_asst],
                                       "stream": False, "keep_alive": 0, "options": options}
        try:
            resp = await backend.client.post(path, json=body, timeout=SMOKE_TEST_TIMEOUT)
            resp.raise_for_status()
            data = resp.json()
        except (httpx.HTTPError, ValueError) as e:
            raise JobError(f"冒烟测试失败，模型无法加载或生成：{e}")
        output = data.get("response") if "response" in data else (data.get("message") or {}).get("content")
        self.store.add_event(job["id"], f"冒烟测试（训练集第 1 条）输出：{output!r}，结束原因：{data.get('done_reason')}",
                             data={"output": output, "done_reason": data.get("done_reason")})


class JobError(Exception):
    pass


class JobCancelled(Exception):
    pass


def new_id(prefix: str) -> str:
    return f"{prefix}-{secrets.token_hex(8)}"


async def _terminate(proc: asyncio.subprocess.Process, grace: float = 30) -> None:
    """终止训练进程组：先 SIGTERM，超时再 SIGKILL。"""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, sig)
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(proc.wait(), timeout=grace)
            return


async def _run(*cmd: str, env: dict | None = None) -> tuple[int, str]:
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, env=env
    )
    out, _ = await proc.communicate()
    return proc.returncode, out.decode(errors="replace")


def _strip_ansi(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", text)


def _tail(path: Path, lines: int) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return ""
