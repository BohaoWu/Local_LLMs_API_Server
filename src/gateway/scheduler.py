"""优先级调度器：每张 GPU 跑一个 ollama 实例，请求按优先级分配到别人没在用的卡上。

- 卡被别人占用（见 gpus.py）就不往上分配。所有卡都被别人占用时，请求留在队列里等，卡空出来就照常分配；
  从请求到达和所有卡都被占用两者中较晚的时刻算起，等了 busy_wait 秒仍没有卡可用才返回“没有资源”，为 0 时立即返回。
  这样别人短时间用卡、或自己换模型时旧进程的显存还没释放干净（会被算成别人的）的一两秒，不会直接拒绝请求。
- 有可用的卡，但都在跑自己的请求时，按优先级排队，同优先级先来先服务。
- 有多张可用的卡时，优先选已经加载了所需模型的卡，省去加载时间；其次选没加载模型的卡；再次选编号小的卡。
- 只插队不打断：正在执行的请求不会被高优先级请求中断。
- 模型亲和：所需模型已在某张卡上加载时，只等那张卡（或用没加载任何模型的空卡），不挤掉别的卡上的模型；
  这样的请求在等名额时，后面其他模型的请求可以先执行。
- 减少换模型：换一次要几秒到几十秒（共享盘上的大模型更久）。一张卡换上新模型后，从第一个请求成功时起先连续服务
  min_dwell 秒：期间同级别、同模型的请求可以越过需要换模型的请求；卡刚空下来时也先等 IDLE_GRACE 秒，等客户端发来下一条。
  过了这段时间，需要换模型的请求就不再被越过，避免饿死。级别更高的请求不受这个限制。min_dwell 为 0 时关闭。
  其他模型排队的请求更多时，这段时间按比例缩短。高级别请求触发的换模型，不让同模型的低级别请求跟着越过别人。
  还没有请求成功就有请求失败时（模型不存在、加载失败、客户端断开），也不再允许越过，免得坏掉的模型一直占着卡。
- 每张卡可并行执行多个请求（slots_per_gpu），但同一时刻只跑同一个模型：OLLAMA_MAX_LOADED_MODELS=1 时，
  换模型要等上一个模型的请求全部结束，把不同模型的请求派到同一张卡只会在 ollama 内部干等。
- 微调任务用 reserve() 整卡预留：同样只用别人没在用、自己也没有推理请求在跑的卡，且推理队列为空时才预留；
  预留期间这张卡不再接推理请求，unreserve() 后恢复。
- 同一时刻最多占用 max_active_gpus 张卡（推理和微调都算）。达到上限时只往已占用的卡上分配，其余请求排队；
  占用的卡全部空闲后才可以换卡，所以某张卡被别人占用时仍能用另一张。空闲但还加载着模型的卡也算占用，优先复用。
"""
import asyncio
import contextlib
import heapq
import logging
import time
from collections import Counter
from dataclasses import dataclass, field

import httpx

from .gpus import GPUMonitor, GPUStatus
from .llm_request import LLMRequest

log = logging.getLogger(__name__)

# 自己的请求结束后这么多秒内，整卡利用率仍可能来自自己，不用来判断别人是否在用
RECENT_USE_SECONDS = 5.0
DISPATCH_INTERVAL = 1.0
# 最短驻留时间内，卡空下来后再等同模型的下一条请求这么多秒，才让给别的模型。
# 请求日志里，逐条或逐批发送的客户端几乎都在上一批结束后 0.1 秒内发来下一条
IDLE_GRACE = 0.5


class NoGPUAvailable(Exception):
    """所有 GPU 都被别人占用。"""


class GPUQueryError(Exception):
    """无法查询 GPU 状态（如 NVML 初始化失败），属于服务端故障，不是 GPU 忙。"""


@dataclass(eq=False)
class GPUBackend:
    """绑定到一张 GPU 的 ollama 实例。"""
    uuid: str
    url: str
    client: httpx.AsyncClient
    index: int | None = None
    running: int = 0
    last_used: float = field(default=float("-inf"))
    last_model: str | None = None
    last_priority: int = 0  # 最近一次分配到这张卡的请求的优先级
    # 以下几项从换上 last_model 时重新计
    confirmed: bool = False  # 是否已有请求成功，即模型确实加载好了
    dwell_from: float = field(default=float("-inf"))  # 驻留时间的起点；还没有请求完成时为正无穷，即一直在驻留时间内
    dwell_priority: int = 0  # 触发换模型的请求的优先级
    peak: int = 0  # 同时执行的请求数的最大值
    reserved_by: str | None = None  # 被微调任务独占时为任务 ID

    def __repr__(self) -> str:
        return f"GPU{self.index if self.index is not None else '?'}({self.url})"


def normalize_model(model: str | None) -> str | None:
    """与 Ollama 一致，没写 tag 视为 :latest。"""
    if model is None or ":" in model.rsplit("/", 1)[-1]:
        return model
    return f"{model}:latest"


class PriorityScheduler:
    def __init__(self, backends: list[GPUBackend], monitor: GPUMonitor, slots_per_gpu: int, max_active_gpus: int = 1,
                 min_dwell: float = 0.0, busy_wait: float = 0.0):
        if not backends:
            raise ValueError("至少需要一个 GPU 后端")
        if slots_per_gpu < 1:
            raise ValueError("slots_per_gpu 必须 >= 1")
        if max_active_gpus < 1:
            raise ValueError("max_active_gpus 必须 >= 1")
        if not min_dwell >= 0:
            raise ValueError("min_dwell 必须 >= 0")
        if not busy_wait >= 0:
            raise ValueError("busy_wait 必须 >= 0")
        self.backends = backends
        self._min_dwell = min_dwell
        self._busy_wait = busy_wait
        self._no_gpu_since: float | None = None  # 有请求在等、所有卡都被别人占用的起始时间
        self._grace_timer: asyncio.TimerHandle | None = None
        self._demand: Counter[tuple[int, str | None]] = Counter()  # (优先级, 模型) -> 排队的请求数，每次分配时更新
        self._monitor = monitor
        self._slots = slots_per_gpu
        self._max_active_gpus = max_active_gpus
        # 堆元素 (sort_key, future, request)，sort_key 唯一，不会比较到 future
        self._waiting: list[tuple[tuple[int, int], asyncio.Future, LLMRequest]] = []
        self._dispatch_lock = asyncio.Lock()

    @property
    def running(self) -> int:
        return sum(b.running for b in self.backends)

    @property
    def waiting(self) -> int:
        return sum(1 for _, fut, _ in self._waiting if not fut.done())

    async def acquire(self, req: LLMRequest) -> GPUBackend:
        """等待分配 GPU。所有卡都被别人占用、等了 busy_wait 秒仍没有卡时抛出 NoGPUAvailable，无法查询 GPU 状态时抛出 GPUQueryError；
        被取消（如客户端断开）时自动退出队列。"""
        fut = asyncio.get_running_loop().create_future()
        heapq.heappush(self._waiting, (req.sort_key, fut, req))
        try:
            await self.dispatch()
            if not fut.done():
                log.info("排队 %r，运行中 %d，等待 %d", req, self.running, self.waiting)
            return await fut
        except BaseException:
            # 已经分到卡但还没来得及恢复执行就被取消了，要把名额还回去；其他异常也不能把请求留在队列里
            if fut.done() and not fut.cancelled() and fut.exception() is None:
                self.release(fut.result(), ok=False)
            else:
                fut.cancel()
            raise

    def release(self, backend: GPUBackend, ok: bool = True) -> None:
        """归还名额。ok 表示模型确实处理了这个请求；模型不存在、加载失败、开始输出前就断开或超时等为 False。"""
        backend.running -= 1
        backend.last_used = time.monotonic()
        if not backend.confirmed:
            if ok:
                backend.confirmed = True
                backend.dwell_from = backend.last_used
            else:
                backend.dwell_from = float("-inf")  # 有请求成功之前不再让后来的请求越过
                if backend.running == 0:
                    backend.last_model = None  # 没有一个成功，不知道卡上现在是哪个模型
        asyncio.get_running_loop().create_task(self.dispatch())

    async def detect_loaded_models(self) -> None:
        """网关启动时调用：重启前加载的模型可能还在卡上，问 Ollama 是哪个，免得换卡重复加载。"""
        async def detect(backend: GPUBackend) -> None:
            try:
                resp = await backend.client.get("/api/ps", timeout=3)
                resp.raise_for_status()
                models = [m["name"] for m in resp.json()["models"]]
            except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
                log.info("查询 %r 已加载的模型失败：%r", backend, e)
                return
            if models and backend.running == 0:
                backend.last_model, backend.confirmed = normalize_model(models[0]), True
                log.info("%r 上已加载 %s", backend, models[0])

        await asyncio.gather(*(detect(b) for b in self.backends))

    async def run_dispatcher(self) -> None:
        """后台定期重新分配：别人释放了 GPU 时，排队的请求能及时开始执行。"""
        while True:
            await asyncio.sleep(DISPATCH_INTERVAL)
            if self.waiting:
                with contextlib.suppress(Exception):
                    await self.dispatch()

    async def dispatch(self) -> None:
        async with self._dispatch_lock:
            self._drop_done()
            if not self._waiting:
                self._no_gpu_since = None
                return
            status = await self._monitor.status()
            if self._monitor.error is not None:
                self._reject_all(GPUQueryError(self._monitor.error))
                return
            usable = [b for b in self.backends if self._usable(b, status)]
            now = time.monotonic()
            if not usable:
                if self._no_gpu_since is None:
                    self._no_gpu_since = now
                    if self._busy_wait > 0:
                        log.info("所有 GPU 都被别人占用，%d 个请求排队等待，每个最多等 %g 秒", self.waiting, self._busy_wait)
                expired = []
                for _, fut, req in self._waiting:
                    if not fut.done():
                        self._note_blocked(req, usable, usable, status)
                        if now - max(self._no_gpu_since, req.created_at) >= self._busy_wait:
                            expired.append(fut)
                for fut in expired:
                    fut.set_exception(NoGPUAvailable())
                if expired:
                    log.info("所有 GPU 都被别人占用，拒绝 %d 个请求，还有 %d 个在等", len(expired), self.waiting)
                    self._drop_done()
                return
            if self._no_gpu_since is not None:
                log.info("有 GPU 可用了，所有卡被别人占用持续了 %.1f 秒", now - self._no_gpu_since)
                self._no_gpu_since = None
            self._demand = Counter((req.priority, normalize_model(req.model)) for _, fut, req in self._waiting if not fut.done())
            switching: LLMRequest | None = None  # 排在最前面的、在等卡空出来换模型的请求
            for _, fut, req in sorted(self._waiting, key=lambda w: w[0]):
                if fut.done():
                    continue
                model = normalize_model(req.model)
                active = self._active()
                pool = usable if len(active) < self._max_active_gpus else [b for b in usable if b in active]
                held = [b for b in usable if self._holds(b, status)]
                if len(held) >= self._max_active_gpus:
                    pool = [b for b in pool if b in held]
                free = pool
                if switching is not None:
                    # 前面有请求在等换模型：只有同级别的请求能越过它，而且只能去还在驻留时间内、已加载所需模型的卡
                    free = [b for b in free if req.priority == switching.priority and b.last_model == model
                            and req.priority >= b.dwell_priority and self._holds(b, status)
                            and self._dwelling(b, req.priority)]
                free = [b for b in free if b.running < self._slots and (b.running == 0 or b.last_model == model)
                        and not self._in_grace(b, req, status)]
                home = [b for b in held if b.last_model == model]
                if home:
                    # 模型已在某张卡上：只等那张卡或用完全空的卡，不挤掉别的卡上的模型，避免两个模型在卡之间来回换
                    free = [b for b in free if b in home or not self._holds(b, status)]
                if not free:
                    self._note_blocked(req, usable, pool, status)
                    # home 能用时只是在等那张卡的名额，很快会轮到，后面其他模型的请求可以先走；
                    # 否则要等别的卡空出来：后面的请求不能随意越过它，避免饿死
                    if switching is None and not any(b in pool for b in home):
                        switching = req
                    continue
                backend = self._pick(free, req, status)
                if backend.last_model != model or not self._holds(backend, status):
                    backend.confirmed, backend.dwell_from = False, float("inf")  # 要重新加载模型，驻留时间重新计
                    backend.dwell_priority, backend.peak = req.priority, 0
                backend.running += 1
                backend.peak = max(backend.peak, backend.running)
                self._demand[req.priority, model] -= 1
                backend.last_model = model
                backend.last_priority = req.priority
                fut.set_result(backend)
            self._drop_done()
            self._schedule_grace_end(status)

    async def reserve(self, owner: str) -> GPUBackend | None:
        """为微调任务整卡预留一张空闲 GPU，没有空闲卡或推理队列不为空时返回 None。"""
        async with self._dispatch_lock:
            self._drop_done()
            if self._waiting or len(self._active()) >= self._max_active_gpus:
                return None
            status = await self._monitor.status()
            free = [b for b in self.backends if b.running == 0 and self._usable(b, status)]
            if not free:
                return None
            backend = min(free, key=lambda b: b.index if b.index is not None else 1 << 30)
            backend.reserved_by = owner
            log.info("%r 已预留给微调任务 %s", backend, owner)
            return backend

    def unreserve(self, backend: GPUBackend) -> None:
        log.info("%r 结束预留（%s）", backend, backend.reserved_by)
        backend.reserved_by = None
        # 刚训练完的几秒内整卡利用率仍是自己造成的，不能据此判断别人在用
        backend.last_used = time.monotonic()
        asyncio.get_running_loop().create_task(self.dispatch())

    @staticmethod
    def _holds(backend: GPUBackend, status: dict[str, GPUStatus]) -> bool:
        """这张卡上是否加载着自己的模型（在跑请求，或 keep_alive 期间还留在显存里）。"""
        gpu = status.get(backend.uuid)
        return backend.running > 0 or (gpu is not None and gpu.memory_ours > 0)

    def _dwelling(self, backend: GPUBackend, priority: int) -> bool:
        """相对于 priority 级别的其他模型请求，这张卡是否还在当前模型的最短驻留时间内。
        其他模型排队的请求比当前模型的多时，按比例缩短，免得少量请求占着卡，让大量请求干等。"""
        if self._min_dwell <= 0:
            return False
        own = max(backend.peak, backend.running + self._demand[priority, backend.last_model])
        other = sum(n for (p, m), n in self._demand.items() if p == priority and m != backend.last_model)
        return time.monotonic() < backend.dwell_from + self._min_dwell * min(1.0, own / max(other, 1))

    def _grace_left(self, backend: GPUBackend, priority: int, status: dict[str, GPUStatus]) -> float:
        """卡刚空下来时，相对于 priority 级别的其他模型请求，还要为当前模型保留多少秒；不保留时 <= 0。"""
        if backend.running > 0 or priority > backend.last_priority or not self._dwelling(backend, priority) or not self._holds(backend, status):
            return 0.0
        return backend.last_used + IDLE_GRACE - time.monotonic()

    def _in_grace(self, backend: GPUBackend, req: LLMRequest, status: dict[str, GPUStatus]) -> bool:
        """这张卡正为别的模型保留，req 要再等一下。级别更高的请求不用等。"""
        return backend.last_model != normalize_model(req.model) and self._grace_left(backend, req.priority, status) > 0

    def _schedule_grace_end(self, status: dict[str, GPUStatus]) -> None:
        """还有请求在等时，宽限期一结束就重新分配，不用等下一次定期分配。"""
        if self._grace_timer is not None:
            self._grace_timer.cancel()
            self._grace_timer = None
        priorities = {req.priority for _, _, req in self._waiting}
        left = [t for b in self.backends for p in priorities if (t := self._grace_left(b, p, status)) > 0]
        if left:
            loop = asyncio.get_running_loop()
            self._grace_timer = loop.call_later(min(left), lambda: loop.create_task(self.dispatch()))

    def _note_blocked(self, req: LLMRequest, usable: list[GPUBackend], pool: list[GPUBackend],
                      status: dict[str, GPUStatus]) -> None:
        """记下每张卡这次为什么没分给 req，写进请求日志的 blocked 字段。
        usable 是别人没在用的卡，pool 是其中没有超出 max_active_gpus 限制的。"""
        model = normalize_model(req.model)
        for i, b in enumerate(self.backends):
            gpu = status.get(b.uuid)
            if b.reserved_by is not None:
                reason = "finetune"
            elif gpu is None:
                reason = "unknown"
            elif b not in usable:
                reason = "others_memory" if gpu.memory_others >= self._monitor.max_memory_others else "others_util"
            elif b not in pool:
                reason = "gpu_limit"
            elif b.last_model != model and self._holds(b, status):
                reason = "other_model"
            elif b.running >= self._slots:
                reason = "full"
            else:
                reason = "yield"  # 有名额，但要让给排在前面、等着换模型的请求
            reasons = req.blocked.setdefault(str(b.index if b.index is not None else i), [])
            if reason not in reasons:
                reasons.append(reason)

    def _active(self) -> list[GPUBackend]:
        """正在跑自己的推理请求或被微调预留的卡。"""
        return [b for b in self.backends if b.running > 0 or b.reserved_by is not None]

    def _usable(self, backend: GPUBackend, status: dict[str, GPUStatus]) -> bool:
        if backend.reserved_by is not None:
            return False
        gpu = status.get(backend.uuid)
        if gpu is not None:
            backend.index = gpu.index
        recently_ours = backend.running > 0 or time.monotonic() - backend.last_used < RECENT_USE_SECONDS
        return self._monitor.is_free(gpu, ignore_utilization=recently_ours)

    def _pick(self, free: list[GPUBackend], req: LLMRequest, status: dict[str, GPUStatus]) -> GPUBackend:
        def loaded(b: GPUBackend) -> bool:
            gpu = status.get(b.uuid)
            return b.last_model == normalize_model(req.model) and gpu is not None and gpu.memory_ours > 0

        def evicts(b: GPUBackend) -> bool:
            # last_model 为 None 时不知道卡上是哪个模型，可能正是所需的，不回避
            return b.last_model is not None and self._holds(b, status)

        return min(free, key=lambda b: (not loaded(b), evicts(b), b.index if b.index is not None else 1 << 30))

    def _reject_all(self, exc: Exception) -> None:
        rejected = 0
        while self._waiting:
            _, fut, _ = heapq.heappop(self._waiting)
            if not fut.done():
                fut.set_exception(exc)
                rejected += 1
        log.info("没有可用的 GPU（%s），拒绝 %d 个请求", type(exc).__name__, rejected)

    def _drop_done(self) -> None:
        if any(fut.done() for _, fut, _ in self._waiting):
            self._waiting = [w for w in self._waiting if not w[1].done()]
            heapq.heapify(self._waiting)
