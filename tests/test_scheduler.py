"""调度器测试：用虚拟时钟和模拟的 GPU 驱动真实的 PriorityScheduler，不需要 GPU 和 Ollama，几秒跑完。

运行：cd src && /opt/gateway-venv/bin/python -m unittest discover -s ../tests -v
"""
import asyncio
import contextlib
import heapq
import logging
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from gateway import llm_request, scheduler as sched  # noqa: E402
from gateway.gpus import GPUMonitor, GPUStatus  # noqa: E402

logging.getLogger("gateway").setLevel(logging.ERROR)

BIG, SMALL, THIRD = "big:72b", "small:7b", "third:7b"
LOAD = {BIG: 9.0, SMALL: 5.0, THIRD: 5.0}


class VirtualLoop(asyncio.SelectorEventLoop):
    """没有就绪的回调时直接把时钟拨到下一个定时器，sleep 不真的等待。"""
    now = 1000.0

    def time(self) -> float:
        return self.now

    def _run_once(self):
        # 已取消的定时器要先清掉（与 BaseEventLoop._run_once 相同），否则会按它拨时钟，再真的等到下一个定时器
        while self._scheduled and self._scheduled[0]._cancelled:
            self._timer_cancelled_count -= 1
            heapq.heappop(self._scheduled)._scheduled = False
        if not self._ready and self._scheduled:
            self.now = max(self.now, self._scheduled[0]._when)
        super()._run_once()


class FakeMonitor(GPUMonitor):
    def __init__(self, gpus):
        super().__init__(max_memory_others=1024, max_utilization=10)
        self.gpus = gpus

    async def status(self):
        return {g.uuid: GPUStatus(g.index, g.uuid, g.others + g.ours, g.ours, g.util) for g in self.gpus if g.visible}


class FakeGPU:
    """模拟一张卡上的 Ollama：同一时刻只加载一个模型，换模型要等前一个模型的请求结束。"""

    def __init__(self, index):
        self.index, self.uuid = index, f"GPU-{index}"
        self.others, self.util, self.visible = 0, 0, True
        self.model, self.ready_at, self.loads = None, 0.0, 0

    @property
    def ours(self):
        return 20000 if self.model else 0

    async def get(self, path, timeout):
        """GET /api/ps"""
        models = [{"name": self.model}] if self.model else []
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"models": models})

    async def run(self, model, seconds):
        loop = asyncio.get_running_loop()
        if self.model != model:
            self.model, self.ready_at, self.loads = model, loop.time() + LOAD[model], self.loads + 1
        await asyncio.sleep(max(self.ready_at - loop.time(), 0) + seconds)


class Env:
    def __init__(self, gpus=1, slots=4, max_active=2, min_dwell=60.0, module=sched, busy_wait=None):
        self.gpus = [FakeGPU(i) for i in range(gpus)]
        self.monitor = FakeMonitor(self.gpus)
        backends = [module.GPUBackend(uuid=g.uuid, url=g.uuid, client=g) for g in self.gpus]
        args = (backends, self.monitor, slots, max_active)
        kwargs = {} if busy_wait is None else {"busy_wait": busy_wait}
        self.s = (module.PriorityScheduler(*args, min_dwell, **kwargs) if min_dwell is not None
                  else module.PriorityScheduler(*args, **kwargs))
        self.done = []  # (模型, 等待秒数, 卡)
        self.dispatcher = asyncio.get_running_loop().create_task(self.s.run_dispatcher())

    async def call(self, model, seconds, priority=1, fail=False):
        """fail 表示 Ollama 过了 seconds 秒后报错，没有加载模型。"""
        loop = asyncio.get_running_loop()
        key = SimpleNamespace(priority=priority, name="t", level=SimpleNamespace(name="T"))
        req = llm_request.LLMRequest(api_key=key, method="POST", path="v1/chat/completions", body=b"", model=model,
                                     created_at=loop.time())
        start = loop.time()
        backend = await self.s.acquire(req)
        wait = loop.time() - start
        gpu = next(g for g in self.gpus if g.uuid == backend.uuid)
        same = {m for m, _ in getattr(gpu, "active", [])} - {model}
        assert not same, f"同一张卡上同时跑了 {same} 和 {model}"
        gpu.active = getattr(gpu, "active", []) + [(model, id(req))]
        assert len(gpu.active) <= self.s._slots
        ok = False
        try:
            await (asyncio.sleep(seconds) if fail else gpu.run(model, seconds))
            ok = not fail
        finally:
            gpu.active.remove((model, id(req)))
            self.s.release(backend, ok)
        self.done.append((model, wait, gpu.index))
        return req

    async def worker(self, model, seconds, until, priority=1, gap=0.01, fail=False):
        """一个接一个发请求的客户端。"""
        loop = asyncio.get_running_loop()
        while loop.time() < until:
            await self.call(model, seconds() if callable(seconds) else seconds, priority, fail)
            await asyncio.sleep(gap)

    async def batches(self, model, seconds, size, until, gap=0.01):
        """整批返回后才发下一批的客户端。"""
        loop = asyncio.get_running_loop()
        while loop.time() < until:
            await asyncio.gather(*(self.call(model, seconds) for _ in range(size)))
            await asyncio.sleep(gap)

    @property
    def loads(self):
        return sum(g.loads for g in self.gpus)

    def count(self, model):
        return sum(m == model for m, _, _ in self.done)

    def max_wait(self, model):
        return max(w for m, w, _ in self.done if m == model)


def run(coro_fn):
    loop = VirtualLoop()
    fake_time = SimpleNamespace(monotonic=loop.time)
    try:
        with mock.patch.object(sched, "time", fake_time), mock.patch.object(llm_request, "time", fake_time):
            # created_at 的 default_factory 在类定义时就绑定了真实时钟，Env.call 里另外传入
            return loop.run_until_complete(coro_fn())
    finally:
        for t in asyncio.all_tasks(loop):
            t.cancel()
        loop.run_until_complete(asyncio.sleep(0))
        loop.close()


async def mixed_load(env, seconds=1800, batch=False):
    """两个模型的客户端各 4 并发，共用一张卡。"""
    rnd = random.Random(0)
    until = asyncio.get_running_loop().time() + seconds
    if batch:
        await asyncio.gather(env.batches(BIG, 2.5, 4, until), env.batches(SMALL, 0.2, 4, until))
    else:
        await asyncio.gather(
            *(env.worker(BIG, lambda: rnd.uniform(1, 4), until) for _ in range(4)),
            *(env.worker(SMALL, lambda: rnd.uniform(0.1, 0.3), until) for _ in range(4)),
        )


class DwellTest(unittest.TestCase):
    def test_fewer_switches(self):
        for batch in (False, True):
            with self.subTest(batch=batch):
                async def go(dwell):
                    env = Env(min_dwell=dwell)
                    await mixed_load(env, batch=batch)
                    return env
                off, on = run(lambda: go(0)), run(lambda: go(60))
                self.assertGreater(off.loads, 150)  # 为 0 时确实关闭
                self.assertLess(on.loads * 4, off.loads)
                for model in (BIG, SMALL):
                    self.assertGreater(on.count(model), off.count(model))
                    # 对方的驻留时间 + 收尾 + 加载
                    self.assertLess(on.max_wait(model), 60 + 4 + 9 + 5)

    def test_old_tenancy_switches_at_once(self):
        """当前模型早已过了驻留时间时，别的模型不会多等，与关闭驻留时间时一样。"""
        async def go(dwell):
            env = Env(min_dwell=dwell)
            t0 = asyncio.get_running_loop().time()
            workers = asyncio.gather(*(env.worker(BIG, 3, t0 + 300) for _ in range(6)))
            await asyncio.sleep(200)
            await env.call(SMALL, 0.2)
            wait = env.max_wait(SMALL)
            await workers
            return wait
        self.assertEqual(run(lambda: go(60)), run(lambda: go(0)))

    def test_higher_priority_not_delayed(self):
        """级别更高的请求只等在跑的请求结束，不等驻留时间，也不等宽限期。"""
        async def go(idle):
            env = Env()
            t0 = asyncio.get_running_loop().time()
            if idle:
                await env.call(BIG, 1)
                await env.call(SMALL, 0.2, priority=6)
                return env.max_wait(SMALL)
            workers = asyncio.gather(*(env.worker(BIG, 3, t0 + 60) for _ in range(6)))
            await asyncio.sleep(20)
            await env.call(SMALL, 0.2, priority=6)
            wait = env.max_wait(SMALL)
            await workers
            return wait
        self.assertLess(run(lambda: go(False)), 3.5)
        self.assertLess(run(lambda: go(True)), 0.01)

    def test_lower_priority_cannot_overtake(self):
        """等着换模型的请求不会被级别更低的请求越过。"""
        async def go():
            env = Env(slots=1)
            order = []

            async def call(model, seconds, priority, name):
                await env.call(model, seconds, priority)
                order.append(name)
            first = asyncio.create_task(call(BIG, 5, 3, "first"))
            await asyncio.sleep(1)
            tasks = [asyncio.create_task(call(SMALL, 1, 3, "switch")), asyncio.create_task(call(BIG, 1, 2, "low"))]
            await asyncio.gather(first, *tasks)
            return order
        self.assertEqual(run(go), ["first", "switch", "low"])

    def test_zero_disables(self):
        """min_dwell 为 0 时，即使当前模型还在加载，需要换模型的请求也不会被越过。"""
        async def go(dwell):
            env = Env(slots=2, min_dwell=dwell)
            first = asyncio.create_task(env.call(BIG, 1))
            await asyncio.sleep(1)
            await asyncio.gather(first, env.call(SMALL, 1), env.call(BIG, 1))
            return [m for m, _, _ in env.done]
        self.assertEqual(run(lambda: go(0)), [BIG, SMALL, BIG])
        self.assertEqual(run(lambda: go(60)), [BIG, BIG, SMALL])

    def test_grace_ends_promptly(self):
        """卡空下来又没有同模型请求时，宽限期一到就换，不等下一次定期分配。"""
        async def go():
            env = Env()
            await env.call(BIG, 1.03)
            await env.call(SMALL, 0.2)
            return env.max_wait(SMALL)
        wait = run(go)
        self.assertGreaterEqual(wait, sched.IDLE_GRACE - 0.01)
        self.assertLess(wait, sched.IDLE_GRACE + 0.05)

    def test_slow_load_does_not_use_up_dwell(self):
        """加载时间比驻留时间还长时，加载完仍能连续服务。"""
        async def go():
            env = Env()
            until = asyncio.get_running_loop().time() + 1800
            await asyncio.gather(*(env.worker(m, 2, until) for m in (BIG, SMALL) for _ in range(4)))
            return env
        with mock.patch.dict(LOAD, {BIG: 100.0}):
            env = run(go)
        self.assertLess(env.loads, 20)
        self.assertGreater(env.count(BIG), 500)

    def test_light_model_does_not_hold_back_backlog(self):
        """一个模型积压很多、另一个只有零星请求时，积压的模型不比关闭驻留时间时慢。"""
        async def go(dwell):
            env = Env(min_dwell=dwell)
            until = asyncio.get_running_loop().time() + 1800
            await asyncio.gather(*(env.worker(BIG, 2.5, until) for _ in range(48)), env.worker(SMALL, 0.2, until))
            return env.count(BIG)
        self.assertGreater(run(lambda: go(60)), run(lambda: go(0)) * 0.98)

    def test_dwell_belongs_to_priority_that_switched(self):
        """高级别请求触发换模型后，同模型的低级别请求不能借此越过先到的低级别请求。"""
        async def go():
            env = Env(slots=2)
            first = asyncio.create_task(env.call(BIG, 5))
            await asyncio.sleep(1)
            high = asyncio.create_task(env.call(SMALL, 5, priority=6))
            waiting = asyncio.create_task(env.call(BIG, 1))  # 有 home，不挡后面的请求
            await asyncio.sleep(14)  # 此时卡上是 high 的 SMALL
            blocked = asyncio.create_task(env.call(THIRD, 1))
            await asyncio.sleep(0)
            low = asyncio.create_task(env.call(SMALL, 1))
            await asyncio.gather(first, high, waiting, blocked, low)
            return [m for m, _, _ in env.done]
        order = run(go)
        self.assertLess(order.index(THIRD), len(order) - 1 - order[::-1].index(SMALL))

    def test_no_grace_after_dwell(self):
        """过了驻留时间后，卡一空下来就换，不再等宽限期。"""
        async def go():
            env = Env(slots=1)
            await env.call(BIG, 1)
            await asyncio.gather(env.call(BIG, 80), env.call(SMALL, 0.2))
            return env.max_wait(SMALL)
        self.assertLess(run(go), 80.1)

    def test_dwell_restarts_after_unload(self):
        """模型空闲卸载后重新加载，驻留时间重新计。"""
        async def go():
            env = Env()
            await env.call(BIG, 1)
            await asyncio.sleep(200)
            env.gpus[0].model = None
            t0 = asyncio.get_running_loop().time()
            workers = asyncio.gather(*(env.worker(BIG, 1, t0 + 60) for _ in range(4)))
            await asyncio.sleep(15)
            await env.call(SMALL, 0.2)
            await workers
            return env.max_wait(SMALL)
        self.assertGreater(run(go), 30)

    def test_unknown_model_gets_no_protection(self):
        """循环请求不存在的模型的客户端，不能靠驻留时间和宽限期挡住正常的模型。"""
        async def go(fail):
            env = Env()
            until = asyncio.get_running_loop().time() + 1200
            bad = [env.worker("typo:1", 0.005, until, gap=0.05, fail=True)] if fail else []
            await asyncio.gather(*(env.worker(BIG, 3, until) for _ in range(4)), *bad)
            return env
        env, alone = run(lambda: go(True)), run(lambda: go(False))
        self.assertLess(env.max_wait(BIG), 5)
        self.assertGreater(env.count(BIG), alone.count(BIG) * 0.5)

    def test_failing_load_cannot_hold_gpu(self):
        """加载总是失败的模型，即使请求首尾相接，也不能一直占着卡。"""
        async def go():
            env = Env()
            until = asyncio.get_running_loop().time() + 300

            async def bad(delay):
                await asyncio.sleep(delay)
                await env.worker("broken:72b", 8, until, fail=True)
            tasks = asyncio.gather(*(bad(i * 2) for i in range(6)))
            await asyncio.sleep(20)
            await env.call(SMALL, 0.2)
            await tasks
            return env.max_wait(SMALL)
        self.assertLess(run(go), 20)

    def test_disconnect_during_load_keeps_dwell(self):
        """加载期间有客户端断开，不影响加载完以后的连续服务。"""
        async def go(drop):
            env = Env()
            until = asyncio.get_running_loop().time() + 1800

            async def impatient():
                while asyncio.get_running_loop().time() < until:
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(env.call(BIG, 2), 20)
                    await asyncio.sleep(1)
            await asyncio.gather(*(env.worker(m, 2, until) for m in (BIG, SMALL) for _ in range(4)),
                                 *([impatient()] if drop else []))
            return env.count(BIG)
        with mock.patch.dict(LOAD, {BIG: 100.0}):
            self.assertGreater(run(lambda: go(True)), run(lambda: go(False)) * 0.8)

    def test_three_models_no_starvation(self):
        async def go():
            env = Env()
            until = asyncio.get_running_loop().time() + 3600
            await asyncio.gather(*(env.worker(m, 2, until) for m in (BIG, SMALL, THIRD) for _ in range(4)))
            return env
        env = run(go)
        for model in (BIG, SMALL, THIRD):
            self.assertLess(env.max_wait(model), 200)


class PlacementTest(unittest.TestCase):
    def test_second_model_uses_empty_gpu(self):
        """另一张卡空着时，不挤掉已加载的模型。"""
        async def go(max_active):
            env = Env(gpus=2, max_active=max_active)
            await env.call(BIG, 1)
            await asyncio.sleep(10)
            await env.call(SMALL, 1)
            return [gpu for _, _, gpu in env.done]
        self.assertEqual(run(lambda: go(2)), [0, 1])
        self.assertEqual(run(lambda: go(1)), [0, 0])  # 只许用一张卡时不多占一张

    def test_gpu_limit_does_not_starve(self):
        """只许用一张卡时，宽限期不会把别的模型挤到第二张卡上，原来的模型也不会被一直越过。"""
        async def go():
            env = Env(gpus=2, max_active=1)
            until = asyncio.get_running_loop().time() + 200
            await env.call(BIG, 1)
            small = asyncio.gather(*(env.worker(SMALL, 2, until) for _ in range(6)))
            await asyncio.sleep(1)
            await env.call(BIG, 1, priority=6)
            await small
            return env
        env = run(go)
        self.assertEqual({gpu for _, _, gpu in env.done}, {0})
        self.assertLess(env.max_wait(BIG), 10)

    def test_home_beyond_gpu_limit(self):
        """所需模型留在一张因数量限制不能用的卡上时，请求不会被另一张卡上的模型一直越过。"""
        async def go():
            env = Env(gpus=2, max_active=1)
            until = asyncio.get_running_loop().time() + 300
            await env.call(BIG, 1)
            env.gpus[0].others = 5000
            small = asyncio.gather(*(env.worker(SMALL, 2, until) for _ in range(6)))
            await asyncio.sleep(100)
            env.gpus[0].others = 0
            await env.call(BIG, 1)
            await small
            return env.max_wait(BIG)
        self.assertLess(run(go), 5)

    def test_loaded_model_detected_after_restart(self):
        """网关重启后知道卡上还留着哪个模型，不在另一张卡上重复加载。"""
        async def go():
            env = Env(gpus=2)
            env.gpus[0].model, env.gpus[1].model = SMALL, BIG
            await env.s.detect_loaded_models()
            await asyncio.gather(*(env.call(m, 1) for m in (BIG, SMALL) for _ in range(4)))
            return env
        env = run(go)
        self.assertEqual((env.loads, env.max_wait(BIG), env.max_wait(SMALL)), (0, 0, 0))

    def test_unknown_loaded_model_is_reused(self):
        """查不到卡上是哪个模型时，不因此多占一张卡。"""
        async def go():
            env = Env(gpus=2)
            env.gpus[0].model = BIG
            await env.call(BIG, 1)
            return env
        self.assertEqual(run(go).loads, 0)

    def test_two_models_two_gpus(self):
        async def go():
            env = Env(gpus=2)
            await mixed_load(env, 600)
            return env
        self.assertEqual(run(go).loads, 2)

    def test_random_load_invariants(self):
        """随机负载：不混跑、不超名额（在 Env.call 里检查），全部完成，没有名额泄漏。"""
        for seed in range(20):
            async def go():
                rnd = random.Random(seed)
                env = Env(gpus=rnd.choice([1, 2]), slots=rnd.choice([1, 4]), max_active=rnd.choice([1, 2]))
                tasks = []
                for _ in range(300):
                    tasks.append(asyncio.create_task(env.call(
                        rnd.choice([BIG, SMALL, THIRD]), rnd.uniform(0.05, 5), rnd.choice([1, 1, 1, 6]))))
                    if rnd.random() < 0.1:
                        rnd.choice(tasks).cancel()
                    await asyncio.sleep(rnd.expovariate(2))
                results = await asyncio.gather(*tasks, return_exceptions=True)
                errors = [r for r in results if isinstance(r, Exception)]
                return env, errors
            env, errors = run(go)
            self.assertEqual(errors, [])
            self.assertEqual((env.s.running, env.s.waiting), (0, 0))


class BlockedReasonTest(unittest.TestCase):
    def test_reasons(self):
        async def go():
            env = Env(gpus=2, slots=1)
            env.gpus[1].others = 5000
            first = asyncio.create_task(env.call(BIG, 5))
            await asyncio.sleep(1)
            second, third = await asyncio.gather(env.call(BIG, 1), env.call(SMALL, 1))
            return (await first).blocked, second.blocked, third.blocked
        first, second, third = run(go)
        self.assertEqual(first, {})
        self.assertEqual(second, {"0": ["full"], "1": ["others_memory"]})
        self.assertEqual(third, {"0": ["other_model"], "1": ["others_memory"]})

    def test_all_gpus_taken(self):
        async def go():
            env = Env(gpus=2)
            for g in env.gpus:
                g.others = 5000
            key = SimpleNamespace(priority=1, name="t", level=SimpleNamespace(name="T"))
            req = llm_request.LLMRequest(api_key=key, method="POST", path="x", body=b"", model=BIG,
                                         created_at=asyncio.get_running_loop().time())
            with self.assertRaises(sched.NoGPUAvailable):
                await env.s.acquire(req)
            return req.blocked
        self.assertEqual(run(go), {"0": ["others_memory"], "1": ["others_memory"]})

    def test_yield_and_finetune(self):
        """原因会累积：先是名额满，然后让给等着换模型的请求。"""
        async def go():
            env = Env(gpus=2, slots=2, min_dwell=0)
            await env.s.reserve("job")  # 占住 GPU0
            tasks = [asyncio.create_task(env.call(BIG, t)) for t in (3, 6)]
            await asyncio.sleep(1)
            tasks += [asyncio.create_task(env.call(m, 1)) for m in (SMALL, BIG)]
            return [(await t).blocked for t in tasks]
        *_, small, big = run(go)
        self.assertEqual(small, {"0": ["finetune"], "1": ["other_model"]})
        self.assertEqual(big, {"0": ["finetune"], "1": ["full", "yield", "other_model"]})

    def test_util_and_missing_gpu(self):
        async def go():
            env = Env(gpus=3, slots=1, max_active=3)
            env.gpus[1].util, env.gpus[2].visible = 90, False
            tasks = [asyncio.create_task(env.call(BIG, 1)) for _ in range(2)]
            return [(await t).blocked for t in tasks][1]
        self.assertEqual(run(go), {"0": ["full"], "1": ["others_util"], "2": ["unknown"]})

    def test_gpu_limit(self):
        async def go():
            env = Env(gpus=2, slots=1, max_active=1)
            first = asyncio.create_task(env.call(BIG, 5))
            await asyncio.sleep(1)
            second = await env.call(BIG, 1)
            await first
            return second.blocked
        self.assertEqual(run(go), {"0": ["full"], "1": ["gpu_limit"]})


class BusyWaitTest(unittest.TestCase):
    """所有卡都被别人占用时先排队，等满 busy_wait 秒仍没有卡才拒绝。"""

    def test_served_when_freed(self):
        async def go():
            env = Env(gpus=2, busy_wait=30)
            for g in env.gpus:
                g.others = 5000
            asyncio.get_running_loop().call_later(10, setattr, env.gpus[1], "others", 0)
            req = await env.call(SMALL, 1)
            return req.blocked, env.done
        blocked, [(_, wait, gpu)] = run(go)
        self.assertEqual(blocked, {"0": ["others_memory"], "1": ["others_memory"]})
        self.assertEqual(gpu, 1)
        self.assertTrue(10 <= wait <= 11, wait)

    def test_rejected_after_wait(self):
        """已在排队的请求从所有卡被占用时算起，新来的从到达时算起，各等 busy_wait 秒。"""
        async def go():
            env = Env(gpus=1, slots=1, busy_wait=30)
            loop = asyncio.get_running_loop()
            t0 = loop.time()

            async def attempt(delay, seconds=1):
                await asyncio.sleep(delay)
                try:
                    await env.call(BIG, seconds)
                    return "ok"
                except sched.NoGPUAvailable:
                    return loop.time() - t0
            # 自己的一个请求跑着，后面一个在排队，第 50 秒别人占了这张卡，第 60 秒又来一个
            loop.call_later(50, setattr, env.gpus[0], "others", 5000)
            return await asyncio.gather(attempt(0, 100), attempt(1), attempt(60))
        running, queued, late = run(go)
        self.assertEqual(running, "ok")  # 已经在跑的不受影响
        self.assertTrue(80 <= queued <= 81, queued)
        self.assertTrue(90 <= late <= 91, late)

    def test_zero_rejects_at_once(self):
        async def go():
            env = Env(gpus=1, busy_wait=0)
            env.gpus[0].others = 5000
            loop = asyncio.get_running_loop()
            start = loop.time()
            with self.assertRaises(sched.NoGPUAvailable):
                await env.call(BIG, 1)
            return loop.time() - start
        self.assertEqual(run(go), 0)


class ErrorTest(unittest.TestCase):
    def test_unexpected_error_leaves_no_orphan(self):
        """分配时出现意外异常，请求不能留在队列里，之后又占走一个名额。"""
        async def go():
            env = Env()
            with mock.patch.object(env.monitor, "status", side_effect=ZeroDivisionError):
                with self.assertRaises(ZeroDivisionError):
                    await env.call(BIG, 1)
            await env.call(BIG, 1)
            await asyncio.sleep(5)
            return env.s.running, env.s.waiting
        self.assertEqual(run(go), (0, 0))

    def test_unparsable_nvidia_smi(self):
        async def go():
            monitor = GPUMonitor(1024, 10)
            with mock.patch("gateway.gpus._nvidia_smi", side_effect=[[["0", "GPU-0", "[N/A]", "0"]], []]):
                return await monitor.status(), monitor.error
        status, error = asyncio.run(go())
        self.assertEqual(status, {})
        self.assertIn("N/A", error)


if __name__ == "__main__":
    unittest.main()
