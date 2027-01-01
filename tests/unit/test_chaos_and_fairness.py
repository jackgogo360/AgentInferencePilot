import asyncio

import httpx
import orjson
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from aip.admission import (
    BackendDispatchGate,
    TaskAwareAdmissionController,
    ThunderAgentSessionController,
)
from aip.backends import DesSimBackend, DesSimConfig, HttpOpenAIBackend
from aip.chaos import ChaosSchedule, FaultInjectingBackend
from aip.clock import VirtualClock
from aip.config import AdmissionMode, AIPSettings, PolicyKind
from aip.graph import DAGTracker
from aip.interfaces import BackendRequest
from aip.main import create_app
from aip.models import (
    BackendHealth,
    BackendSnapshot,
    InferenceRequestMeta,
    RequestOutcome,
)
from aip.router import CacheAwareRouter, ThunderAgentOriginRouter
from aip.scheduler import PilotSchedulerService


def _snap(
    backend_id: str,
    total: int = 200,
    used: int = 0,
    running: int = 0,
    waiting: int = 0,
    health: BackendHealth = BackendHealth.HEALTHY,
) -> BackendSnapshot:
    return BackendSnapshot(
        backend_id=backend_id,
        health=health,
        total_kv_blocks=total,
        used_kv_blocks=used,
        running_requests=running,
        waiting_requests=waiting,
    )


async def test_fault_injecting_backend_chaos_windows_and_jitter() -> None:
    clock = VirtualClock()

    async def scenario() -> None:
        inner = DesSimBackend(
            DesSimConfig(backend_id="b0", total_kv_blocks=256, block_size=16), clock=clock
        )
        chaos = FaultInjectingBackend(
            inner=inner,
            schedule=ChaosSchedule(
                down_windows_ms=[(1000.0, 2000.0)],
                extra_ttft_ms=50.0,
                extra_kv_blocks=32,
                extra_preemptions_per_poll=2,
            ),
            clock=clock,
        )

        # Outside outage window: healthy, plus chaos extra_kv_blocks and synthetic preemptions
        s0 = await chaos.get_snapshot()
        assert s0.health == BackendHealth.HEALTHY
        assert s0.used_kv_blocks >= 32
        assert s0.preemption_count_total >= 2
        assert await chaos.health_check() is True

        # Advance into outage window [1000, 2000): snapshot becomes UNHEALTHY & calls raise
        await clock.sleep_ms(1100.0)
        s_down = await chaos.get_snapshot()
        assert s_down.health == BackendHealth.UNHEALTHY
        assert await chaos.health_check() is False

        req = BackendRequest(
            request_id="r-chaos",
            raw_body=b"{}",
            prompt_tokens=64,
            max_output_tokens=16,
            prefix_block_hashes=[],
        )
        raised = False
        try:
            async for _ in chaos.generate_stream(req):
                pass
        except RuntimeError:
            raised = True
        assert raised is True

        # Recover cleanly past 2000ms
        await clock.sleep_ms(1000.0)
        assert await chaos.health_check() is True

    await clock.run(scenario())


async def test_dispatch_gate_invalidation_and_scheduler_failover() -> None:
    clock = VirtualClock()

    async def scenario() -> None:
        b0_inner = DesSimBackend(DesSimConfig(backend_id="b0", total_kv_blocks=256), clock=clock)
        b1_inner = DesSimBackend(DesSimConfig(backend_id="b1", total_kv_blocks=256), clock=clock)
        b0 = FaultInjectingBackend(
            b0_inner,
            schedule=ChaosSchedule(down_windows_ms=[(50.0, 5000.0)]),
            clock=clock,
        )
        b1 = FaultInjectingBackend(
            b1_inner,
            schedule=ChaosSchedule(extra_kv_blocks=120),
            clock=clock,
        )
        dag = DAGTracker(block_size=16, clock=clock)
        gate = BackendDispatchGate(max_inflight_per_backend=1, clock=clock, dag_tracker=dag)
        router = CacheAwareRouter(block_size=16, clock=clock, queued_lookup=gate.queued_count)
        admission = TaskAwareAdmissionController(
            dag_tracker=dag, clock=clock, mode=AdmissionMode.BEST_EFFORT
        )
        sched = PilotSchedulerService(
            policy_kind=PolicyKind.TASK_AWARE_FULL,
            backends={"b0": b0, "b1": b1},
            dag_tracker=dag,
            admission=admission,
            router=router,
            clock=clock,
            dispatch_gate=gate,
        )

        # Acquire single slot on b0 so next b0 request waits in BackendDispatchGate
        m0 = InferenceRequestMeta(
            request_id="t0:n0",
            session_id="s0",
            task_id="t0",
            node_id="n0",
            prompt_token_count=128,
            max_output_tokens=16,
            arrival_ts_ms=0.0,
            prefix_block_hashes=list(range(1, 33)),
        )
        d0 = await sched.acquire_schedule(m0)
        assert d0.admitted and d0.lease is not None
        assert d0.lease.backend_id == "b0"

        # Queue same-prefix follow-up onto b0 while slot is held (high KV affinity to b0)
        m1 = InferenceRequestMeta(
            request_id="t1:n0",
            session_id="s0",
            task_id="t1",
            node_id="n0",
            prompt_token_count=512,
            max_output_tokens=16,
            arrival_ts_ms=0.0,
            prefix_block_hashes=list(range(1, 33)),
        )
        t_waiter = asyncio.create_task(sched.acquire_schedule(m1))
        for _ in range(5):
            await asyncio.sleep(0)
        assert gate.queued_count("b0") == 1

        # Trigger outage on b0 and poll snapshots -> waiter wakes & fails over cleanly onto b1!
        await clock.sleep_ms(100.0)
        await sched.refresh_snapshots()
        d1 = await t_waiter
        assert d1.admitted and d1.lease is not None
        assert d1.lease.backend_id == "b1"
        assert gate.queued_count("b0") == 0
        assert gate.inflight_count("b0") == 0
        assert gate.inflight_count("b1") == 1

        await sched.release_schedule(
            d1.lease,
            RequestOutcome(
                request_id="t1:n0",
                backend_id="b1",
                success=True,
                prompt_tokens=128,
                output_tokens=16,
            ),
            is_terminal_node=True,
        )

    await clock.run(scenario())


async def test_thunder_agent_rehomes_pinned_sessions_on_unhealthy() -> None:
    clock = VirtualClock()

    async def scenario() -> None:
        origin_router = ThunderAgentOriginRouter()
        ctrl = ThunderAgentSessionController(
            clock=clock,
            block_size=16,
            usable_capacity_ratio=0.90,
            origin_router=origin_router,
        )
        snaps = [_snap("b0", total=100, used=10), _snap("b1", total=100, used=80)]

        # Pin s1 onto b0
        m_s1 = InferenceRequestMeta(
            request_id="s1:n0",
            session_id="s1",
            task_id="s1",
            node_id="n0",
            prompt_token_count=960,
            max_output_tokens=160,  # 70 blocks
            arrival_ts_ms=0.0,
        )
        assert await ctrl.admit_or_wait(m_s1, DAGTracker().register_arrival(m_s1), snaps) is True
        origin_router.on_request_dispatched(m_s1, "b0")
        ctrl.on_request_dispatched(m_s1, "b0")

        # s2 needs 40 blocks -> blocks behind s1 on b0 (70 + 40 > 90)
        m_s2 = InferenceRequestMeta(
            request_id="s2:n0",
            session_id="s2",
            task_id="s2",
            node_id="n0",
            prompt_token_count=480,
            max_output_tokens=160,  # 40 blocks
            arrival_ts_ms=0.0,
        )
        t_s2 = asyncio.create_task(
            ctrl.admit_or_wait(m_s2, DAGTracker().register_arrival(m_s2), snaps)
        )
        await asyncio.sleep(0)
        assert ctrl.pending_count == 1

        # Simulate b0 crashing and b1 freeing KV headroom
        post_crash_snaps = [
            _snap("b0", total=100, used=0, health=BackendHealth.UNHEALTHY),
            _snap("b1", total=100, used=10, health=BackendHealth.HEALTHY),
        ]
        origin_router.invalidate_backend("b0")
        ctrl.invalidate_backend("b0")
        ctrl.on_telemetry_update(post_crash_snaps)

        assert await t_s2 is True
        assert ctrl._sessions["s1"].pod_id == ""  # noqa: SLF001
        assert ctrl._sessions["s2"].pod_id == "b1"  # noqa: SLF001
        assert origin_router.select_backend(m_s1, post_crash_snaps) == "b1"

    await clock.run(scenario())


def test_proxy_pre_first_token_failover_stream_and_non_stream() -> None:
    app_503 = FastAPI()

    @app_503.get("/metrics")
    async def metrics_bad() -> Response:
        return Response(content='vllm:kv_cache_usage_perc 0.1\n', media_type="text/plain")

    @app_503.post("/v1/chat/completions")
    async def fail_chat() -> Response:
        return Response(content="overloaded", status_code=503)

    app_ok = FastAPI()

    @app_ok.get("/metrics")
    async def metrics_ok() -> Response:
        return Response(content='vllm:kv_cache_usage_perc 0.4\n', media_type="text/plain")

    @app_ok.post("/v1/chat/completions")
    async def ok_chat(request: Request) -> Response:
        body = orjson.loads(await request.body())
        if body.get("stream"):
            async def gen():  # type: ignore[no-untyped-def]
                chunk = {
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": "backup"}}],
                    "usage": {"prompt_tokens": 32, "completion_tokens": 1},
                }
                yield b"data: " + orjson.dumps(chunk) + b"\n\n"
                yield b"data: [DONE]\n\n"

            return StreamingResponse(gen(), media_type="text/event-stream")
        return Response(
            content=orjson.dumps(
                {
                    "id": "ok-1",
                    "object": "chat.completion",
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "from-b1"}}
                    ],
                    "usage": {"prompt_tokens": 32, "completion_tokens": 2},
                }
            ),
            media_type="application/json",
        )

    b0 = HttpOpenAIBackend("b0", "http://bad", default_total_kv_blocks=1000)
    b0._client = httpx.AsyncClient(
        base_url="http://bad", transport=httpx.ASGITransport(app=app_503)
    )
    b1 = HttpOpenAIBackend("b1", "http://good", default_total_kv_blocks=1000)
    b1._client = httpx.AsyncClient(
        base_url="http://good", transport=httpx.ASGITransport(app=app_ok)
    )

    # Scheduler initially prefers b0 (lower KV 0.1 < 0.4), proxy catches 503 pre-token & retries b1
    app = create_app(
        settings=AIPSettings(policy=PolicyKind.SHORTEST_QUEUE),
        backends={"b0": b0, "b1": b1},
    )
    with TestClient(app) as client:
        r_sync = client.post(
            "/v1/chat/completions",
            json={"model": "Qwen3-0.6B", "messages": [{"role": "user", "content": "hello"}]},
        )
        assert r_sync.status_code == 200
        assert r_sync.headers["X-AIP-Backend-Id"] == "b1"
        assert r_sync.json()["choices"][0]["message"]["content"] == "from-b1"

        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "Qwen3-0.6B",
                "stream": True,
                "messages": [{"role": "user", "content": "hello stream"}],
            },
        ) as r_sse:
            assert r_sse.status_code == 200
            assert r_sse.headers["X-AIP-Backend-Id"] == "b1"
            sse_lines = [line for line in r_sse.iter_lines() if line]
            assert any("backup" in line for line in sse_lines)


async def test_tenant_cost_half_life_decay_and_kv_share_cap() -> None:
    clock = VirtualClock()

    async def scenario() -> None:
        dag = DAGTracker(block_size=16, clock=clock)
        ctrl = TaskAwareAdmissionController(
            dag_tracker=dag,
            clock=clock,
            mode=AdmissionMode.BEST_EFFORT,
            tenant_weights={"tenant-interactive": 3.0, "tenant-batch": 1.0},
            tenant_cost_half_life_ms=1000.0,
            max_tenant_kv_share=0.75,
        )

        # Verify exponential half-life decay clears accumulated tenant debt over time
        ctrl._record_tenant_cost("tenant-batch", 800)  # noqa: SLF001
        await clock.sleep_ms(3000.0)  # 3 half-lives -> 800 * (0.5**3) = 100
        ctrl._decay_tenant_costs(clock.now_ms())  # noqa: SLF001
        decayed = ctrl._tenant_consumed_cost.get("tenant-batch", 0.0)  # noqa: SLF001
        assert 95.0 <= decayed <= 105.0

        # Verify max_tenant_kv_share=0.75 blocks low-weight batch tenant when interactive waits
        batch_active = InferenceRequestMeta(
            request_id="b0:n0",
            tenant_id="tenant-batch",
            session_id="b0",
            task_id="b0",
            node_id="n0",
            priority_class="batch",
            prompt_token_count=10_000,
            max_output_tokens=400,  # ~650 blocks -> 65% of 1000
            arrival_ts_ms=clock.now_ms(),
        )
        ws_b0 = dag.register_arrival(batch_active)
        snaps = [_snap("sim-0", total=1000, used=100)]
        assert await ctrl.admit_or_wait(batch_active, ws_b0, snaps) is True
        dag.mark_admitted("b0", "b0:n0", "sim-0", reserved_blocks=ws_b0.predicted_peak_blocks)

        # Simulate high-priority interactive tenant queued in _pending
        inter_req = InferenceRequestMeta(
            request_id="i0:n0",
            tenant_id="tenant-interactive",
            session_id="i0",
            task_id="i0",
            node_id="n0",
            priority_class="interactive",
            prompt_token_count=640,
            max_output_tokens=64,
            arrival_ts_ms=clock.now_ms(),
        )
        from aip.admission.controller import _PendingEntry

        fut = asyncio.get_running_loop().create_future()
        ctrl._pending.append(  # noqa: SLF001
            _PendingEntry(
                meta=inter_req,
                working_set=dag.register_arrival(inter_req),
                enqueue_ts_ms=clock.now_ms(),
                future=fut,
            )
        )

        # Second batch request pushing tenant-batch to ~85% (>75%) must be capped out!
        batch_extra = InferenceRequestMeta(
            request_id="b1:n0",
            tenant_id="tenant-batch",
            session_id="b1",
            task_id="b1",
            node_id="n0",
            priority_class="batch",
            prompt_token_count=3000,
            max_output_tokens=200,  # +200 blocks -> total 850 > 750
            arrival_ts_ms=clock.now_ms(),
        )
        ws_b1 = dag.register_arrival(batch_extra)
        assert ctrl._can_admit_new_task(ws_b1, snaps, meta=batch_extra) is False  # noqa: SLF001

    await clock.run(scenario())
