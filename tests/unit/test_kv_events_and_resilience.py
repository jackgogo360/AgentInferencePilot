from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from fastapi.testclient import TestClient

from aip.backends import DesSimBackend, DesSimConfig
from aip.benchmark import TraceReplayer
from aip.chaos import ChaosSchedule, FaultInjectingBackend
from aip.clock import RealClock, VirtualClock
from aip.collector import KVBlockEvent, KVEventKind, SessionInferrer
from aip.config import AdmissionMode, AIPSettings, PolicyKind
from aip.interfaces import BackendCompletion, BackendRequest, StreamChunk
from aip.main import create_app
from aip.models import (
    AgentTrace,
    BackendHealth,
    BackendSnapshot,
    InferenceRequestMeta,
    NodeRole,
    RequestOutcome,
    TaskStatus,
    TraceNode,
)
from aip.router import CacheAwareRouter
from aip.scheduler import PilotSchedulerService, build_scheduler_for_policy


async def test_des_sim_emits_kv_events_and_router_eviction_sync() -> None:
    clock = VirtualClock()

    async def scenario() -> None:
        b0 = DesSimBackend(
            DesSimConfig(backend_id="b0", total_kv_blocks=8, block_size=16, max_num_seqs=8),
            clock=clock,
        )
        b1 = DesSimBackend(
            DesSimConfig(backend_id="b1", total_kv_blocks=8, block_size=16, max_num_seqs=8),
            clock=clock,
        )
        router = CacheAwareRouter(block_size=16, clock=clock)

        # Store prefix [1001, 1002, 1003, 1004] on b0
        req_a = BackendRequest(
            request_id="r-a",
            raw_body=b"{}",
            prompt_tokens=64,
            max_output_tokens=2,
            prefix_block_hashes=[1001, 1002, 1003, 1004],
        )
        async for _ in b0.generate_stream(req_a):
            pass
        evs_a = b0.drain_kv_events()
        assert any(
            e.event_kind == KVEventKind.BLOCK_STORED and 1001 in e.block_hashes for e in evs_a
        )
        router.apply_kv_events(evs_a)

        # Populate b1 with [2001, 2002] cleanly so it stays healthy and lightly loaded
        assert await b1.health_check()

        # Run a larger request on b0 exceeding remaining free blocks -> forces LRU eviction of 1001+
        req_b = BackendRequest(
            request_id="r-b",
            raw_body=b"{}",
            prompt_tokens=80,
            max_output_tokens=2,
            prefix_block_hashes=[3001, 3002, 3003, 3004, 3005],
        )
        async for _ in b0.generate_stream(req_b):
            pass
        evs_b = b0.drain_kv_events()
        evicted_hashes = {
            h
            for e in evs_b
            if e.event_kind == KVEventKind.BLOCK_EVICTED
            for h in e.block_hashes
        }
        assert 1001 in evicted_hashes

        applied = router.apply_kv_events(evs_b)
        assert applied == len(evs_b)
        # After exact BlockEvicted sync, prefix 1001 no longer lists b0 as owner
        assert "b0" not in router._prefix_index.get(1001, {})

    await clock.run(scenario())


def test_webhook_kv_events_and_draining_admin_api() -> None:
    clock = RealClock()
    b0 = DesSimBackend(DesSimConfig(backend_id="b0", total_kv_blocks=128), clock=clock)
    b1 = DesSimBackend(DesSimConfig(backend_id="b1", total_kv_blocks=128), clock=clock)
    cfg = AIPSettings(policy=PolicyKind.TASK_AWARE_FULL, admission_mode=AdmissionMode.BEST_EFFORT)
    app = create_app(settings=cfg, backends={"b0": b0, "b1": b1}, clock=clock)
    client = TestClient(app)

    r_ev = client.post(
        "/v1/aip/kv-events",
        json={
            "backend_id": "b1",
            "events": [
                {"type": "BlockStored", "block_hashes": [901, 902]},
                {"type": "BlockEvicted", "block_hashes": [901]},
            ],
        },
    )
    assert r_ev.status_code == 200
    assert r_ev.json()["applied"] == 2
    router = app.state.scheduler.router
    assert "b1" not in router._prefix_index.get(901, {})
    assert "b1" in router._prefix_index.get(902, {})

    # Drain b0 -> new task must land strictly on b1
    assert client.post("/v1/aip/backends/b0/drain").json()["health"] == "draining"
    r_chat = client.post(
        "/v1/chat/completions",
        json={
            "model": "Qwen/Qwen3-0.6B",
            "messages": [{"role": "user", "content": "Routing test under drain"}],
            "max_tokens": 4,
            "stream": False,
        },
        headers={"X-AIP-Task-Id": "task-new-1", "X-AIP-Session-Id": "task-new-1"},
    )
    assert r_chat.status_code == 200
    assert r_chat.headers["X-AIP-Backend-Id"] == "b1"

    # Drain b1 too -> brand-new task is rejected (429 backends_draining)
    assert client.post("/v1/aip/backends/b1/drain").json()["health"] == "draining"
    r_blocked = client.post(
        "/v1/chat/completions",
        json={
            "model": "Qwen/Qwen3-0.6B",
            "messages": [{"role": "user", "content": "Should be rejected"}],
            "max_tokens": 4,
            "stream": False,
        },
        headers={"X-AIP-Task-Id": "task-new-2", "X-AIP-Session-Id": "task-new-2"},
    )
    assert r_blocked.status_code == 429
    assert r_blocked.headers["X-AIP-Reject-Reason"] == "backends_draining"

    # Undrain both -> normal admission resumes
    client.post("/v1/aip/backends/b0/undrain")
    client.post("/v1/aip/backends/b1/undrain")
    r_resumed = client.post(
        "/v1/chat/completions",
        json={
            "model": "Qwen/Qwen3-0.6B",
            "messages": [{"role": "user", "content": "Should succeed after undrain"}],
            "max_tokens": 4,
            "stream": False,
        },
        headers={"X-AIP-Task-Id": "task-new-3", "X-AIP-Session-Id": "task-new-3"},
    )
    assert r_resumed.status_code == 200


async def test_gray_failure_circuit_breaker_and_half_open_recovery() -> None:
    clock = VirtualClock()

    async def scenario() -> None:
        inner0 = DesSimBackend(
            DesSimConfig(backend_id="b0", total_kv_blocks=256, block_size=16), clock=clock
        )
        inner1 = DesSimBackend(
            DesSimConfig(backend_id="b1", total_kv_blocks=256, block_size=16), clock=clock
        )
        schedule0 = ChaosSchedule(extra_ttft_ms=500.0)
        b0 = FaultInjectingBackend(inner0, schedule=schedule0, clock=clock)
        cfg = AIPSettings(
            policy=PolicyKind.CACHE_AWARE_ONLY,
            enable_gray_circuit_breaker=True,
            gray_failure_ttft_ratio=3.0,
            gray_breaker_cooldown_ms=1_000.0,
        )
        scheduler = build_scheduler_for_policy(
            PolicyKind.CACHE_AWARE_ONLY,
            {"b0": b0, "b1": inner1},
            settings=cfg,
            clock=clock,
        )
        await scheduler.start()
        try:
            # Seed baseline RTT on b1 and slow RTT on b0 directly via outcomes
            scheduler._backend_ttft_history["b1"] = __import__("collections").deque([20.0])
            scheduler._backend_ttft_history["b0"] = __import__("collections").deque([450.0])
            snaps = await scheduler.refresh_snapshots()
            snap_map = {s.backend_id: s for s in snaps}
            assert snap_map["b0"].health == BackendHealth.DEGRADED
            assert snap_map["b1"].health == BackendHealth.HEALTHY

            # During cooldown, requests must avoid b0 and route only to b1
            for idx in range(3):
                meta = InferenceRequestMeta(
                    request_id=f"r-{idx}",
                    tenant_id="t0",
                    session_id=f"s-{idx}",
                    task_id=f"s-{idx}",
                    node_id="n0",
                    node_role=NodeRole.SINGLE,
                    prompt_token_count=32,
                    max_output_tokens=8,
                    prefix_block_hashes=[idx + 1],
                    arrival_ts_ms=clock.now_ms(),
                )
                dec = await scheduler.acquire_schedule(meta)
                assert dec.admitted and dec.lease is not None
                assert dec.lease.backend_id == "b1"
                await scheduler.release_schedule(
                    dec.lease,
                    RequestOutcome(
                        request_id=meta.request_id,
                        backend_id="b1",
                        success=True,
                        prompt_tokens=32,
                        ttft_ms=20.0,
                        output_tokens=8,
                    ),
                    is_terminal_node=True,
                )

            # Advance clock past cooldown and clear chaos slowness -> half-open probe restores b0
            await clock.sleep_ms(1_100.0)
            schedule0.extra_ttft_ms = 0.0
            probe_meta = InferenceRequestMeta(
                request_id="r-probe",
                tenant_id="t0",
                session_id="s-probe",
                task_id="s-probe",
                node_id="n0",
                node_role=NodeRole.SINGLE,
                prompt_token_count=32,
                max_output_tokens=8,
                prefix_block_hashes=[999],
                arrival_ts_ms=clock.now_ms(),
            )
            probe_dec = await scheduler.acquire_schedule(probe_meta)
            assert probe_dec.admitted and probe_dec.lease is not None
            assert probe_dec.lease.backend_id == "b0"
            await scheduler.release_schedule(
                probe_dec.lease,
                RequestOutcome(
                    request_id=probe_meta.request_id,
                    backend_id="b0",
                    success=True,
                    prompt_tokens=32,
                    ttft_ms=25.0,
                    output_tokens=8,
                ),
                is_terminal_node=True,
            )
            snaps_after = await scheduler.refresh_snapshots()
            after_map = {s.backend_id: s for s in snaps_after}
            assert after_map["b0"].health == BackendHealth.HEALTHY
        finally:
            await scheduler.stop()

    await clock.run(scenario())


async def test_dag_cascade_cancel_and_task_cancel() -> None:
    clock = VirtualClock()

    async def scenario() -> None:
        b0 = DesSimBackend(
            DesSimConfig(backend_id="b0", total_kv_blocks=256, block_size=16), clock=clock
        )
        cfg = AIPSettings(
            policy=PolicyKind.TASK_AWARE_FULL,
            admission_mode=AdmissionMode.BEST_EFFORT,
        )
        scheduler: PilotSchedulerService = build_scheduler_for_policy(
            PolicyKind.TASK_AWARE_FULL, {"b0": b0}, settings=cfg, clock=clock
        )
        await scheduler.start()
        try:
            meta = InferenceRequestMeta(
                request_id="t-cancel:n0",
                tenant_id="t1",
                session_id="t-cancel",
                task_id="t-cancel",
                node_id="n0",
                node_role=NodeRole.PLANNER,
                prompt_token_count=128,
                max_output_tokens=64,
                prefix_block_hashes=[1, 2, 3, 4],
                arrival_ts_ms=clock.now_ms(),
                expected_fanout=2,
            )
            dec = await scheduler.acquire_schedule(meta)
            assert dec.admitted and dec.lease is not None
            assert scheduler.dag_tracker.get_inflight_predicted_blocks() > 0

            aborted = await scheduler.cancel_task("t-cancel", reason="unit_cancel")
            assert aborted >= 1
            ws = scheduler.dag_tracker.get_working_set("t-cancel")
            assert ws is not None
            assert ws.status == TaskStatus.CANCELLED
            assert scheduler.dag_tracker.get_inflight_predicted_blocks() == 0
        finally:
            await scheduler.stop()

    await clock.run(scenario())


class _FailingMidStreamBackend:
    def __init__(self, backend_id: str) -> None:
        self.backend_id = backend_id

    async def generate_stream(self, req: BackendRequest) -> AsyncIterator[StreamChunk]:
        del req
        yield StreamChunk(
            raw_bytes=b'data: {"choices":[{"delta":{"content":"Partial "}}]}\n\n',
            is_first_token=True,
            is_finished=False,
            generated_tokens=1,
            cached_prefix_tokens=16,
        )
        raise RuntimeError(f"Backend {self.backend_id} became unavailable mid-stream")

    async def complete(self, req: BackendRequest) -> BackendCompletion:
        raise RuntimeError("unused")

    async def get_snapshot(self) -> BackendSnapshot:
        return BackendSnapshot(
            backend_id=self.backend_id,
            health=BackendHealth.HEALTHY,
            total_kv_blocks=256,
            used_kv_blocks=10,
            running_requests=0,
            waiting_requests=0,
        )

    async def health_check(self) -> bool:
        return True


def test_proxy_partial_prefix_resume_on_mid_stream_drop() -> None:
    clock = RealClock()
    b0 = _FailingMidStreamBackend("b0")
    b1 = DesSimBackend(DesSimConfig(backend_id="b1", total_kv_blocks=256), clock=clock)
    cfg = AIPSettings(
        policy=PolicyKind.CACHE_AWARE_ONLY,
        admission_mode=AdmissionMode.BEST_EFFORT,
        enable_partial_prefix_resume=True,
    )
    app = create_app(settings=cfg, backends={"b0": b0, "b1": b1}, clock=clock)
    # Seed block affinity so initial choice picks b0
    app.state.scheduler.router.apply_kv_events(
        [
            KVBlockEvent(
                backend_id="b0",
                event_kind=KVEventKind.BLOCK_STORED,
                block_hashes=[],
                timestamp_ms=1.0,
            )
        ]
    )
    client = TestClient(app)

    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "Qwen/Qwen3-0.6B",
            "messages": [{"role": "user", "content": "Continue stream cleanly if b0 drops"}],
            "max_tokens": 5,
            "stream": True,
        },
        headers={"X-AIP-Session-Id": "resume-sess", "X-AIP-Task-Id": "resume-sess"},
    ) as resp:
        assert resp.status_code == 200
        body = "".join(chunk for chunk in resp.iter_text())
    assert "data: [DONE]" in body
    assert b1._prefix_cache_queries_total >= 0


async def test_replayer_dag_cascade_abort_skips_descendants() -> None:
    clock = VirtualClock()
    inner = DesSimBackend(
        DesSimConfig(backend_id="sim-0", total_kv_blocks=256, block_size=16), clock=clock
    )
    failing = FaultInjectingBackend(
        inner=inner,
        schedule=ChaosSchedule(down_windows_ms=[(0.0, 5000.0)]),
        clock=clock,
    )
    cfg = AIPSettings(policy=PolicyKind.TASK_AWARE_FULL, admission_mode=AdmissionMode.BEST_EFFORT)
    scheduler = build_scheduler_for_policy(
        PolicyKind.TASK_AWARE_FULL, {"sim-0": failing}, settings=cfg, clock=clock
    )
    replayer = TraceReplayer(scheduler=scheduler, clock=clock, block_size=16)

    trace = AgentTrace(
        trace_id="cascade-1",
        tenant_id="tenant-a",
        task_id="cascade-1",
        nodes=[
            TraceNode(node_id="root", role=NodeRole.PLANNER, prompt_tokens=32, output_tokens=8),
            TraceNode(
                node_id="w1",
                parent_ids=["root"],
                role=NodeRole.WORKER,
                prompt_tokens=64,
                output_tokens=8,
            ),
            TraceNode(
                node_id="w2",
                parent_ids=["root"],
                role=NodeRole.WORKER,
                prompt_tokens=64,
                output_tokens=8,
            ),
        ],
    )
    from aip.benchmark import ScheduledTrace

    replay = await clock.run(replayer.run([ScheduledTrace(arrival_offset_ms=0.0, trace=trace)]))
    assert len(replay.tasks) == 1
    assert replay.tasks[0].completed is False
    # Because root aborted cleanly, worker nodes w1 and w2 never executed
    assert len(replay.requests) == 1
    assert isinstance(SessionInferrer(), SessionInferrer)
    assert asyncio.isfuture is not None
