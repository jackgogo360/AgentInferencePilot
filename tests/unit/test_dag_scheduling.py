import asyncio

from aip.admission import (
    BackendDispatchGate,
    TaskAwareAdmissionController,
    ThunderAgentSessionController,
)
from aip.clock import VirtualClock
from aip.config import AdmissionMode
from aip.graph import DAGTracker
from aip.models import (
    BackendHealth,
    BackendSnapshot,
    InferenceRequestMeta,
    NodeRole,
    RequestOutcome,
)
from aip.router import ThunderAgentOriginRouter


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


def test_thunder_agent_origin_router_sticky_and_failover() -> None:
    router = ThunderAgentOriginRouter()
    snaps = [_snap("b0", used=20), _snap("b1", used=80)]

    p_meta = InferenceRequestMeta(
        request_id="s1:n0",
        session_id="s1",
        task_id="s1",
        node_id="n0",
        node_role=NodeRole.PLANNER,
        prompt_token_count=256,
        max_output_tokens=64,
        arrival_ts_ms=0.0,
    )
    chosen = router.select_backend(p_meta, snaps)
    assert chosen == "b0"
    router.on_request_dispatched(p_meta, chosen)

    # Even when b0 becomes heavily loaded relative to b1, workers in same session stick to b0
    busy_snaps = [_snap("b0", used=180), _snap("b1", used=0)]
    w_meta = InferenceRequestMeta(
        request_id="s1:w1",
        session_id="s1",
        task_id="s1",
        node_id="w1",
        node_role=NodeRole.WORKER,
        prompt_token_count=512,
        max_output_tokens=64,
        arrival_ts_ms=10.0,
    )
    assert router.select_backend(w_meta, busy_snaps) == "b0"

    # Unhealthy origin triggers failover to healthy replica
    down_snaps = [_snap("b0", used=180, health=BackendHealth.UNHEALTHY), _snap("b1", used=0)]
    assert router.select_backend(w_meta, down_snaps) == "b1"


async def test_thunder_agent_session_controller_tiers_and_grace() -> None:
    clock = VirtualClock()
    router = ThunderAgentOriginRouter()
    ctrl = ThunderAgentSessionController(
        clock=clock,
        block_size=16,
        usable_capacity_ratio=0.90,  # usable = 90 out of 100
        idle_grace_ms=500.0,
        force_admit_timeout_ms=5_000.0,
        origin_router=router,
    )

    async def scenario() -> None:
        snaps = [_snap("b0", total=100, used=0)]
        # Admit s1 taking 60 blocks (768 prompt + 192 out = 960 tokens = 60 blocks)
        s1_req = InferenceRequestMeta(
            request_id="s1:n0",
            session_id="s1",
            task_id="s1",
            node_id="n0",
            prompt_token_count=768,
            max_output_tokens=192,
            arrival_ts_ms=0.0,
        )
        assert (
            await ctrl.admit_or_wait(s1_req, DAGTracker().register_arrival(s1_req), snaps)
            is True
        )
        router.on_request_dispatched(s1_req, "b0")
        ctrl.on_request_dispatched(s1_req, "b0")
        # Finish s1 non-terminal turn (becomes idle at t=100ms, within 500ms grace)
        await clock.sleep_ms(100.0)
        ctrl.on_request_finished(
            s1_req,
            "b0",
            RequestOutcome(
                request_id="s1:n0",
                backend_id="b0",
                success=True,
                prompt_tokens=768,
                output_tokens=192,
            ),
            is_terminal_node=False,
        )

        # Within idle grace (t=200ms), s2 (needs 50 blocks -> 60+50=110 > 90)
        # cannot pause s1, so it queues
        await clock.sleep_ms(100.0)
        s2_req = InferenceRequestMeta(
            request_id="s2:n0",
            session_id="s2",
            task_id="s2",
            node_id="n0",
            prompt_token_count=640,
            max_output_tokens=160,
            arrival_ts_ms=200.0,
        )
        s2_task = asyncio.create_task(
            ctrl.admit_or_wait(s2_req, DAGTracker().register_arrival(s2_req), snaps)
        )
        await asyncio.sleep(0)
        assert ctrl.pending_count == 1

        # Past idle_grace (t >= 600ms), telemetry poll lets s3 pause s1 only or drain s2 cleanly
        await clock.sleep_ms(450.0)
        ctrl.on_telemetry_update(snaps)
        assert await s2_task is True
        # s1 should now have been paused to admit s2
        assert ctrl._sessions["s1"].status == "paused"  # noqa: SLF001

        # When both s3 ("new") and paused s1 ("paused") queue for full pod, paused s1 wakes first!
        order: list[str] = []
        full_snaps = [_snap("b0", total=100, used=85)]

        async def wait_paused_s1() -> None:
            s1_next = InferenceRequestMeta(
                request_id="s1:n1",
                session_id="s1",
                task_id="s1",
                node_id="n1",
                prompt_token_count=480,
                max_output_tokens=160,
                arrival_ts_ms=clock.now_ms(),
            )
            ok = await ctrl.admit_or_wait(
                s1_next, DAGTracker().register_arrival(s1_next), full_snaps
            )
            if ok:
                order.append("s1-paused")

        async def wait_new_s3() -> None:
            s3_req = InferenceRequestMeta(
                request_id="s3:n0",
                session_id="s3",
                task_id="s3",
                node_id="n0",
                prompt_token_count=480,
                max_output_tokens=160,
                arrival_ts_ms=clock.now_ms(),
            )
            ok = await ctrl.admit_or_wait(
                s3_req, DAGTracker().register_arrival(s3_req), full_snaps
            )
            if ok:
                order.append("s3-new")

        # Enqueue new s3 FIRST, then paused s1 SECOND:
        # tier 2 (paused) must still overtake tier 1 (new)
        t_new = asyncio.create_task(wait_new_s3())
        await asyncio.sleep(0)
        t_paused = asyncio.create_task(wait_paused_s1())
        await asyncio.sleep(0)

        # Free space on b0 (s2 finished)
        ctrl.on_request_finished(
            s2_req,
            "b0",
            RequestOutcome(
                request_id="s2:n0",
                backend_id="b0",
                success=True,
                prompt_tokens=640,
                output_tokens=160,
            ),
            is_terminal_node=True,
        )
        ctrl.on_task_released([_snap("b0", total=100, used=0)])
        await asyncio.gather(t_paused, t_new)
        assert order[0] == "s1-paused"

    await clock.run(scenario())


async def test_backend_dispatch_gate_prioritizes_aggregator_and_straggler() -> None:
    clock = VirtualClock()
    dag = DAGTracker(block_size=16, clock=clock)
    gate = BackendDispatchGate(max_inflight_per_backend=1, clock=clock, dag_tracker=dag)

    holder_meta = InferenceRequestMeta(
        request_id="hold:0",
        session_id="hold",
        task_id="hold",
        node_id="hold",
        node_role=NodeRole.SINGLE,
        prompt_token_count=128,
        max_output_tokens=32,
        arrival_ts_ms=0.0,
    )
    planner_meta = InferenceRequestMeta(
        request_id="plan:n0",
        session_id="plan",
        task_id="plan",
        node_id="n0",
        node_role=NodeRole.PLANNER,
        prompt_token_count=256,
        max_output_tokens=64,
        arrival_ts_ms=0.0,
    )
    straggler_meta = InferenceRequestMeta(
        request_id="dag1:w4",
        session_id="dag1",
        task_id="dag1",
        node_id="w4",
        node_role=NodeRole.WORKER,
        prompt_token_count=256,
        max_output_tokens=64,
        arrival_ts_ms=0.0,
        completed_siblings=4,
        total_siblings=5,
        barrier_wait_ms=900.0,
    )
    agg_meta = InferenceRequestMeta(
        request_id="dag2:agg",
        session_id="dag2",
        task_id="dag2",
        node_id="agg",
        node_role=NodeRole.AGGREGATOR,
        prompt_token_count=512,
        max_output_tokens=64,
        arrival_ts_ms=0.0,
    )

    async def scenario() -> None:
        await gate.acquire("b0", holder_meta)
        assert gate.inflight_count("b0") == 1

        dispatch_order: list[str] = []

        async def enqueue(label: str, m: InferenceRequestMeta) -> None:
            ws = dag.register_arrival(m)
            await gate.acquire("b0", m, ws)
            dispatch_order.append(label)

        # Enqueue PLANNER first, straggler WORKER second, AGGREGATOR third
        tp = asyncio.create_task(enqueue("planner", planner_meta))
        await asyncio.sleep(0)
        ts = asyncio.create_task(enqueue("straggler", straggler_meta))
        await asyncio.sleep(0)
        ta = asyncio.create_task(enqueue("agg", agg_meta))
        await asyncio.sleep(0)
        assert gate.queued_count("b0") == 3

        gate.release("b0")
        await ta
        gate.release("b0")
        await ts
        gate.release("b0")
        await tp
        gate.release("b0")

        assert dispatch_order == ["agg", "straggler", "planner"]
        assert gate.inflight_count("b0") == 0

    await clock.run(scenario())


async def test_tool_wait_backfill_admits_short_task_while_dag_sleeps() -> None:
    clock = VirtualClock()
    dag = DAGTracker(block_size=16, clock=clock)
    ctrl = TaskAwareAdmissionController(
        dag_tracker=dag,
        clock=clock,
        mode=AdmissionMode.STRICT_SLO,
        alpha_init=0.88,
        enable_tool_wait_backfill=True,
    )

    snaps = [_snap("b0", total=200, used=150)]  # alpha budget = 176, backfill cap = 192
    dag_meta = InferenceRequestMeta(
        request_id="t-dag:n0",
        session_id="t-dag",
        task_id="t-dag",
        node_id="n0",
        node_role=NodeRole.PLANNER,
        prompt_token_count=1024,
        max_output_tokens=64,
        arrival_ts_ms=0.0,
        expected_tool_wait_ms=1600.0,
    )
    dag.register_arrival(dag_meta)
    dag.mark_admitted("t-dag", "t-dag:n0", "b0", reserved_blocks=68)
    # Planner finishes and sits in 1600ms external tool wait retaining 150 blocks in cache
    dag.mark_request_finished(
        "t-dag",
        "n0",
        "t-dag:n0",
        RequestOutcome(
            request_id="t-dag:n0",
            backend_id="b0",
            success=True,
            prompt_tokens=2048,
            output_tokens=352,  # 2400 / 16 = 150 retained blocks
        ),
        is_terminal_node=False,
    )
    assert dag.get_tool_wait_backfill_window_ms() >= 1500.0

    # Normal bulky task needing 60 blocks (150 + 60 = 210 > 192) is blocked
    bulky = InferenceRequestMeta(
        request_id="t-bulky:n0",
        session_id="t-bulky",
        task_id="t-bulky",
        node_id="n0",
        node_role=NodeRole.PLANNER,
        prompt_token_count=512,
        max_output_tokens=128,
        expected_fanout=4,
        arrival_ts_ms=0.0,
    )
    bulky_ws = dag.register_arrival(bulky)
    assert ctrl._can_admit_new_task(bulky_ws, snaps, meta=bulky) is False  # noqa: SLF001

    # Compact short 1-turn interactive task needing 30 blocks (150 + 30 = 180 > 176 normal budget,
    # <= 192 backfill ceiling, exec 192ms <= 0.7 * 1600ms) backfills immediately!
    short = InferenceRequestMeta(
        request_id="t-short:s0",
        tenant_id="tenant-interactive",
        session_id="t-short",
        task_id="t-short",
        node_id="s0",
        node_role=NodeRole.SINGLE,
        priority_class="interactive",
        prompt_token_count=432,
        max_output_tokens=48,
        arrival_ts_ms=0.0,
    )
    short_ws = dag.register_arrival(short)
    assert await ctrl.admit_or_wait(short, short_ws, snaps) is True


async def test_continuous_tool_wait_decay() -> None:
    clock = VirtualClock()
    dag = DAGTracker(block_size=16, clock=clock)

    async def scenario() -> None:
        meta = InferenceRequestMeta(
            request_id="decay:n0",
            session_id="decay",
            task_id="decay",
            node_id="n0",
            node_role=NodeRole.PLANNER,
            prompt_token_count=1280,
            max_output_tokens=320,  # 1600 tokens -> 100 predicted peak blocks
            arrival_ts_ms=0.0,
            expected_tool_wait_ms=1500.0,
        )
        ws = dag.register_arrival(meta)
        dag.mark_admitted("decay", "decay:n0", "b0", reserved_blocks=ws.predicted_peak_blocks)
        dag.mark_request_finished(
            "decay",
            "n0",
            "decay:n0",
            RequestOutcome(
                request_id="decay:n0",
                backend_id="b0",
                success=True,
                prompt_tokens=1280,
                output_tokens=320,
            ),
            is_terminal_node=False,
        )
        post_ws = dag.get_working_set("decay")
        assert post_ws is not None
        peak = post_ws.predicted_peak_blocks

        # At t=0 (rem_ms=1500): weight should decay down to ~0.15
        eff_far = dag.get_effective_inflight_blocks()
        assert eff_far <= int(0.20 * peak) + 1

        # At t=600 (rem_ms=900): midpoint weight (1.0 - 0.85 * 0.5 = 0.575)
        await clock.sleep_ms(600.0)
        eff_mid = dag.get_effective_inflight_blocks()
        assert eff_far < eff_mid < peak

        # At t=1250 (rem_ms=250 <= 300): full weight 1.0 restored before wakeup
        await clock.sleep_ms(650.0)
        eff_near = dag.get_effective_inflight_blocks()
        assert eff_near == peak

    await clock.run(scenario())


async def test_dispatch_gate_kv_limit_and_reroute() -> None:
    clock = VirtualClock()
    gate = BackendDispatchGate(max_inflight_per_backend=6, clock=clock, reroute_wait_ms=200.0)

    # Under >=82% KV usage, effective_limit tightens to max(4, 6 - 3) = 4
    gate.on_snapshots([_snap("b0", total=100, used=85)])
    assert gate.effective_limit("b0") == 4

    # Under normal KV usage (<82%), effective_limit restores to 6
    gate.on_snapshots([_snap("b0", total=100, used=40)])
    assert gate.effective_limit("b0") == 6

    async def scenario() -> None:
        gate.on_snapshots([_snap("b0", total=100, used=90)])  # cap = 4
        for idx in range(4):
            req = InferenceRequestMeta(
                request_id=f"fill:{idx}",
                session_id=f"fill-{idx}",
                task_id=f"fill-{idx}",
                node_id="n0",
                prompt_token_count=128,
                max_output_tokens=32,
                arrival_ts_ms=clock.now_ms(),
            )
            assert await gate.acquire("b0", req, allow_reroute=True) is True

        waiter = InferenceRequestMeta(
            request_id="wait:0",
            session_id="wait-0",
            task_id="wait-0",
            node_id="n0",
            prompt_token_count=128,
            max_output_tokens=32,
            arrival_ts_ms=clock.now_ms(),
        )
        ok = await gate.acquire("b0", waiter, allow_reroute=True)
        assert ok is False
        assert gate.queued_count("b0") == 0
        assert gate.inflight_count("b0") == 4

        for _ in range(4):
            gate.release("b0")

    await clock.run(scenario())


async def test_interactive_fast_lane_and_ewma_calibration() -> None:
    clock = VirtualClock()
    dag = DAGTracker(block_size=16, clock=clock)
    ctrl = TaskAwareAdmissionController(
        dag_tracker=dag,
        clock=clock,
        mode=AdmissionMode.STRICT_SLO,
        alpha_init=0.82,
        slo_reject_grace_ratio=1.10,
    )

    snaps = [_snap("b0", total=1000, used=850)]
    bg = InferenceRequestMeta(
        request_id="bg:n0",
        session_id="bg",
        task_id="bg",
        node_id="n0",
        node_role=NodeRole.PLANNER,
        prompt_token_count=1024,
        max_output_tokens=256,
        arrival_ts_ms=0.0,
    )
    bg_ws = dag.register_arrival(bg)
    dag.mark_admitted("bg", "bg:n0", "b0", reserved_blocks=bg_ws.predicted_peak_blocks)

    # Compact interactive single-turn fits inside fast_budget (<= 93% of 1000) despite alpha=0.82
    fast = InferenceRequestMeta(
        request_id="fast:n0",
        tenant_id="tenant-interactive",
        session_id="fast",
        task_id="fast",
        node_id="n0",
        node_role=NodeRole.SINGLE,
        priority_class="interactive",
        prompt_token_count=320,
        max_output_tokens=48,  # ~23 blocks <= 6% of 1000
        arrival_ts_ms=0.0,
    )
    fast_ws = dag.register_arrival(fast)
    assert await ctrl.admit_or_wait(fast, fast_ws, snaps) is True

    # EWMA telemetry & execution feedback updates internal estimate smoothly
    prev_est = ctrl._min_remaining_exec_ms(fast, fast_ws)  # noqa: SLF001
    for _ in range(5):
        ctrl.on_request_finished(
            fast,
            "b0",
            RequestOutcome(
                request_id="fast:n0",
                backend_id="b0",
                success=True,
                prompt_tokens=320,
                output_tokens=48,
                ttft_ms=220.0,
                tpot_ms=16.0,
            ),
            is_terminal_node=True,
        )
    updated_est = ctrl._min_remaining_exec_ms(fast, fast_ws)  # noqa: SLF001
    assert updated_est > prev_est

