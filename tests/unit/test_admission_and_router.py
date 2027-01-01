from aip.admission import TaskAwareAdmissionController
from aip.clock import VirtualClock
from aip.config import AdmissionMode
from aip.graph import DAGTracker, compute_synthetic_prefix_hashes
from aip.models import BackendHealth, BackendSnapshot, InferenceRequestMeta, NodeRole
from aip.router import CacheAwareRouter


def _make_snap(
    backend_id: str,
    total: int = 200,
    used: int = 50,
    running: int = 1,
    waiting: int = 0,
    preempt_rate: float = 0.0,
    preempt_count: int = 0,
) -> BackendSnapshot:
    return BackendSnapshot(
        backend_id=backend_id,
        health=BackendHealth.HEALTHY,
        total_kv_blocks=total,
        used_kv_blocks=used,
        running_requests=running,
        waiting_requests=waiting,
        preemption_rate_per_sec=preempt_rate,
        preemption_count_total=preempt_count,
    )


async def test_admission_continuation_bypasses_gate_and_aimd_reacts() -> None:
    clock = VirtualClock()
    dag = DAGTracker(block_size=16, clock=clock)
    ctrl = TaskAwareAdmissionController(
        dag_tracker=dag,
        clock=clock,
        mode=AdmissionMode.STRICT_SLO,
        alpha_init=0.88,
        alpha_min=0.68,
        alpha_max=0.94,
        recovery_polls=2,
    )

    snaps = [_make_snap("b0", total=200, used=100)]
    planner_meta = InferenceRequestMeta(
        request_id="t1:n0",
        tenant_id="t-a",
        session_id="t1",
        task_id="t1",
        node_id="n0",
        node_role=NodeRole.PLANNER,
        prompt_token_count=512,
        max_output_tokens=128,
        arrival_ts_ms=0.0,
        expected_fanout=3,
    )
    ws = dag.register_arrival(planner_meta)
    admitted = await ctrl.admit_or_wait(planner_meta, ws, snaps)
    assert admitted is True
    dag.mark_admitted("t1", "t1:n0", "b0", reserved_blocks=40)

    # Preemption signal tightens AIMD watermark multiplicatively
    ctrl.on_telemetry_update(
        [_make_snap("b0", total=200, used=188, preempt_rate=1.0, preempt_count=2)]
    )
    assert ctrl.watermark_alpha < 0.88

    # Even under extreme KV pressure, continuation node of admitted task t1 must proceed
    agg_meta = InferenceRequestMeta(
        request_id="t1:agg",
        tenant_id="t-a",
        session_id="t1",
        task_id="t1",
        node_id="agg",
        parent_node_ids=["n0"],
        node_role=NodeRole.AGGREGATOR,
        prompt_token_count=1024,
        max_output_tokens=128,
        arrival_ts_ms=10.0,
    )
    agg_ws = dag.register_arrival(agg_meta)
    assert (
        await ctrl.admit_or_wait(agg_meta, agg_ws, [_make_snap("b0", total=200, used=196)])
        is True
    )

    # Two clean low-usage polls recover watermark
    ctrl.on_telemetry_update([_make_snap("b0", total=200, used=40, preempt_rate=0.0)])
    alpha_after_1 = ctrl.watermark_alpha
    ctrl.on_telemetry_update([_make_snap("b0", total=200, used=40, preempt_rate=0.0)])
    assert ctrl.watermark_alpha > alpha_after_1


def test_cache_aware_router_affinity_and_fanout_spillover() -> None:
    clock = VirtualClock()
    router = CacheAwareRouter(block_size=16, clock=clock, fanout_cap_per_backend=2)

    hashes = compute_synthetic_prefix_hashes("plan-1", 1024, 1024, "n0", block_size=16)
    planner = InferenceRequestMeta(
        request_id="t1:n0",
        session_id="t1",
        task_id="t1",
        node_id="n0",
        node_role=NodeRole.PLANNER,
        prompt_token_count=1024,
        max_output_tokens=128,
        prefix_block_hashes=hashes,
        arrival_ts_ms=0.0,
    )
    snaps = [_make_snap("b0", used=20, running=0), _make_snap("b1", used=20, running=0)]
    chosen = router.select_backend(planner, snaps)
    assert chosen == "b0"
    router.on_request_dispatched(planner, "b0")

    # Worker 1 still shares prefix & stays within fanout_cap (1 active on b0 -> routes to b0)
    w_hashes = compute_synthetic_prefix_hashes("plan-1", 1280, 1024, "w1", block_size=16)
    w1 = InferenceRequestMeta(
        request_id="t1:w1",
        session_id="t1",
        task_id="t1",
        node_id="w1",
        node_role=NodeRole.WORKER,
        prompt_token_count=1280,
        max_output_tokens=128,
        prefix_block_hashes=w_hashes,
        arrival_ts_ms=10.0,
    )
    assert router.select_backend(w1, snaps) == "b0"
    router.on_request_dispatched(w1, "b0")

    # Worker 2 sees b0 already has 2 active branches (at fanout_cap), so it spills over to b1
    w2 = InferenceRequestMeta(
        request_id="t1:w2",
        session_id="t1",
        task_id="t1",
        node_id="w2",
        node_role=NodeRole.WORKER,
        prompt_token_count=1280,
        max_output_tokens=128,
        prefix_block_hashes=w_hashes,
        arrival_ts_ms=15.0,
    )
    assert router.select_backend(w2, snaps) == "b1"


def test_cache_aware_router_avoids_stale_snapshot_thundering_herd() -> None:
    clock = VirtualClock()
    router = CacheAwareRouter(block_size=16, clock=clock)
    stale_snaps = [_make_snap("b0", used=0, running=0), _make_snap("b1", used=0, running=0)]

    t1 = InferenceRequestMeta(
        request_id="t-a:n0",
        session_id="t-a",
        task_id="t-a",
        node_id="n0",
        prompt_token_count=512,
        arrival_ts_ms=0.0,
    )
    b_a = router.select_backend(t1, stale_snaps)
    router.on_request_dispatched(t1, b_a)

    t2 = InferenceRequestMeta(
        request_id="t-b:n0",
        session_id="t-b",
        task_id="t-b",
        node_id="n0",
        prompt_token_count=512,
        arrival_ts_ms=1.0,
    )
    b_b = router.select_backend(t2, stale_snaps)
    assert b_a != b_b
