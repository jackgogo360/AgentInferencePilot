import asyncio
import contextlib
import time
import uuid
from collections import deque
from collections.abc import Mapping, Sequence
from math import ceil
from typing import Any

from aip.admission import (
    BackendDispatchGate,
    BackendUnavailableError,
    PassthroughAdmissionController,
    TaskAwareAdmissionController,
    ThunderAgentSessionController,
)
from aip.clock import Clock, RealClock
from aip.config import AIPSettings, PolicyKind
from aip.graph import DAGTracker
from aip.interfaces import AdmissionPolicy, InferenceBackend, RoutingPolicy, TraceSink
from aip.metrics import (
    BACKEND_KV_USAGE_RATIO,
    BACKEND_PREEMPTIONS_TOTAL,
    BACKEND_PREFIX_CACHE_HITS_TOTAL,
    BACKEND_PREFIX_CACHE_QUERIES_TOTAL,
    KV_CACHE_HIT_RATIO,
    REQUEST_TPOT_MS,
    REQUEST_TTFT_MS,
    REQUESTS_TOTAL,
    SCHEDULER_OVERHEAD_MS,
)
from aip.models import (
    BackendHealth,
    BackendSnapshot,
    DispatchLease,
    InferenceRequestMeta,
    NodeRole,
    RequestOutcome,
    SchedulingDecision,
    TraceEvent,
)
from aip.router import (
    CacheAwareRouter,
    RoundRobinRouter,
    ShortestQueueRouter,
    ThunderAgentOriginRouter,
)


class PilotSchedulerService:
    """Control-plane scheduling coordinator implementing SchedulerDecisionService."""

    def __init__(
        self,
        policy_kind: PolicyKind,
        backends: Mapping[str, InferenceBackend],
        dag_tracker: DAGTracker,
        admission: AdmissionPolicy,
        router: RoutingPolicy,
        trace_sink: TraceSink | None = None,
        clock: Clock | None = None,
        block_size: int = 16,
        poll_interval_ms: float = 200.0,
        dispatch_gate: BackendDispatchGate | None = None,
    ) -> None:
        self.policy_kind = policy_kind
        self.backends = dict(backends)
        self.dag_tracker = dag_tracker
        self.admission = admission
        self.router = router
        self.trace_sink = trace_sink
        self._clock: Clock = clock or RealClock()
        self._block_size = block_size
        self._poll_interval_ms = poll_interval_ms
        self.dispatch_gate: BackendDispatchGate = dispatch_gate or BackendDispatchGate(
            clock=self._clock, unlimited=True
        )

        self._active_leases: dict[str, tuple[InferenceRequestMeta, DispatchLease]] = {}
        self._backend_ttft_history: dict[str, deque[float]] = {}
        self._backend_tpot_history: dict[str, deque[float]] = {}
        self._last_snapshots: list[BackendSnapshot] = []
        self._poll_task: asyncio.Task[None] | None = None
        self._stopped = False

    async def start(self) -> None:
        """Start background telemetry polling loop."""
        self._stopped = False
        await self.refresh_snapshots()
        if self._poll_task is None or self._poll_task.done():
            self._poll_task = asyncio.create_task(self._telemetry_loop())

    async def stop(self) -> None:
        """Stop background telemetry polling loop."""
        self._stopped = True
        if self._poll_task is not None and not self._poll_task.done():
            self._poll_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._poll_task
        self._poll_task = None

    @property
    def last_snapshots(self) -> list[BackendSnapshot]:
        return list(self._last_snapshots)

    async def refresh_snapshots(self) -> list[BackendSnapshot]:
        active_tokens_by_backend: dict[str, int] = {}
        for meta, lease in self._active_leases.values():
            est_tokens = meta.prompt_token_count + max(1, meta.max_output_tokens // 2)
            active_tokens_by_backend[lease.backend_id] = (
                active_tokens_by_backend.get(lease.backend_id, 0) + est_tokens
            )

        snaps: list[BackendSnapshot] = []
        for backend_id, backend in self.backends.items():
            snap = await backend.get_snapshot()
            updates: dict[str, Any] = {}
            if snap.health != BackendHealth.UNHEALTHY:
                if snap.active_decode_tokens == 0 and backend_id in active_tokens_by_backend:
                    updates["active_decode_tokens"] = active_tokens_by_backend[backend_id]
                if snap.avg_ttft_ms == 0.0:
                    ttft_hist = self._backend_ttft_history.get(backend_id)
                    if ttft_hist:
                        updates["avg_ttft_ms"] = sum(ttft_hist) / len(ttft_hist)
                if snap.avg_tpot_ms == 0.0:
                    tpot_hist = self._backend_tpot_history.get(backend_id)
                    if tpot_hist:
                        updates["avg_tpot_ms"] = sum(tpot_hist) / len(tpot_hist)
            if updates:
                snap = snap.model_copy(update=updates)

            snaps.append(snap)
            BACKEND_KV_USAGE_RATIO.labels(backend_id=backend_id).set(snap.kv_usage_ratio)
            BACKEND_PREEMPTIONS_TOTAL.labels(backend_id=backend_id).set(
                snap.preemption_count_total
            )
            BACKEND_PREFIX_CACHE_HITS_TOTAL.labels(backend_id=backend_id).set(
                snap.prefix_cache_hits_total
            )
            BACKEND_PREFIX_CACHE_QUERIES_TOTAL.labels(backend_id=backend_id).set(
                snap.prefix_cache_queries_total
            )
            if snap.health == BackendHealth.UNHEALTHY:
                invalidate = getattr(self.router, "invalidate_backend", None)
                if callable(invalidate):
                    invalidate(backend_id)
                invalidate_adm = getattr(self.admission, "invalidate_backend", None)
                if callable(invalidate_adm):
                    invalidate_adm(backend_id)
        self._last_snapshots = snaps
        self.dispatch_gate.on_snapshots(snaps)
        return snaps

    async def _telemetry_loop(self) -> None:
        while not self._stopped:
            await self._clock.sleep_ms(self._poll_interval_ms)
            if self._stopped:
                break
            snaps = await self.refresh_snapshots()
            on_tel = getattr(self.admission, "on_telemetry_update", None)
            if callable(on_tel):
                on_tel(snaps)

    async def _emit(self, event: TraceEvent) -> None:
        if self.trace_sink is not None:
            await self.trace_sink.emit(event)

    def _select_backend_with_exclusions(
        self,
        meta: InferenceRequestMeta,
        snapshots: Sequence[BackendSnapshot],
        exclude_backends: set[str] | None,
    ) -> str:
        if exclude_backends:
            if isinstance(self.router, CacheAwareRouter):
                return self.router.select_backend(
                    meta, snapshots, exclude_backends=exclude_backends
                )
            filtered = [s for s in snapshots if s.backend_id not in exclude_backends]
            return self.router.select_backend(meta, filtered)
        return self.router.select_backend(meta, snapshots)

    async def acquire_schedule(
        self,
        meta: InferenceRequestMeta,
        exclude_backends: set[str] | None = None,
    ) -> SchedulingDecision:
        t0 = time.perf_counter_ns()
        working_set = self.dag_tracker.register_arrival(meta)
        snapshots = await self.refresh_snapshots()
        t_wait_start_ms = self._clock.now_ms()
        t_pre_wait = time.perf_counter_ns()

        admitted = await self.admission.admit_or_wait(meta, working_set, snapshots)

        t_post_wait = time.perf_counter_ns()
        queue_wait_ms = max(0.0, self._clock.now_ms() - t_wait_start_ms)

        if not admitted:
            self.dag_tracker.mark_rejected(meta.task_id)
            t1 = time.perf_counter_ns()
            overhead_ms = ((t_pre_wait - t0) + (t1 - t_post_wait)) / 1_000_000.0
            SCHEDULER_OVERHEAD_MS.labels(policy=self.policy_kind.value).observe(overhead_ms)
            REQUESTS_TOTAL.labels(
                policy=self.policy_kind.value, tenant_id=meta.tenant_id, outcome="rejected"
            ).inc()
            await self._emit(
                TraceEvent(
                    event_ts_ms=self._clock.now_ms(),
                    event_type="rejected",
                    tenant_id=meta.tenant_id,
                    session_id=meta.session_id,
                    task_id=meta.task_id,
                    node_id=meta.node_id,
                    request_id=meta.request_id,
                    metadata={"queue_wait_ms": round(queue_wait_ms, 3)},
                )
            )
            return SchedulingDecision(
                admitted=False,
                reject_reason="admission_rejected",
                queue_wait_ms=queue_wait_ms,
                scheduler_overhead_ms=overhead_ms,
            )

        # Refresh snapshots if the request spent time waiting at the gate
        if queue_wait_ms > 0.0:
            snapshots = await self.refresh_snapshots()

        excluded = set(exclude_backends) if exclude_backends else set()
        try:
            backend_id = self._select_backend_with_exclusions(meta, snapshots, excluded)
        except RuntimeError:
            t1 = time.perf_counter_ns()
            overhead_ms = ((t_pre_wait - t0) + (t1 - t_post_wait)) / 1_000_000.0
            return SchedulingDecision(
                admitted=False,
                reject_reason="no_healthy_backend",
                queue_wait_ms=queue_wait_ms,
                scheduler_overhead_ms=overhead_ms,
            )

        on_disp = getattr(self.router, "on_request_dispatched", None)
        if callable(on_disp):
            on_disp(meta, backend_id)

        healthy_count = sum(
            1
            for s in snapshots
            if s.health != BackendHealth.UNHEALTHY and s.backend_id not in excluded
        )
        t_pre_gate = time.perf_counter_ns()
        gate_waited_ns = 0
        try:
            try:
                acquired = await self.dispatch_gate.acquire(
                    backend_id,
                    meta,
                    working_set,
                    allow_reroute=(healthy_count >= 2),
                )
            except BackendUnavailableError:
                t_fail_gate = time.perf_counter_ns()
                on_abort_fin = getattr(self.router, "on_request_finished", None)
                if callable(on_abort_fin):
                    on_abort_fin(
                        meta,
                        backend_id,
                        RequestOutcome(
                            request_id=meta.request_id,
                            backend_id=backend_id,
                            success=False,
                        ),
                    )
                excluded.add(backend_id)
                fresh_snaps = await self.refresh_snapshots()
                try:
                    backend_id = self._select_backend_with_exclusions(
                        meta, fresh_snaps, excluded
                    )
                except RuntimeError:
                    t1 = time.perf_counter_ns()
                    overhead_ms = ((t_pre_wait - t0) + (t1 - t_post_wait)) / 1_000_000.0
                    return SchedulingDecision(
                        admitted=False,
                        reject_reason="no_healthy_backend",
                        queue_wait_ms=max(0.0, self._clock.now_ms() - t_wait_start_ms),
                        scheduler_overhead_ms=overhead_ms,
                    )
                if callable(on_disp):
                    on_disp(meta, backend_id)
                t_resume_fail = time.perf_counter_ns()
                await self.dispatch_gate.acquire(
                    backend_id, meta, working_set, allow_reroute=False
                )
                t_post_fail = time.perf_counter_ns()
                gate_waited_ns = (t_fail_gate - t_pre_gate) + (t_post_fail - t_resume_fail)
                acquired = True

            if not acquired:
                t_mid_gate = time.perf_counter_ns()
                on_abort_fin = getattr(self.router, "on_request_finished", None)
                if callable(on_abort_fin):
                    on_abort_fin(
                        meta,
                        backend_id,
                        RequestOutcome(
                            request_id=meta.request_id,
                            backend_id=backend_id,
                            success=False,
                        ),
                    )
                fresh_snaps = await self.refresh_snapshots()
                first_backend_id = backend_id
                snap_map = {s.backend_id: s for s in fresh_snaps}
                reroute_excl = excluded | {first_backend_id}
                eligible_snaps = [
                    s
                    for s in fresh_snaps
                    if s.backend_id not in reroute_excl
                    and s.health != BackendHealth.UNHEALTHY
                    and s.kv_usage_ratio < 0.72
                    and self.dispatch_gate.queued_count(s.backend_id) == 0
                ]
                if eligible_snaps:
                    try:
                        if isinstance(self.router, CacheAwareRouter):
                            alt_id = self.router.select_backend(
                                meta, fresh_snaps, exclude_backends=reroute_excl
                            )
                        else:
                            alt_id = self.router.select_backend(meta, eligible_snaps)
                        alt_snap = snap_map.get(alt_id)
                        if (
                            alt_snap is not None
                            and alt_snap.kv_usage_ratio < 0.72
                            and self.dispatch_gate.queued_count(alt_id) == 0
                        ):
                            backend_id = alt_id
                        else:
                            backend_id = first_backend_id
                    except RuntimeError:
                        backend_id = first_backend_id
                else:
                    backend_id = first_backend_id
                if callable(on_disp):
                    on_disp(meta, backend_id)
                t_resume_gate = time.perf_counter_ns()
                await self.dispatch_gate.acquire(
                    backend_id, meta, working_set, allow_reroute=False
                )
                t_post_gate = time.perf_counter_ns()
                gate_waited_ns = (t_mid_gate - t_pre_gate) + (t_post_gate - t_resume_gate)
            elif gate_waited_ns == 0:
                t_post_gate = time.perf_counter_ns()
                gate_waited_ns = t_post_gate - t_pre_gate
        except BackendUnavailableError:
            t1 = time.perf_counter_ns()
            overhead_ms = ((t_pre_wait - t0) + (t1 - t_post_wait)) / 1_000_000.0
            return SchedulingDecision(
                admitted=False,
                reject_reason="no_healthy_backend",
                queue_wait_ms=max(0.0, self._clock.now_ms() - t_wait_start_ms),
                scheduler_overhead_ms=overhead_ms,
            )
        except BaseException:
            on_abort_fin = getattr(self.router, "on_request_finished", None)
            if callable(on_abort_fin):
                on_abort_fin(
                    meta,
                    backend_id,
                    RequestOutcome(
                        request_id=meta.request_id,
                        backend_id=backend_id,
                        success=False,
                    ),
                )
            raise
        queue_wait_ms = max(0.0, self._clock.now_ms() - t_wait_start_ms)

        on_adm_disp = getattr(self.admission, "on_request_dispatched", None)
        if callable(on_adm_disp):
            on_adm_disp(meta, backend_id)

        reserved_blocks = max(
            1, ceil((meta.prompt_token_count + meta.max_output_tokens) / self._block_size)
        )
        self.dag_tracker.mark_admitted(
            task_id=meta.task_id,
            request_id=meta.request_id,
            backend_id=backend_id,
            reserved_blocks=reserved_blocks,
        )

        lease = DispatchLease(
            lease_id=f"lease-{uuid.uuid4().hex[:12]}",
            request_id=meta.request_id,
            task_id=meta.task_id,
            tenant_id=meta.tenant_id,
            backend_id=backend_id,
            reserved_kv_blocks=reserved_blocks,
            issued_ts_ms=self._clock.now_ms(),
        )
        self._active_leases[lease.lease_id] = (meta, lease)

        t1 = time.perf_counter_ns()
        overhead_ms = max(
            0.0,
            ((t_pre_wait - t0) + (t1 - t_post_wait) - gate_waited_ns) / 1_000_000.0,
        )
        SCHEDULER_OVERHEAD_MS.labels(policy=self.policy_kind.value).observe(overhead_ms)

        await self._emit(
            TraceEvent(
                event_ts_ms=lease.issued_ts_ms,
                event_type="dispatched",
                tenant_id=meta.tenant_id,
                session_id=meta.session_id,
                task_id=meta.task_id,
                node_id=meta.node_id,
                request_id=meta.request_id,
                backend_id=backend_id,
                metadata={
                    "queue_wait_ms": round(queue_wait_ms, 3),
                    "scheduler_overhead_ms": round(overhead_ms, 4),
                    "role": meta.node_role.value,
                },
            )
        )
        return SchedulingDecision(
            admitted=True,
            lease=lease,
            queue_wait_ms=queue_wait_ms,
            scheduler_overhead_ms=overhead_ms,
        )

    async def release_schedule(
        self,
        lease: DispatchLease,
        outcome: RequestOutcome,
        is_terminal_node: bool = False,
    ) -> None:
        self.dispatch_gate.release(lease.backend_id)

        record = self._active_leases.pop(lease.lease_id, None)
        meta: InferenceRequestMeta | None = record[0] if record is not None else None
        node_id = meta.node_id if meta is not None else lease.request_id

        if meta is not None:
            terminal = is_terminal_node or (meta.node_role == NodeRole.AGGREGATOR)
            on_fin = getattr(self.router, "on_request_finished", None)
            if callable(on_fin):
                on_fin(meta, lease.backend_id, outcome)
            on_adm_fin = getattr(self.admission, "on_request_finished", None)
            if callable(on_adm_fin):
                on_adm_fin(meta, lease.backend_id, outcome, is_terminal_node=terminal)
        else:
            terminal = is_terminal_node

        self.dag_tracker.mark_request_finished(
            task_id=lease.task_id,
            node_id=node_id,
            request_id=lease.request_id,
            outcome=outcome,
            is_terminal_node=terminal,
        )

        outcome_label = "ok" if outcome.success else "error"
        REQUESTS_TOTAL.labels(
            policy=self.policy_kind.value, tenant_id=lease.tenant_id, outcome=outcome_label
        ).inc()
        if outcome.success:
            if outcome.ttft_ms > 0.0:
                self._backend_ttft_history.setdefault(
                    lease.backend_id, deque(maxlen=64)
                ).append(outcome.ttft_ms)
            REQUEST_TTFT_MS.labels(
                policy=self.policy_kind.value, tenant_id=lease.tenant_id
            ).observe(outcome.ttft_ms)
            if outcome.tpot_ms > 0:
                self._backend_tpot_history.setdefault(
                    lease.backend_id, deque(maxlen=64)
                ).append(outcome.tpot_ms)
                REQUEST_TPOT_MS.labels(
                    policy=self.policy_kind.value, tenant_id=lease.tenant_id
                ).observe(outcome.tpot_ms)
            if outcome.prompt_tokens > 0:
                hit_ratio = min(1.0, outcome.cached_prefix_tokens / outcome.prompt_tokens)
                KV_CACHE_HIT_RATIO.labels(policy=self.policy_kind.value).observe(hit_ratio)

        await self._emit(
            TraceEvent(
                event_ts_ms=self._clock.now_ms(),
                event_type="completed" if outcome.success else "failed",
                tenant_id=lease.tenant_id,
                session_id=meta.session_id if meta is not None else lease.task_id,
                task_id=lease.task_id,
                node_id=node_id,
                request_id=lease.request_id,
                backend_id=lease.backend_id,
                metadata={
                    "ttft_ms": round(outcome.ttft_ms, 3),
                    "tpot_ms": round(outcome.tpot_ms, 3),
                    "cached_prefix_tokens": outcome.cached_prefix_tokens,
                    "preempted_count": outcome.preempted_count,
                },
            )
        )

        snapshots = await self.refresh_snapshots()
        on_rel = getattr(self.admission, "on_task_released", None)
        if callable(on_rel):
            on_rel(snapshots)

    async def complete_task(self, task_id: str, success: bool = True) -> None:
        """Mark an entire multi-turn / DAG task as done and trigger pending admissions."""
        self.dag_tracker.complete_task(task_id, success=success)
        snapshots = await self.refresh_snapshots()
        on_rel = getattr(self.admission, "on_task_released", None)
        if callable(on_rel):
            on_rel(snapshots)


def build_scheduler_for_policy(
    policy_kind: PolicyKind,
    backends: Mapping[str, InferenceBackend],
    settings: AIPSettings | None = None,
    clock: Clock | None = None,
    trace_sink: TraceSink | None = None,
    tenant_weights: dict[str, float] | None = None,
    fanout_cap_per_backend: int = 2,
) -> PilotSchedulerService:
    """Construct a complete PilotSchedulerService wired for a given PolicyKind."""
    cfg = settings or AIPSettings(policy=policy_kind)
    clk: Clock = clock or RealClock()
    dag_tracker = DAGTracker(block_size=cfg.kv_block_size_tokens, clock=clk)

    router: Any
    admission: Any
    dispatch_gate: BackendDispatchGate
    if policy_kind == PolicyKind.ROUND_ROBIN:
        admission = PassthroughAdmissionController()
        router = RoundRobinRouter()
        dispatch_gate = BackendDispatchGate(
            max_inflight_per_backend=cfg.max_backend_inflight, clock=clk, unlimited=True
        )
    elif policy_kind == PolicyKind.SHORTEST_QUEUE:
        admission = PassthroughAdmissionController()
        router = ShortestQueueRouter()
        dispatch_gate = BackendDispatchGate(
            max_inflight_per_backend=cfg.max_backend_inflight, clock=clk, unlimited=True
        )
    elif policy_kind == PolicyKind.CACHE_AWARE_ONLY:
        admission = PassthroughAdmissionController()
        router = CacheAwareRouter(
            block_size=cfg.kv_block_size_tokens,
            clock=clk,
            fanout_cap_per_backend=fanout_cap_per_backend,
        )
        dispatch_gate = BackendDispatchGate(
            max_inflight_per_backend=cfg.max_backend_inflight, clock=clk, unlimited=True
        )
    elif policy_kind == PolicyKind.THUNDER_AGENT_SESSION:
        origin_router = ThunderAgentOriginRouter()
        router = origin_router
        admission = ThunderAgentSessionController(
            clock=clk,
            block_size=cfg.kv_block_size_tokens,
            origin_router=origin_router,
        )
        dispatch_gate = BackendDispatchGate(
            max_inflight_per_backend=cfg.max_backend_inflight, clock=clk, unlimited=True
        )
    else:
        admission = TaskAwareAdmissionController(
            dag_tracker=dag_tracker,
            clock=clk,
            mode=cfg.admission_mode,
            alpha_init=cfg.kv_watermark_init,
            alpha_min=cfg.kv_watermark_min,
            alpha_max=cfg.kv_watermark_max,
            tenant_weights=tenant_weights,
            enable_tool_wait_backfill=cfg.enable_tool_wait_backfill,
            slo_reject_grace_ratio=cfg.slo_reject_grace_ratio,
            tenant_cost_half_life_ms=cfg.tenant_cost_half_life_ms,
            max_tenant_kv_share=cfg.max_tenant_kv_share,
        )
        dispatch_gate = BackendDispatchGate(
            max_inflight_per_backend=cfg.max_backend_inflight,
            clock=clk,
            unlimited=False,
            dag_tracker=dag_tracker,
            reroute_wait_ms=cfg.dispatch_reroute_wait_ms,
        )
        router = CacheAwareRouter(
            block_size=cfg.kv_block_size_tokens,
            clock=clk,
            fanout_cap_per_backend=fanout_cap_per_backend,
            queued_lookup=dispatch_gate.queued_count,
        )

    return PilotSchedulerService(
        policy_kind=policy_kind,
        backends=backends,
        dag_tracker=dag_tracker,
        admission=admission,
        router=router,
        trace_sink=trace_sink,
        clock=clk,
        block_size=cfg.kv_block_size_tokens,
        poll_interval_ms=float(cfg.telemetry_poll_interval_ms),
        dispatch_gate=dispatch_gate,
    )


__all__ = ["PilotSchedulerService", "Sequence", "build_scheduler_for_policy"]
