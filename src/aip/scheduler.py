import asyncio
import contextlib
import time
import uuid
from collections import deque
from collections.abc import Callable, Mapping, Sequence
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
from aip.discovery import (
    BackendEndpoint,
    EndpointDiff,
    SharedStateStore,
    diff_endpoints,
)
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
        enable_gray_circuit_breaker: bool = True,
        gray_failure_ttft_ratio: float = 3.0,
        gray_breaker_cooldown_ms: float = 2_000.0,
        shared_state: SharedStateStore | None = None,
        discovery: Any | None = None,
        backend_factory: Callable[[BackendEndpoint], InferenceBackend] | None = None,
        discovery_interval_ms: float = 2_000.0,
        control_plane_id: str | None = None,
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
        self._enable_gray_circuit_breaker = enable_gray_circuit_breaker
        self._gray_failure_ttft_ratio = max(1.2, gray_failure_ttft_ratio)
        self._gray_breaker_cooldown_ms = max(50.0, gray_breaker_cooldown_ms)
        self.shared_state = shared_state
        self.discovery = discovery
        self._backend_factory = backend_factory
        self._discovery_interval_ms = max(100.0, discovery_interval_ms)
        self.control_plane_id = control_plane_id or f"cp-{uuid.uuid4().hex[:8]}"

        self._active_leases: dict[str, tuple[InferenceRequestMeta, DispatchLease]] = {}
        self._backend_ttft_history: dict[str, deque[float]] = {}
        self._backend_tpot_history: dict[str, deque[float]] = {}
        self._manual_health: dict[str, BackendHealth] = {}
        self._consecutive_failures: dict[str, int] = {}
        self._degraded_until_ms: dict[str, float] = {}
        self._degraded_streak: dict[str, int] = {}
        self._half_open_probe_in_flight: dict[str, str] = {}
        self._last_snapshots: list[BackendSnapshot] = []
        self._known_endpoints: dict[str, BackendEndpoint] = {}
        self._last_event_seq = 0
        self._poll_task: asyncio.Task[None] | None = None
        self._discovery_task: asyncio.Task[None] | None = None
        self._stopped = False

    def add_backend(self, backend: InferenceBackend, *, backend_id: str | None = None) -> None:
        """Dynamically register an inference backend instance."""
        bid = backend_id or backend.backend_id
        self.backends[bid] = backend
        self._manual_health.pop(bid, None)
        self._consecutive_failures.pop(bid, None)
        self._degraded_until_ms.pop(bid, None)

    async def remove_backend(self, backend_id: str) -> bool:
        """Remove a backend from active scheduling and close its client cleanly."""
        backend = self.backends.pop(backend_id, None)
        if backend is None:
            return False
        self._manual_health.pop(backend_id, None)
        self._consecutive_failures.pop(backend_id, None)
        self._degraded_until_ms.pop(backend_id, None)
        self._degraded_streak.pop(backend_id, None)
        self._half_open_probe_in_flight.pop(backend_id, None)
        invalidate = getattr(self.router, "invalidate_backend", None)
        if callable(invalidate):
            invalidate(backend_id)
        invalidate_adm = getattr(self.admission, "invalidate_backend", None)
        if callable(invalidate_adm):
            invalidate_adm(backend_id)
        close_fn = getattr(backend, "close", None)
        if callable(close_fn):
            res = close_fn()
            if hasattr(res, "__await__"):
                await res
        return True

    async def reconcile_endpoints(
        self, endpoints: list[BackendEndpoint] | None = None
    ) -> EndpointDiff:
        """Reconcile active backends against a discovery EndpointSlice snapshot."""
        if endpoints is not None:
            diff = diff_endpoints(self._known_endpoints, endpoints)
            self._known_endpoints = {ep.backend_id: ep for ep in endpoints}
        elif self.discovery is not None:
            sync_fn = getattr(self.discovery, "sync_diff", None)
            if callable(sync_fn):
                res = sync_fn()
                diff = await res if hasattr(res, "__await__") else res
                if isinstance(diff, EndpointDiff):
                    for ep in diff.added + diff.updated + diff.draining:
                        self._known_endpoints[ep.backend_id] = ep
                    for bid in diff.removed_ids:
                        self._known_endpoints.pop(bid, None)
            else:
                disc_once = await self.discovery.discover_once()
                diff = diff_endpoints(self._known_endpoints, disc_once)
                self._known_endpoints = {ep.backend_id: ep for ep in disc_once}
        else:
            return EndpointDiff()

        for ep in diff.added:
            if ep.backend_id not in self.backends and self._backend_factory is not None:
                self.add_backend(self._backend_factory(ep), backend_id=ep.backend_id)
            if not ep.ready or not ep.serving:
                self._manual_health[ep.backend_id] = BackendHealth.UNHEALTHY

        for ep in diff.draining:
            if ep.backend_id not in self.backends and self._backend_factory is not None:
                self.add_backend(self._backend_factory(ep), backend_id=ep.backend_id)
            self.set_backend_drain(ep.backend_id, draining=True)

        for ep in diff.updated:
            existing = self.backends.get(ep.backend_id)
            if existing is None and self._backend_factory is not None:
                self.add_backend(self._backend_factory(ep), backend_id=ep.backend_id)
                existing = self.backends.get(ep.backend_id)
            if existing is not None:
                prev_url = getattr(existing, "base_url", None)
                if (
                    isinstance(prev_url, str)
                    and prev_url.rstrip("/") != ep.base_url.rstrip("/")
                    and self._backend_factory is not None
                ):
                    await self.remove_backend(ep.backend_id)
                    self.add_backend(self._backend_factory(ep), backend_id=ep.backend_id)
                else:
                    if hasattr(existing, "pool_role"):
                        with contextlib.suppress(AttributeError):
                            existing.pool_role = ep.pool_role
                    if hasattr(existing, "compute_scale"):
                        with contextlib.suppress(AttributeError):
                            existing.compute_scale = ep.compute_scale
                if ep.terminating:
                    self.set_backend_drain(ep.backend_id, draining=True)
                elif ep.ready and ep.serving:
                    self.set_backend_drain(ep.backend_id, draining=False)
                else:
                    self._manual_health[ep.backend_id] = BackendHealth.UNHEALTHY

        for bid in diff.removed_ids:
            await self.remove_backend(bid)

        return diff

    async def _sync_remote_reserved_to_admission(self) -> None:
        if self.shared_state is None:
            return
        set_remote = getattr(self.admission, "set_remote_reserved_blocks", None)
        if not callable(set_remote):
            return
        with contextlib.suppress(Exception):
            remote_map = await self.shared_state.get_all_reserved_blocks(
                exclude_control_plane_id=self.control_plane_id
            )
            set_remote(sum(remote_map.values()))

    async def _discovery_loop(self) -> None:
        while not self._stopped and self.discovery is not None:
            with contextlib.suppress(Exception):
                await self.reconcile_endpoints()
            await self._clock.sleep_ms(self._discovery_interval_ms)

    def set_backend_drain(self, backend_id: str, draining: bool = True) -> bool:
        """Mark or unmark a backend as DRAINING (refuse new sessions, finish active)."""
        if backend_id not in self.backends:
            return False
        if draining:
            self._manual_health[backend_id] = BackendHealth.DRAINING
        else:
            self._manual_health.pop(backend_id, None)
        set_fn = getattr(self.backends[backend_id], "set_health", None)
        if callable(set_fn):
            set_fn(BackendHealth.DRAINING if draining else BackendHealth.HEALTHY)
        return True

    async def start(self) -> None:
        """Start background telemetry polling and optional service discovery loops."""
        self._stopped = False
        if self.discovery is not None:
            with contextlib.suppress(Exception):
                await self.reconcile_endpoints()
        await self.refresh_snapshots()
        if self._poll_task is None or self._poll_task.done():
            self._poll_task = asyncio.create_task(self._telemetry_loop())
        if self.discovery is not None and (
            self._discovery_task is None or self._discovery_task.done()
        ):
            self._discovery_task = asyncio.create_task(self._discovery_loop())

    async def stop(self) -> None:
        """Stop background telemetry and discovery loops."""
        self._stopped = True
        for task_attr in ("_poll_task", "_discovery_task"):
            task = getattr(self, task_attr)
            if task is not None and not task.done():
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            setattr(self, task_attr, None)

    @property
    def last_snapshots(self) -> list[BackendSnapshot]:
        return list(self._last_snapshots)

    async def refresh_snapshots(self) -> list[BackendSnapshot]:
        now_ms = self._clock.now_ms()
        active_tokens_by_backend: dict[str, int] = {}
        for meta, lease in self._active_leases.values():
            est_tokens = meta.prompt_token_count + max(1, meta.max_output_tokens // 2)
            active_tokens_by_backend[lease.backend_id] = (
                active_tokens_by_backend.get(lease.backend_id, 0) + est_tokens
            )

        snaps: list[BackendSnapshot] = []
        apply_kv_events = getattr(self.router, "apply_kv_events", None)
        local_kv_events: list[Any] = []
        for backend_id, backend in list(self.backends.items()):
            drain_kv = getattr(backend, "drain_kv_events", None)
            if callable(drain_kv):
                kv_evs = drain_kv()
                if kv_evs:
                    local_kv_events.extend(kv_evs)
                    if callable(apply_kv_events):
                        apply_kv_events(kv_evs)

            snap = await backend.get_snapshot()
            updates: dict[str, Any] = {}
            manual = self._manual_health.get(backend_id)
            if manual == BackendHealth.DRAINING and snap.health != BackendHealth.UNHEALTHY:
                updates["health"] = BackendHealth.DRAINING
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

        if self._enable_gray_circuit_breaker:
            effective_ttfts: dict[str, float] = {}
            for s in snaps:
                if s.health == BackendHealth.UNHEALTHY:
                    continue
                hist = self._backend_ttft_history.get(s.backend_id)
                eff = (sum(hist) / len(hist)) if hist else s.avg_ttft_ms
                if eff > 0.0:
                    effective_ttfts[s.backend_id] = eff
            updated_snaps: list[BackendSnapshot] = []
            for snap in snaps:
                bid = snap.backend_id
                if snap.health in (BackendHealth.UNHEALTHY, BackendHealth.DRAINING):
                    updated_snaps.append(snap)
                    continue
                eff_ttft = effective_ttfts.get(bid, 0.0)
                peer_ttfts = sorted(
                    v for k, v in effective_ttfts.items() if k != bid
                )
                peer_median = peer_ttfts[len(peer_ttfts) // 2] if peer_ttfts else 0.0
                is_slow = (
                    bool(peer_ttfts)
                    and eff_ttft > max(200.0, peer_median * self._gray_failure_ttft_ratio)
                )
                is_failing = self._consecutive_failures.get(bid, 0) >= 2
                cooldown_active = self._degraded_until_ms.get(bid, 0.0) > now_ms
                if (
                    is_slow
                    or is_failing
                    or cooldown_active
                    or snap.health == BackendHealth.DEGRADED
                ):
                    if bid not in self._degraded_until_ms:
                        streak = self._degraded_streak.get(bid, 0)
                        cooldown = min(16_000.0, self._gray_breaker_cooldown_ms * (2**streak))
                        self._degraded_until_ms[bid] = now_ms + cooldown
                        self._degraded_streak[bid] = streak + 1
                    if snap.health == BackendHealth.HEALTHY:
                        snap = snap.model_copy(update={"health": BackendHealth.DEGRADED})
                updated_snaps.append(snap)
            snaps = updated_snaps

        self._last_snapshots = snaps
        self.dispatch_gate.on_snapshots(snaps)
        if self.shared_state is not None:
            if local_kv_events:
                with contextlib.suppress(Exception):
                    await self.shared_state.publish_kv_events(
                        self.control_plane_id, local_kv_events
                    )
            with contextlib.suppress(Exception):
                seq, remote_evs = await self.shared_state.pull_kv_events(
                    self._last_event_seq,
                    exclude_emitter_id=self.control_plane_id,
                )
                self._last_event_seq = max(self._last_event_seq, seq)
                if remote_evs and callable(apply_kv_events):
                    apply_kv_events(remote_evs)
            await self._sync_remote_reserved_to_admission()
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

    def _select_dispatch_target(
        self,
        meta: InferenceRequestMeta,
        snapshots: Sequence[BackendSnapshot],
        exclude_backends: set[str] | None,
    ) -> tuple[str | None, str, float]:
        excl = exclude_backends or set()
        alive = [
            s
            for s in snapshots
            if s.health != BackendHealth.UNHEALTHY and s.backend_id not in excl
        ]
        if not alive:
            raise RuntimeError("No healthy backend available for routing")

        is_cont = self.dag_tracker.is_task_admitted(meta.task_id) or bool(meta.parent_node_ids)
        eligible = (
            alive
            if is_cont
            else [s for s in alive if s.health != BackendHealth.DRAINING]
        )
        if not eligible:
            raise RuntimeError("No non-draining healthy backend available for routing")

        healthy_only = [s for s in eligible if s.health == BackendHealth.HEALTHY]
        if healthy_only and len(healthy_only) < len(eligible):
            now_ms = self._clock.now_ms()
            for snap in eligible:
                bid = snap.backend_id
                if (
                    snap.health == BackendHealth.DEGRADED
                    and bid not in self._half_open_probe_in_flight
                    and now_ms >= self._degraded_until_ms.get(bid, 0.0)
                ):
                    self._half_open_probe_in_flight[bid] = meta.request_id
                    return None, bid, 0.0
            eligible = healthy_only

        if isinstance(self.router, CacheAwareRouter):
            return self.router.select_pd_pair(meta, eligible, exclude_backends=excl)
        return None, self.router.select_backend(meta, eligible), 0.0

    def _select_backend_with_exclusions(
        self,
        meta: InferenceRequestMeta,
        snapshots: Sequence[BackendSnapshot],
        exclude_backends: set[str] | None,
    ) -> str:
        _, backend_id, _ = self._select_dispatch_target(meta, snapshots, exclude_backends)
        return backend_id

    async def acquire_schedule(
        self,
        meta: InferenceRequestMeta,
        exclude_backends: set[str] | None = None,
    ) -> SchedulingDecision:
        t0 = time.perf_counter_ns()
        working_set = self.dag_tracker.register_arrival(meta)
        snapshots = await self.refresh_snapshots()
        if (
            self.shared_state is not None
            and isinstance(self.router, CacheAwareRouter)
            and self.router.get_session_pin(meta.session_id) is None
        ):
            with contextlib.suppress(Exception):
                remote_pin = await self.shared_state.get_session_pin(meta.session_id)
                if remote_pin and remote_pin in self.backends:
                    self.router.set_session_pin(meta.session_id, remote_pin)
        t_wait_start_ms = self._clock.now_ms()
        t_pre_wait = time.perf_counter_ns()

        admitted = await self.admission.admit_or_wait(meta, working_set, snapshots)

        t_post_wait = time.perf_counter_ns()
        queue_wait_ms = max(0.0, self._clock.now_ms() - t_wait_start_ms)

        if not admitted:
            self.dag_tracker.mark_rejected(meta.task_id)
            reason = str(getattr(self.admission, "last_reject_reason", "admission_rejected"))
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
                    metadata={"queue_wait_ms": round(queue_wait_ms, 3), "reason": reason},
                )
            )
            return SchedulingDecision(
                admitted=False,
                reject_reason=reason,
                queue_wait_ms=queue_wait_ms,
                scheduler_overhead_ms=overhead_ms,
            )

        # Refresh snapshots if the request spent time waiting at the gate
        if queue_wait_ms > 0.0:
            snapshots = await self.refresh_snapshots()

        excluded = set(exclude_backends) if exclude_backends else set()
        try:
            prefill_backend_id, backend_id, est_transfer_ms = self._select_dispatch_target(
                meta, snapshots, excluded
            )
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
                    prefill_backend_id, backend_id, est_transfer_ms = (
                        self._select_dispatch_target(meta, fresh_snaps, excluded)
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
                            alt_prefill, alt_id, alt_xfer = self.router.select_pd_pair(
                                meta, fresh_snaps, exclude_backends=reroute_excl
                            )
                        else:
                            alt_id = self.router.select_backend(meta, eligible_snaps)
                            alt_prefill, alt_xfer = None, 0.0
                        alt_snap = snap_map.get(alt_id)
                        if (
                            alt_snap is not None
                            and alt_snap.kv_usage_ratio < 0.72
                            and self.dispatch_gate.queued_count(alt_id) == 0
                        ):
                            prefill_backend_id = alt_prefill
                            backend_id = alt_id
                            est_transfer_ms = alt_xfer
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

        if prefill_backend_id == backend_id:
            prefill_backend_id = None
            est_transfer_ms = 0.0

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
            prefill_backend_id=prefill_backend_id,
            estimated_kv_transfer_ms=est_transfer_ms,
            reserved_kv_blocks=reserved_blocks,
            issued_ts_ms=self._clock.now_ms(),
        )
        self._active_leases[lease.lease_id] = (meta, lease)
        if self.shared_state is not None:
            with contextlib.suppress(Exception):
                await self.shared_state.allocate_kv_reservation(
                    lease_id=lease.lease_id,
                    control_plane_id=self.control_plane_id,
                    backend_id=backend_id,
                    blocks=reserved_blocks,
                )
                await self.shared_state.set_session_pin(meta.session_id, backend_id)

        t1 = time.perf_counter_ns()
        overhead_ms = max(
            0.0,
            ((t_pre_wait - t0) + (t1 - t_post_wait) - gate_waited_ns) / 1_000_000.0,
        )
        SCHEDULER_OVERHEAD_MS.labels(policy=self.policy_kind.value).observe(overhead_ms)

        trace_meta: dict[str, str | int | float | bool] = {
            "queue_wait_ms": round(queue_wait_ms, 3),
            "scheduler_overhead_ms": round(overhead_ms, 4),
            "role": meta.node_role.value,
        }
        if prefill_backend_id is not None:
            trace_meta["prefill_backend_id"] = prefill_backend_id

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
                metadata=trace_meta,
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
        if self.shared_state is not None:
            with contextlib.suppress(Exception):
                await self.shared_state.release_kv_reservation(lease.lease_id)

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
        bid = lease.backend_id
        if outcome.success:
            self._consecutive_failures[bid] = 0
            if outcome.ttft_ms > 0.0:
                self._backend_ttft_history.setdefault(bid, deque(maxlen=16)).append(
                    outcome.ttft_ms
                )
            REQUEST_TTFT_MS.labels(
                policy=self.policy_kind.value, tenant_id=lease.tenant_id
            ).observe(outcome.ttft_ms)
            if outcome.tpot_ms > 0:
                self._backend_tpot_history.setdefault(bid, deque(maxlen=16)).append(
                    outcome.tpot_ms
                )
                REQUEST_TPOT_MS.labels(
                    policy=self.policy_kind.value, tenant_id=lease.tenant_id
                ).observe(outcome.tpot_ms)
            if outcome.prompt_tokens > 0:
                hit_ratio = min(1.0, outcome.cached_prefix_tokens / outcome.prompt_tokens)
                KV_CACHE_HIT_RATIO.labels(policy=self.policy_kind.value).observe(hit_ratio)
        else:
            self._consecutive_failures[bid] = self._consecutive_failures.get(bid, 0) + 1

        if self._half_open_probe_in_flight.get(bid) == lease.request_id:
            self._half_open_probe_in_flight.pop(bid, None)
            peer_ttfts = [
                s.avg_ttft_ms
                for s in self._last_snapshots
                if s.backend_id != bid
                and s.health == BackendHealth.HEALTHY
                and s.avg_ttft_ms > 0.0
            ]
            baseline_ttft = min(peer_ttfts) if peer_ttfts else 100.0
            healthy_probe = outcome.success and outcome.ttft_ms <= max(
                250.0, baseline_ttft * max(1.8, self._gray_failure_ttft_ratio * 0.7)
            )
            if healthy_probe:
                self._degraded_until_ms.pop(bid, None)
                self._degraded_streak[bid] = 0
                hist = self._backend_ttft_history.get(bid)
                if hist is not None:
                    hist.clear()
                    if outcome.ttft_ms > 0.0:
                        hist.append(outcome.ttft_ms)
            else:
                streak = self._degraded_streak.get(bid, 1)
                cooldown = min(16_000.0, self._gray_breaker_cooldown_ms * (2**streak))
                self._degraded_until_ms[bid] = self._clock.now_ms() + cooldown
                self._degraded_streak[bid] = streak + 1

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

    async def cancel_task(self, task_id: str, reason: str = "client_disconnected") -> int:
        """Cascade-cancel all pending/in-flight slots and KV reservations for a DAG task."""
        aborted = 0
        cancel_adm = getattr(self.admission, "cancel_task", None)
        if callable(cancel_adm):
            aborted += int(cancel_adm(task_id))
        aborted += self.dispatch_gate.cancel_task(task_id)

        matching_leases = [
            (lid, rec)
            for lid, rec in list(self._active_leases.items())
            if rec[0].task_id == task_id
        ]
        for lid, (meta, lease) in matching_leases:
            self._active_leases.pop(lid, None)
            self.dispatch_gate.release(lease.backend_id)
            fail_outcome = RequestOutcome(
                request_id=meta.request_id,
                backend_id=lease.backend_id,
                success=False,
                prompt_tokens=meta.prompt_token_count,
                error_message=reason,
            )
            on_fin = getattr(self.router, "on_request_finished", None)
            if callable(on_fin):
                on_fin(meta, lease.backend_id, fail_outcome)
            on_adm_fin = getattr(self.admission, "on_request_finished", None)
            if callable(on_adm_fin):
                on_adm_fin(meta, lease.backend_id, fail_outcome, is_terminal_node=True)
            aborted += 1

        aborted_reqs = self.dag_tracker.cancel_task(task_id, reason=reason)
        aborted = max(aborted, len(aborted_reqs))
        await self._emit(
            TraceEvent(
                event_ts_ms=self._clock.now_ms(),
                event_type="cancelled",
                tenant_id="default",
                session_id=task_id,
                task_id=task_id,
                node_id="*",
                request_id=f"cancel-{task_id}",
                metadata={"reason": reason, "aborted_count": aborted},
            )
        )
        snapshots = await self.refresh_snapshots()
        on_rel = getattr(self.admission, "on_task_released", None)
        if callable(on_rel):
            on_rel(snapshots)
        return aborted

    def update_dag_topology(
        self,
        task_id: str,
        *,
        new_expected_fanout: int | None = None,
        added_children: int = 0,
        parent_node_id: str | None = None,
    ) -> Any:
        """Dynamically adjust DAG branching structure for recursive sub-agent trees."""
        return self.dag_tracker.update_dag_topology(
            task_id,
            new_expected_fanout=new_expected_fanout,
            added_children=added_children,
            parent_node_id=parent_node_id,
        )


def build_scheduler_for_policy(
    policy_kind: PolicyKind,
    backends: Mapping[str, InferenceBackend],
    settings: AIPSettings | None = None,
    clock: Clock | None = None,
    trace_sink: TraceSink | None = None,
    tenant_weights: dict[str, float] | None = None,
    fanout_cap_per_backend: int = 2,
    shared_state: SharedStateStore | None = None,
    discovery: Any | None = None,
    backend_factory: Callable[[BackendEndpoint], InferenceBackend] | None = None,
    discovery_interval_ms: float | None = None,
    control_plane_id: str | None = None,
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
            enable_pd_disaggregation=cfg.enable_pd_disaggregation,
            kv_transfer_base_ms=cfg.kv_transfer_base_ms,
            kv_transfer_ms_per_block=cfg.kv_transfer_ms_per_block,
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
            enable_tool_wait_offload_hint=cfg.enable_tool_wait_offload_hint,
            offload_tool_wait_threshold_ms=cfg.offload_tool_wait_threshold_ms,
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
            enable_pd_disaggregation=cfg.enable_pd_disaggregation,
            kv_transfer_base_ms=cfg.kv_transfer_base_ms,
            kv_transfer_ms_per_block=cfg.kv_transfer_ms_per_block,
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
        enable_gray_circuit_breaker=cfg.enable_gray_circuit_breaker,
        gray_failure_ttft_ratio=cfg.gray_failure_ttft_ratio,
        gray_breaker_cooldown_ms=cfg.gray_breaker_cooldown_ms,
        shared_state=shared_state,
        discovery=discovery,
        backend_factory=backend_factory,
        discovery_interval_ms=(
            discovery_interval_ms
            if discovery_interval_ms is not None
            else float(cfg.discovery_poll_interval_ms)
        ),
        control_plane_id=control_plane_id or (cfg.control_plane_id or None),
    )


__all__ = ["PilotSchedulerService", "Sequence", "build_scheduler_for_policy"]
