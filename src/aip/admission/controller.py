import asyncio
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from aip.clock import Clock, RealClock
from aip.config import AdmissionMode
from aip.graph.dag_tracker import DAGTracker
from aip.metrics import ADMISSION_WATERMARK_ALPHA, ADMISSIONS_TOTAL
from aip.models import (
    BackendHealth,
    BackendSnapshot,
    InferenceRequestMeta,
    RequestOutcome,
    TaskWorkingSet,
)
from aip.router.policies import ThunderAgentOriginRouter


@dataclass(slots=True)
class _PendingEntry:
    meta: InferenceRequestMeta
    working_set: TaskWorkingSet
    enqueue_ts_ms: float
    future: asyncio.Future[bool]
    counted_in_provisional: bool = False
    last_reason: str = "admitted"


class PassthroughAdmissionController:
    """No-op admission gate used for baseline strategies (RR / SQ / CacheAwareOnly)."""

    def __init__(self) -> None:
        self.last_reject_reason: str = "admission_rejected"

    async def admit_or_wait(
        self,
        meta: InferenceRequestMeta,
        working_set: TaskWorkingSet,
        snapshots: Sequence[BackendSnapshot],
    ) -> bool:
        alive = [s for s in snapshots if s.health != BackendHealth.UNHEALTHY]
        if not alive:
            self.last_reject_reason = "no_healthy_backend"
            ADMISSIONS_TOTAL.labels(
                tenant_id=meta.tenant_id, decision="reject", reason="no_healthy_backend"
            ).inc()
            return False
        if not meta.parent_node_ids and all(
            s.health == BackendHealth.DRAINING for s in alive
        ):
            self.last_reject_reason = "backends_draining"
            ADMISSIONS_TOTAL.labels(
                tenant_id=meta.tenant_id, decision="reject", reason="backends_draining"
            ).inc()
            return False
        ADMISSIONS_TOTAL.labels(
            tenant_id=meta.tenant_id, decision="admit", reason="passthrough"
        ).inc()
        return True

    def cancel_task(self, task_id: str) -> int:
        del task_id
        return 0

    def on_telemetry_update(self, snapshots: Sequence[BackendSnapshot]) -> None:
        return

    def on_task_released(self, snapshots: Sequence[BackendSnapshot]) -> None:
        return

    def on_request_dispatched(self, meta: InferenceRequestMeta, backend_id: str) -> None:
        return

    def on_request_finished(
        self,
        meta: InferenceRequestMeta,
        backend_id: str,
        outcome: RequestOutcome,
        is_terminal_node: bool = False,
    ) -> None:
        return


class TaskAwareAdmissionController:
    """Cardea-inspired task-level admission controller with AIMD KV watermark & tenant DRR.

    Key design insights:
    - Keep waiting tasks OUTSIDE the inference engine so they hold zero KV blocks.
    - Continuation turns of already-admitted tasks bypass the new-task gate so in-flight
      workflows finish rapidly and release retained KV working sets.
    - AIMD watermark dynamically tightens admission when preemptions or high KV pressure occur.
    - Multi-tenant fairness uses weighted deficit accounting during congestion.
    """

    def __init__(
        self,
        dag_tracker: DAGTracker,
        clock: Clock | None = None,
        mode: AdmissionMode = AdmissionMode.STRICT_SLO,
        alpha_init: float = 0.88,
        alpha_min: float = 0.68,
        alpha_max: float = 0.94,
        recovery_polls: int = 2,
        max_queue_size: int = 256,
        max_queue_wait_ms: float = 30_000.0,
        tenant_weights: dict[str, float] | None = None,
        enable_tool_wait_backfill: bool = True,
        slo_reject_grace_ratio: float = 1.08,
        tenant_cost_half_life_ms: float = 30_000.0,
        max_tenant_kv_share: float = 0.75,
        enable_tool_wait_offload_hint: bool = True,
        offload_tool_wait_threshold_ms: float = 1_500.0,
        remote_reserved_lookup: Callable[[], int] | None = None,
    ) -> None:
        self._dag_tracker = dag_tracker
        self._clock: Clock = clock or RealClock()
        self._mode = mode
        self._alpha = alpha_init
        self._alpha_min = alpha_min
        self._alpha_max = alpha_max
        self._recovery_polls = recovery_polls
        self._max_queue_size = max_queue_size
        self._max_queue_wait_ms = max_queue_wait_ms
        self._tenant_weights: dict[str, float] = tenant_weights or {}
        self._enable_tool_wait_backfill = enable_tool_wait_backfill
        self._slo_reject_grace_ratio = max(1.0, slo_reject_grace_ratio)
        self._tenant_cost_half_life_ms = max(100.0, tenant_cost_half_life_ms)
        self._max_tenant_kv_share = max(0.1, min(1.0, max_tenant_kv_share))
        self._enable_tool_wait_offload_hint = enable_tool_wait_offload_hint
        self._offload_tool_wait_threshold_ms = max(0.0, offload_tool_wait_threshold_ms)
        self._remote_reserved_lookup = remote_reserved_lookup
        self._remote_reserved_blocks = 0

        self._clean_polls = 0
        self._pending: list[_PendingEntry] = []
        self._provisional_blocks = 0
        self._tenant_consumed_cost: dict[str, float] = {}
        self._last_cost_decay_ts_ms: float = self._clock.now_ms()
        self._prev_preemption_totals: dict[str, int] = {}
        self._ewma_tpot_ms = 4.0
        self._ewma_prefill_ms = 60.0
        self.last_reject_reason: str = "admission_rejected"
        ADMISSION_WATERMARK_ALPHA.set(self._alpha)

    def set_remote_reserved_blocks(self, blocks: int) -> None:
        """Update cached KV block reservation count held by peer control planes."""
        self._remote_reserved_blocks = max(0, blocks)

    @property
    def watermark_alpha(self) -> float:
        return self._alpha

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def _min_remaining_exec_ms(
        self, meta: InferenceRequestMeta, working_set: TaskWorkingSet
    ) -> float:
        per_turn_ms = max(
            100.0,
            self._ewma_prefill_ms + meta.max_output_tokens * self._ewma_tpot_ms * 0.85,
        )
        return per_turn_ms * max(1, working_set.remaining_critical_turns)

    def _is_slo_infeasible(
        self, meta: InferenceRequestMeta, working_set: TaskWorkingSet, now_ms: float
    ) -> bool:
        if self._mode != AdmissionMode.STRICT_SLO or meta.task_deadline_ts_ms is None:
            return False
        span_ms = max(0.0, meta.task_deadline_ts_ms - meta.arrival_ts_ms)
        grace_ms = span_ms * (self._slo_reject_grace_ratio - 1.0)
        est_finish = now_ms + self._min_remaining_exec_ms(meta, working_set)
        return est_finish > (meta.task_deadline_ts_ms + grace_ms)

    def _is_backfill_eligible(
        self, meta: InferenceRequestMeta | None, working_set: TaskWorkingSet
    ) -> bool:
        if not self._enable_tool_wait_backfill or meta is None:
            return False
        if working_set.remaining_critical_turns > 2:
            return False
        window_ms = self._dag_tracker.get_tool_wait_backfill_window_ms()
        if window_ms < 400.0:
            return False
        return self._min_remaining_exec_ms(meta, working_set) <= 0.7 * window_ms

    def _tenant_exceeds_share_cap(
        self,
        meta: InferenceRequestMeta | None,
        working_set: TaskWorkingSet,
        total_capacity: int,
        phys_ratio: float,
    ) -> bool:
        if meta is None or self._max_tenant_kv_share >= 1.0 or total_capacity <= 0:
            return False
        prio_map = {"interactive": 3, "standard": 1, "batch": 0}
        my_weight = max(0.1, self._tenant_weights.get(meta.tenant_id, 1.0))
        my_prio = prio_map.get(meta.priority_class, 1)
        higher_prio_waiting = any(
            e.meta.tenant_id != meta.tenant_id
            and (
                prio_map.get(e.meta.priority_class, 1) > my_prio
                or max(0.1, self._tenant_weights.get(e.meta.tenant_id, 1.0)) > my_weight
            )
            for e in self._pending
        )
        contended_low_weight = (
            phys_ratio >= 0.60
            and my_weight <= 1.0
            and any(e.meta.tenant_id != meta.tenant_id for e in self._pending)
        )
        if not (higher_prio_waiting or contended_low_weight):
            return False
        tenant_provisional = sum(
            e.working_set.predicted_peak_blocks
            for e in self._pending
            if e.counted_in_provisional and e.meta.tenant_id == meta.tenant_id
        )
        tenant_used = (
            self._dag_tracker.get_tenant_inflight_blocks(meta.tenant_id) + tenant_provisional
        )
        return (
            tenant_used + working_set.predicted_peak_blocks
            > self._max_tenant_kv_share * total_capacity
        )

    def _can_admit_new_task(
        self,
        working_set: TaskWorkingSet,
        snapshots: Sequence[BackendSnapshot],
        meta: InferenceRequestMeta | None = None,
    ) -> bool:
        healthy = [
            s
            for s in snapshots
            if s.health not in (BackendHealth.UNHEALTHY, BackendHealth.DRAINING)
        ]
        if not healthy:
            return False

        remote_reserved = (
            max(0, int(self._remote_reserved_lookup()))
            if self._remote_reserved_lookup is not None
            else self._remote_reserved_blocks
        )
        total_capacity = sum(s.total_kv_blocks for s in healthy)
        budget = self._alpha * total_capacity
        inflight_predicted = (
            self._dag_tracker.get_inflight_predicted_blocks()
            + self._provisional_blocks
            + remote_reserved
        )
        observed_used = (
            sum(s.used_kv_blocks for s in healthy)
            + self._provisional_blocks
            + remote_reserved
        )
        total_waiting = sum(s.waiting_requests for s in healthy)
        phys_ratio = observed_used / total_capacity

        # When zero tasks are currently in flight, allow a single valid task up to raw capacity
        # so an oversized single task never starves permanently at the gate.
        if (
            self._dag_tracker.get_inflight_task_count() == 0
            and self._provisional_blocks == 0
            and remote_reserved == 0
            and working_set.predicted_peak_blocks <= total_capacity
        ):
            return True

        if self._tenant_exceeds_share_cap(meta, working_set, total_capacity, phys_ratio):
            return False

        effective_used = max(inflight_predicted, observed_used)
        if effective_used + working_set.predicted_peak_blocks <= budget:
            return total_waiting < len(healthy) * 8

        has_tool_wait_overlap = (
            (meta is not None and meta.expected_tool_wait_ms >= 400.0)
            or self._dag_tracker.get_tool_wait_backfill_window_ms() >= 300.0
        )

        is_compact_single = (
            meta is not None
            and working_set.remaining_critical_turns <= 1
            and meta.priority_class == "interactive"
            and working_set.predicted_peak_blocks <= max(32, int(0.06 * total_capacity))
        )
        if is_compact_single:
            fast_budget = min(0.95, max(self._alpha + 0.08, 0.93)) * total_capacity
            if (
                observed_used + working_set.predicted_peak_blocks <= fast_budget
                and total_waiting < len(healthy) * 6
            ):
                return True

        # Physical-waterline elastic admission: when physical KV on engines is uncrowded
        # (<72%) AND either the arriving planner enters a long tool wait (>=400ms) or
        # existing DAGs sit in tool waits (>=300ms), or engines sit below 60% KV with
        # near-empty replica waiting queues, admit the next wave safely under physical guard.
        if phys_ratio < 0.72 and total_waiting < len(healthy) * 4 and has_tool_wait_overlap:
            soft_budget = min(0.96, max(self._alpha + 0.12, 0.94)) * total_capacity
            phys_budget = max(budget, 0.88 * total_capacity)
            if (
                observed_used + working_set.predicted_peak_blocks <= phys_budget
                and inflight_predicted + working_set.predicted_peak_blocks <= soft_budget
            ):
                return True

        if (
            meta is not None
            and meta.expected_fanout > 2
            and phys_ratio < 0.60
            and total_waiting <= len(healthy)
        ):
            soft_budget = 0.96 * total_capacity
            phys_budget = 0.84 * total_capacity
            if (
                observed_used + working_set.predicted_peak_blocks <= phys_budget
                and inflight_predicted + working_set.predicted_peak_blocks <= soft_budget
            ):
                return True

        # Tool-Wait-Aware Short-Task Backfill + Pre-Tool Offload Hint:
        # While admitted DAGs sit idle in WAITING_TOOL, admit short tasks whose execution
        # completes cleanly before the earliest WAITING_TOOL wakeup using active running headroom.
        if self._is_backfill_eligible(meta, working_set):
            running_predicted = (
                self._dag_tracker.get_effective_inflight_blocks(for_short_backfill=True)
                + self._provisional_blocks
            )
            window_ms = self._dag_tracker.get_tool_wait_backfill_window_ms()
            offload_bonus = (
                0.02
                if (
                    self._enable_tool_wait_offload_hint
                    and window_ms >= self._offload_tool_wait_threshold_ms
                )
                else 0.0
            )
            backfill_budget = (
                min(0.97, max(self._alpha + 0.08, 0.94) + offload_bonus) * total_capacity
            )
            backfill_used = max(running_predicted, observed_used)
            if backfill_used + working_set.predicted_peak_blocks <= backfill_budget:
                return total_waiting < len(healthy) * 8

        return False

    def _decay_tenant_costs(self, now_ms: float) -> None:
        dt_ms = max(0.0, now_ms - self._last_cost_decay_ts_ms)
        if dt_ms <= 0.0:
            return
        decay = 0.5 ** (dt_ms / self._tenant_cost_half_life_ms)
        for tid in list(self._tenant_consumed_cost.keys()):
            val = self._tenant_consumed_cost[tid] * decay
            if val < 1e-3:
                del self._tenant_consumed_cost[tid]
            else:
                self._tenant_consumed_cost[tid] = val
        self._last_cost_decay_ts_ms = now_ms

    def _score_pending_entry(self, entry: _PendingEntry, now_ms: float) -> float:
        self._decay_tenant_costs(now_ms)
        meta = entry.meta
        ws = entry.working_set
        wait_ms = max(0.0, now_ms - entry.enqueue_ts_ms)

        # Urgency (Least-Slack-First)
        urgency = 0.0
        if meta.task_deadline_ts_ms is not None:
            slack = (meta.task_deadline_ts_ms - now_ms) - self._min_remaining_exec_ms(meta, ws)
            urgency = max(0.0, 5000.0 / max(50.0, slack))

        # Priority class weight
        class_bonus = {"interactive": 3.0, "standard": 1.0, "batch": 0.3}.get(
            meta.priority_class, 1.0
        )

        # Tenant DRR fairness: favor tenants whose weighted consumed cost is lower
        weight = max(0.1, self._tenant_weights.get(meta.tenant_id, 1.0))
        consumed = self._tenant_consumed_cost.get(meta.tenant_id, 0.0)
        fairness_score = weight * 1000.0 / (100.0 + consumed / weight)

        # FinishBias (smaller footprint gets slight tie-break) + tool-wait backfill bonus + aging
        size_bias = 500.0 / max(16, ws.predicted_peak_blocks)
        backfill_bonus = 200.0 if self._is_backfill_eligible(meta, ws) else 0.0
        aging = wait_ms / 500.0
        return class_bonus * 10.0 + fairness_score + urgency + size_bias + backfill_bonus + aging

    def _record_tenant_cost(self, tenant_id: str, blocks: int) -> None:
        self._decay_tenant_costs(self._clock.now_ms())
        self._tenant_consumed_cost[tenant_id] = (
            self._tenant_consumed_cost.get(tenant_id, 0.0) + float(blocks)
        )

    def invalidate_backend(self, backend_id: str) -> None:
        self._prev_preemption_totals.pop(backend_id, None)

    def cancel_task(self, task_id: str) -> int:
        """Abort any queued gate entries belonging to a cancelled task."""
        cancelled = 0
        kept: list[_PendingEntry] = []
        for entry in self._pending:
            if entry.meta.task_id == task_id:
                entry.last_reason = "task_cancelled"
                if not entry.future.done():
                    entry.future.set_result(False)
                    self._clock.bump()
                cancelled += 1
            else:
                kept.append(entry)
        self._pending = kept
        return cancelled

    async def admit_or_wait(
        self,
        meta: InferenceRequestMeta,
        working_set: TaskWorkingSet,
        snapshots: Sequence[BackendSnapshot],
    ) -> bool:
        alive = [s for s in snapshots if s.health != BackendHealth.UNHEALTHY]
        if not alive:
            self.last_reject_reason = "no_healthy_backend"
            ADMISSIONS_TOTAL.labels(
                tenant_id=meta.tenant_id, decision="reject", reason="no_healthy_backend"
            ).inc()
            return False

        # Continuation turns of already-admitted tasks always bypass the new-task gate
        if self._dag_tracker.is_task_admitted(meta.task_id):
            ADMISSIONS_TOTAL.labels(
                tenant_id=meta.tenant_id, decision="admit", reason="continuation"
            ).inc()
            return True

        accepting = [s for s in alive if s.health != BackendHealth.DRAINING]
        if not accepting:
            self.last_reject_reason = "backends_draining"
            ADMISSIONS_TOTAL.labels(
                tenant_id=meta.tenant_id, decision="reject", reason="backends_draining"
            ).inc()
            return False

        now_ms = self._clock.now_ms()
        if self._is_slo_infeasible(meta, working_set, now_ms):
            self.last_reject_reason = "slo_infeasible"
            ADMISSIONS_TOTAL.labels(
                tenant_id=meta.tenant_id, decision="reject", reason="slo_infeasible"
            ).inc()
            return False

        can_bypass_pending = not self._pending or (
            self._is_backfill_eligible(meta, working_set)
            and all((now_ms - e.enqueue_ts_ms) < 4000.0 for e in self._pending)
        )
        if can_bypass_pending and self._can_admit_new_task(
            working_set, snapshots, meta=meta
        ):
            self._record_tenant_cost(meta.tenant_id, working_set.predicted_peak_blocks)
            reason = (
                "backfill"
                if self._pending or self._is_backfill_eligible(meta, working_set)
                else "immediate"
            )
            ADMISSIONS_TOTAL.labels(
                tenant_id=meta.tenant_id, decision="admit", reason=reason
            ).inc()
            return True

        if len(self._pending) >= self._max_queue_size:
            self.last_reject_reason = "queue_full"
            ADMISSIONS_TOTAL.labels(
                tenant_id=meta.tenant_id, decision="reject", reason="queue_full"
            ).inc()
            return False

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[bool] = loop.create_future()
        entry = _PendingEntry(
            meta=meta,
            working_set=working_set,
            enqueue_ts_ms=now_ms,
            future=fut,
        )
        self._pending.append(entry)
        self._clock.bump()

        wait_budget_ms = self._max_queue_wait_ms
        if self._mode == AdmissionMode.STRICT_SLO and meta.task_deadline_ts_ms is not None:
            span_ms = max(0.0, meta.task_deadline_ts_ms - meta.arrival_ts_ms)
            grace_ms = span_ms * (self._slo_reject_grace_ratio - 1.0)
            slo_wait = (
                meta.task_deadline_ts_ms
                + grace_ms
                - now_ms
                - self._min_remaining_exec_ms(meta, working_set)
            )
            wait_budget_ms = min(wait_budget_ms, max(0.0, slo_wait))

        timeout_task: asyncio.Task[None] = asyncio.create_task(self._clock.sleep_ms(wait_budget_ms))
        waiters: set[asyncio.Future[Any]] = {fut, timeout_task}
        try:
            done, _ = await asyncio.wait(
                waiters,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if fut in done:
                admitted = fut.result()
                if admitted:
                    ADMISSIONS_TOTAL.labels(
                        tenant_id=meta.tenant_id, decision="admit", reason="queued"
                    ).inc()
                else:
                    self.last_reject_reason = entry.last_reason
                    ADMISSIONS_TOTAL.labels(
                        tenant_id=meta.tenant_id, decision="reject", reason=entry.last_reason
                    ).inc()
                return admitted

            # Timed out waiting at gate -> shed load
            if entry in self._pending:
                self._pending.remove(entry)
            if not fut.done():
                fut.cancel()
            self.last_reject_reason = "queue_timeout"
            ADMISSIONS_TOTAL.labels(
                tenant_id=meta.tenant_id, decision="reject", reason="queue_timeout"
            ).inc()
            return False
        finally:
            if entry.counted_in_provisional:
                self._provisional_blocks = max(
                    0, self._provisional_blocks - working_set.predicted_peak_blocks
                )
                entry.counted_in_provisional = False
            if not timeout_task.done():
                timeout_task.cancel()
            if entry in self._pending:
                self._pending.remove(entry)

    def try_drain_pending(self, snapshots: Sequence[BackendSnapshot]) -> None:
        """Promote queued tasks whenever capacity or watermark permits."""
        if not self._pending:
            return
        now_ms = self._clock.now_ms()

        # First shed infeasible or expired waiters
        still_waiting: list[_PendingEntry] = []
        for entry in self._pending:
            if entry.future.done():
                continue
            if self._is_slo_infeasible(entry.meta, entry.working_set, now_ms):
                entry.last_reason = "slo_infeasible"
                entry.future.set_result(False)
                self._clock.bump()
                continue
            if now_ms - entry.enqueue_ts_ms >= self._max_queue_wait_ms:
                entry.last_reason = "queue_timeout"
                entry.future.set_result(False)
                self._clock.bump()
                continue
            still_waiting.append(entry)
        self._pending = still_waiting

        # Sort descending by priority score; allow short tool-wait backfill tasks to skip
        # past an un-admittable head task provided the head has waited < 4000ms.
        ranked = sorted(
            self._pending,
            key=lambda e: self._score_pending_entry(e, now_ms),
            reverse=True,
        )
        remaining: list[_PendingEntry] = []
        top_blocked_waited_ms: float | None = None

        for candidate in ranked:
            if top_blocked_waited_ms is not None and top_blocked_waited_ms >= 4000.0:
                remaining.append(candidate)
                continue

            if not self._can_admit_new_task(
                candidate.working_set, snapshots, meta=candidate.meta
            ):
                if top_blocked_waited_ms is None:
                    top_blocked_waited_ms = max(0.0, now_ms - candidate.enqueue_ts_ms)
                remaining.append(candidate)
                continue

            if top_blocked_waited_ms is not None and not self._is_backfill_eligible(
                candidate.meta, candidate.working_set
            ):
                remaining.append(candidate)
                continue

            self._provisional_blocks += candidate.working_set.predicted_peak_blocks
            candidate.counted_in_provisional = True
            self._record_tenant_cost(
                candidate.meta.tenant_id, candidate.working_set.predicted_peak_blocks
            )
            if not candidate.future.done():
                candidate.future.set_result(True)
                self._clock.bump()

        self._pending = remaining

    def on_telemetry_update(self, snapshots: Sequence[BackendSnapshot]) -> None:
        """AIMD watermark feedback loop driven by backend preemption & KV pressure signals."""
        healthy = [s for s in snapshots if s.health != BackendHealth.UNHEALTHY]
        if not healthy:
            return

        healthy_tpots = [s.avg_tpot_ms for s in healthy if s.avg_tpot_ms > 0.0]
        if healthy_tpots:
            mean_snap_tpot = sum(healthy_tpots) / len(healthy_tpots)
            self._ewma_tpot_ms = 0.85 * self._ewma_tpot_ms + 0.15 * min(60.0, mean_snap_tpot)

        new_preemption = False
        for s in healthy:
            prev = self._prev_preemption_totals.get(s.backend_id, 0)
            if s.preemption_count_total > prev:
                new_preemption = True
            self._prev_preemption_totals[s.backend_id] = s.preemption_count_total

        pressure_hit = new_preemption or any(s.kv_usage_ratio > 0.94 for s in healthy)
        if pressure_hit:
            self._alpha = max(self._alpha_min, self._alpha * 0.92)
            self._clean_polls = 0
        else:
            avg_kv = sum(s.kv_usage_ratio for s in healthy) / len(healthy)
            if avg_kv < 0.84:
                self._clean_polls += 1
                if self._clean_polls >= self._recovery_polls:
                    step = 0.06 if avg_kv < 0.68 else (0.05 if avg_kv < 0.74 else 0.03)
                    self._alpha = min(self._alpha_max, self._alpha + step)
                    self._clean_polls = 0
            else:
                self._clean_polls = 0

        ADMISSION_WATERMARK_ALPHA.set(self._alpha)
        self.try_drain_pending(snapshots)

    def on_task_released(self, snapshots: Sequence[BackendSnapshot]) -> None:
        self.try_drain_pending(snapshots)

    def on_request_dispatched(self, meta: InferenceRequestMeta, backend_id: str) -> None:
        return

    def on_request_finished(
        self,
        meta: InferenceRequestMeta,
        backend_id: str,
        outcome: RequestOutcome,
        is_terminal_node: bool = False,
    ) -> None:
        del meta, backend_id, is_terminal_node
        if not outcome.success:
            return
        if outcome.tpot_ms > 0.0:
            self._ewma_tpot_ms = 0.8 * self._ewma_tpot_ms + 0.2 * min(60.0, outcome.tpot_ms)
        if outcome.ttft_ms > 0.0:
            self._ewma_prefill_ms = 0.85 * self._ewma_prefill_ms + 0.15 * min(
                500.0, outcome.ttft_ms
            )


@dataclass(slots=True)
class _ThunderSessionState:
    session_id: str
    pod_id: str
    status: str = "admitted"  # "admitted" | "paused"
    working_set_blocks: int = 0
    active_requests: int = 0
    last_active_ms: float = 0.0
    active_req_blocks: dict[str, int] = field(default_factory=dict)


@dataclass(slots=True)
class _ThunderPendingEntry:
    meta: InferenceRequestMeta
    pod_id: str
    needed_blocks: int
    tier: int  # 2 = paused, 1 = new
    enqueue_ts_ms: float
    future: asyncio.Future[bool]
    counted_in_provisional: bool = False


class ThunderAgentSessionController:
    """ faithful baseline modeling llm-d/llm-d-router#3076 (ThunderAgent).

    Implements session-level KV working-set gating per origin pod with
    priority tiers (admitted > paused > new), fixed idle grace period, and
    force-admit timeout fallback — without DAG fan-out prediction, barrier
    criticality, or tool-wait short-task backfill.
    """

    def __init__(
        self,
        clock: Clock | None = None,
        block_size: int = 16,
        usable_capacity_ratio: float = 0.92,
        idle_grace_ms: float = 30_000.0,
        force_admit_timeout_ms: float = 12_000.0,
        max_queue_size: int = 256,
        origin_router: ThunderAgentOriginRouter | None = None,
    ) -> None:
        self._clock: Clock = clock or RealClock()
        self._block_size = block_size
        self._usable_capacity_ratio = usable_capacity_ratio
        self._idle_grace_ms = idle_grace_ms
        self._force_admit_timeout_ms = force_admit_timeout_ms
        self._max_queue_size = max_queue_size
        self._origin_router = origin_router

        self._sessions: dict[str, _ThunderSessionState] = {}
        self._pending: list[_ThunderPendingEntry] = []
        self._provisional_by_pod: dict[str, int] = {}
        self._invalidated_pods: set[str] = set()
        self._last_snapshots: list[BackendSnapshot] = []

    def invalidate_backend(self, backend_id: str) -> None:
        """Clear sessions/waiters pinned to an UNHEALTHY pod so they re-home to healthy backups."""
        self._invalidated_pods.add(backend_id)
        self._provisional_by_pod.pop(backend_id, None)
        for sess in self._sessions.values():
            if sess.pod_id == backend_id:
                sess.pod_id = ""
                sess.status = "paused"
                sess.active_requests = 0
                sess.active_req_blocks.clear()
        for entry in self._pending:
            if entry.pod_id == backend_id:
                entry.pod_id = ""
                entry.counted_in_provisional = False
        healthy_backups = [
            s
            for s in self._last_snapshots
            if s.backend_id != backend_id and s.health != BackendHealth.UNHEALTHY
        ]
        if healthy_backups:
            self.try_drain_pending(healthy_backups)

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    def _tokens_to_blocks(self, tokens: int) -> int:
        return max(1, math.ceil(tokens / self._block_size))

    def _req_blocks(self, meta: InferenceRequestMeta) -> int:
        return self._tokens_to_blocks(meta.prompt_token_count + meta.max_output_tokens)

    def _resolve_pod_snapshot(
        self, session_id: str, snapshots: Sequence[BackendSnapshot]
    ) -> BackendSnapshot | None:
        alive = [s for s in snapshots if s.health != BackendHealth.UNHEALTHY]
        if not alive:
            return None
        by_id = {s.backend_id: s for s in alive}
        if self._origin_router is not None:
            try:
                pod_id = self._origin_router.peek_origin(session_id, alive)
            except RuntimeError:
                return None
            return by_id.get(pod_id)
        sess = self._sessions.get(session_id)
        if sess is not None and sess.pod_id in by_id:
            return by_id[sess.pod_id]
        accepting = [s for s in alive if s.health != BackendHealth.DRAINING]
        if not accepting:
            return None
        return min(
            accepting,
            key=lambda s: (s.kv_usage_ratio, s.running_requests + s.waiting_requests, s.backend_id),
        )

    def _pod_committed_blocks(
        self, pod: BackendSnapshot, exclude_session: str | None = None
    ) -> int:
        admitted_ledger = sum(
            s.working_set_blocks
            for s in self._sessions.values()
            if s.pod_id == pod.backend_id
            and s.status == "admitted"
            and s.session_id != exclude_session
        )
        provisional = self._provisional_by_pod.get(pod.backend_id, 0)
        return max(pod.used_kv_blocks, admitted_ledger) + provisional

    def _can_fit_on_pod(
        self,
        pod: BackendSnapshot,
        needed_blocks: int,
        session_id: str,
        now_ms: float,
    ) -> bool:
        usable_cap = int(self._usable_capacity_ratio * pod.total_kv_blocks)
        has_admitted = any(
            s.pod_id == pod.backend_id
            and s.status == "admitted"
            and s.session_id != session_id
            for s in self._sessions.values()
        )
        if (
            not has_admitted
            and self._provisional_by_pod.get(pod.backend_id, 0) == 0
            and needed_blocks <= pod.total_kv_blocks
        ):
            return True

        used = self._pod_committed_blocks(pod, exclude_session=session_id)
        if used + needed_blocks <= usable_cap:
            return True

        # Only sessions idle past fixed idle_grace_ms may be paused to reclaim room
        evictable = sorted(
            (
                s
                for s in self._sessions.values()
                if s.pod_id == pod.backend_id
                and s.status == "admitted"
                and s.active_requests == 0
                and s.session_id != session_id
                and (now_ms - s.last_active_ms) >= self._idle_grace_ms
            ),
            key=lambda s: s.last_active_ms,
        )
        for victim in evictable:
            victim.status = "paused"
            used = self._pod_committed_blocks(pod, exclude_session=session_id)
            if used + needed_blocks <= usable_cap:
                return True
        return False

    def _activate_session(
        self, session_id: str, pod_id: str, needed_blocks: int, now_ms: float
    ) -> None:
        sess = self._sessions.get(session_id)
        if sess is None:
            self._sessions[session_id] = _ThunderSessionState(
                session_id=session_id,
                pod_id=pod_id,
                status="admitted",
                working_set_blocks=needed_blocks,
                last_active_ms=now_ms,
            )
        else:
            sess.pod_id = pod_id
            sess.status = "admitted"
            sess.working_set_blocks = max(sess.working_set_blocks, needed_blocks)
            sess.last_active_ms = now_ms

    async def admit_or_wait(
        self,
        meta: InferenceRequestMeta,
        working_set: TaskWorkingSet,
        snapshots: Sequence[BackendSnapshot],
    ) -> bool:
        del working_set  # ThunderAgent gate operates purely at session ledger level
        self._last_snapshots = list(snapshots)
        for snap in snapshots:
            if snap.health == BackendHealth.UNHEALTHY:
                self._invalidated_pods.add(snap.backend_id)
            else:
                self._invalidated_pods.discard(snap.backend_id)
        now_ms = self._clock.now_ms()
        pod = self._resolve_pod_snapshot(meta.session_id, snapshots)
        if pod is None:
            ADMISSIONS_TOTAL.labels(
                tenant_id=meta.tenant_id, decision="reject", reason="no_healthy_backend"
            ).inc()
            return False

        needed_blocks = self._req_blocks(meta)
        sess = self._sessions.get(meta.session_id)

        # Tier 3: admitted continuation turns proceed directly on their origin pod
        if sess is not None and sess.status == "admitted":
            sess.pod_id = pod.backend_id
            sess.working_set_blocks = max(sess.working_set_blocks, needed_blocks)
            sess.last_active_ms = now_ms
            ADMISSIONS_TOTAL.labels(
                tenant_id=meta.tenant_id,
                decision="admit",
                reason="thunder_admitted_continuation",
            ).inc()
            return True

        tier = 2 if (sess is not None and sess.status == "paused") else 1
        same_pod_waiting = any(
            e.pod_id == pod.backend_id and e.tier >= tier for e in self._pending
        )
        if not same_pod_waiting and self._can_fit_on_pod(
            pod, needed_blocks, meta.session_id, now_ms
        ):
            self._activate_session(meta.session_id, pod.backend_id, needed_blocks, now_ms)
            ADMISSIONS_TOTAL.labels(
                tenant_id=meta.tenant_id, decision="admit", reason="thunder_immediate"
            ).inc()
            return True

        if len(self._pending) >= self._max_queue_size:
            ADMISSIONS_TOTAL.labels(
                tenant_id=meta.tenant_id, decision="reject", reason="queue_full"
            ).inc()
            return False

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[bool] = loop.create_future()
        entry = _ThunderPendingEntry(
            meta=meta,
            pod_id=pod.backend_id,
            needed_blocks=needed_blocks,
            tier=tier,
            enqueue_ts_ms=now_ms,
            future=fut,
        )
        self._pending.append(entry)
        self._clock.bump()

        timeout_task: asyncio.Task[None] = asyncio.create_task(
            self._clock.sleep_ms(self._force_admit_timeout_ms)
        )
        waiters: set[asyncio.Future[Any]] = {fut, timeout_task}
        try:
            done, _ = await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
            if fut in done:
                admitted = fut.result()
                reason = "thunder_queued" if admitted else "no_healthy_backend"
                ADMISSIONS_TOTAL.labels(
                    tenant_id=meta.tenant_id,
                    decision="admit" if admitted else "reject",
                    reason=reason,
                ).inc()
                return admitted

            # Force-admit after force_admit_timeout_ms to prevent permanent session starvation
            if entry in self._pending:
                self._pending.remove(entry)
            if not fut.done():
                fut.cancel()
            target_pod = (
                entry.pod_id
                if entry.pod_id and entry.pod_id not in self._invalidated_pods
                else ""
            )
            if not target_pod:
                resolved = self._resolve_pod_snapshot(meta.session_id, self._last_snapshots)
                if resolved is None:
                    ADMISSIONS_TOTAL.labels(
                        tenant_id=meta.tenant_id, decision="reject", reason="no_healthy_backend"
                    ).inc()
                    return False
                target_pod = resolved.backend_id
            self._activate_session(
                meta.session_id, target_pod, needed_blocks, self._clock.now_ms()
            )
            ADMISSIONS_TOTAL.labels(
                tenant_id=meta.tenant_id, decision="admit", reason="thunder_force_admit"
            ).inc()
            return True
        finally:
            if entry.counted_in_provisional:
                cur_prov = self._provisional_by_pod.get(entry.pod_id, 0)
                self._provisional_by_pod[entry.pod_id] = max(0, cur_prov - entry.needed_blocks)
                entry.counted_in_provisional = False
            if not timeout_task.done():
                timeout_task.cancel()
            if entry in self._pending:
                self._pending.remove(entry)

    def try_drain_pending(self, snapshots: Sequence[BackendSnapshot]) -> None:
        self._last_snapshots = list(snapshots)
        for snap in snapshots:
            if snap.health == BackendHealth.UNHEALTHY:
                self._invalidated_pods.add(snap.backend_id)
            else:
                self._invalidated_pods.discard(snap.backend_id)
        if not self._pending:
            return
        now_ms = self._clock.now_ms()
        pod_map = {
            s.backend_id: s for s in snapshots if s.health != BackendHealth.UNHEALTHY
        }
        if not pod_map:
            for entry in self._pending:
                if not entry.future.done():
                    entry.future.set_result(False)
                    self._clock.bump()
            self._pending.clear()
            return

        # Strict per-pod head-of-line order preserving paused (tier=2) > new (tier=1), FIFO ties
        ordered = sorted(
            (e for e in self._pending if not e.future.done()),
            key=lambda e: (-e.tier, e.enqueue_ts_ms),
        )
        blocked_pods: set[str] = set()
        remaining: list[_ThunderPendingEntry] = []

        for entry in ordered:
            pod = pod_map.get(entry.pod_id)
            if pod is None:
                resolved = self._resolve_pod_snapshot(entry.meta.session_id, snapshots)
                if resolved is None:
                    if not entry.future.done():
                        entry.future.set_result(False)
                        self._clock.bump()
                    continue
                entry.pod_id = resolved.backend_id
                pod = resolved

            if entry.pod_id in blocked_pods:
                remaining.append(entry)
                continue

            if self._can_fit_on_pod(pod, entry.needed_blocks, entry.meta.session_id, now_ms):
                self._activate_session(
                    entry.meta.session_id, entry.pod_id, entry.needed_blocks, now_ms
                )
                self._provisional_by_pod[entry.pod_id] = (
                    self._provisional_by_pod.get(entry.pod_id, 0) + entry.needed_blocks
                )
                entry.counted_in_provisional = True
                if not entry.future.done():
                    entry.future.set_result(True)
                    self._clock.bump()
            else:
                blocked_pods.add(entry.pod_id)
                remaining.append(entry)

        self._pending = remaining

    def on_telemetry_update(self, snapshots: Sequence[BackendSnapshot]) -> None:
        self.try_drain_pending(snapshots)

    def on_task_released(self, snapshots: Sequence[BackendSnapshot]) -> None:
        self.try_drain_pending(snapshots)

    def on_request_dispatched(self, meta: InferenceRequestMeta, backend_id: str) -> None:
        now_ms = self._clock.now_ms()
        req_blocks = self._req_blocks(meta)
        sess = self._sessions.get(meta.session_id)
        if sess is None:
            sess = _ThunderSessionState(
                session_id=meta.session_id,
                pod_id=backend_id,
                status="admitted",
                working_set_blocks=req_blocks,
                last_active_ms=now_ms,
            )
            self._sessions[meta.session_id] = sess
        sess.pod_id = backend_id
        sess.status = "admitted"
        sess.active_requests += 1
        sess.last_active_ms = now_ms
        sess.active_req_blocks[meta.request_id] = req_blocks
        sess.working_set_blocks = max(
            sess.working_set_blocks, sum(sess.active_req_blocks.values())
        )

    def on_request_finished(
        self,
        meta: InferenceRequestMeta,
        backend_id: str,
        outcome: RequestOutcome,
        is_terminal_node: bool = False,
    ) -> None:
        del backend_id
        sess = self._sessions.get(meta.session_id)
        if sess is None:
            return
        sess.active_requests = max(0, sess.active_requests - 1)
        sess.active_req_blocks.pop(meta.request_id, None)
        sess.last_active_ms = self._clock.now_ms()
        obs_blocks = self._tokens_to_blocks(outcome.prompt_tokens + outcome.output_tokens)
        if sess.active_requests == 0:
            if is_terminal_node:
                del self._sessions[meta.session_id]
            else:
                sess.working_set_blocks = obs_blocks
        else:
            sess.working_set_blocks = max(
                obs_blocks, sum(sess.active_req_blocks.values())
            )

    def cancel_task(self, task_id: str) -> int:
        """Abort queued and session entries for a cancelled task."""
        cancelled = 0
        kept: list[_ThunderPendingEntry] = []
        for entry in self._pending:
            if entry.meta.task_id == task_id or entry.meta.session_id == task_id:
                if not entry.future.done():
                    entry.future.set_result(False)
                    self._clock.bump()
                cancelled += 1
            else:
                kept.append(entry)
        self._pending = kept
        self._sessions.pop(task_id, None)
        return cancelled

