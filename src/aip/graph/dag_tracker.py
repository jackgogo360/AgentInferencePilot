from dataclasses import dataclass, field
from math import ceil

from aip.clock import Clock, RealClock
from aip.models import (
    InferenceRequestMeta,
    NodeRole,
    RequestOutcome,
    TaskStatus,
    TaskWorkingSet,
)


@dataclass(slots=True)
class _ActiveReqFootprint:
    backend_id: str | None
    total_blocks: int
    shared_prefix_blocks: int
    unique_delta_blocks: int


@dataclass(slots=True)
class _TaskState:
    task_id: str
    tenant_id: str
    session_id: str
    created_ts_ms: float
    last_active_ts_ms: float
    deadline_ts_ms: float | None = None
    admitted: bool = False
    status: TaskStatus = TaskStatus.PENDING_ADMISSION
    expected_fanout: int = 0
    active_requests: dict[str, _ActiveReqFootprint] = field(default_factory=dict)
    shared_base_blocks: int = 0
    retained_prefix_blocks: int = 0
    predicted_peak_blocks: int = 0
    remaining_critical_turns: int = 1
    seen_nodes: set[str] = field(default_factory=set)
    completed_nodes: set[str] = field(default_factory=set)
    last_backend_id: str | None = None
    expected_tool_ready_ts_ms: float | None = None
    last_expected_tool_wait_ms: float = 0.0
    completed_siblings: int = 0
    total_siblings: int = 0
    barrier_first_finish_ts_ms: float | None = None
    inflight_tool_hint_ms: dict[str, float] = field(default_factory=dict)


class DAGTracker:
    """Tracks multi-turn / multi-agent task DAGs and predicts shared-prefix KV working sets."""

    def __init__(
        self,
        block_size: int = 16,
        clock: Clock | None = None,
        idle_task_ttl_ms: float = 120_000.0,
    ) -> None:
        self._block_size = block_size
        self._clock: Clock = clock or RealClock()
        self._idle_task_ttl_ms = idle_task_ttl_ms
        self._tasks: dict[str, _TaskState] = {}

    def _tokens_to_blocks(self, tokens: int) -> int:
        return max(1, ceil(tokens / self._block_size))

    def _current_dedup_active_blocks(
        self, state: _TaskState, extra: _ActiveReqFootprint | None = None
    ) -> int:
        """Compute active KV blocks deduplicating shared prefix blocks per backend."""
        entries = list(state.active_requests.values())
        if extra is not None:
            entries.append(extra)
        if not entries:
            return 0

        # Group shared prefix blocks by backend (defaulting unassigned requests to 1 slot)
        per_backend_shared: dict[str, int] = {}
        total_delta = 0
        for item in entries:
            bid = item.backend_id or "__pending__"
            per_backend_shared[bid] = max(
                per_backend_shared.get(bid, 0), item.shared_prefix_blocks
            )
            total_delta += item.unique_delta_blocks
        return sum(per_backend_shared.values()) + total_delta

    def _estimate_peak_blocks(self, state: _TaskState, meta: InferenceRequestMeta) -> int:
        req_blocks = self._tokens_to_blocks(meta.prompt_token_count + meta.max_output_tokens)
        prompt_blocks = self._tokens_to_blocks(meta.prompt_token_count)
        base_shared = (
            state.shared_base_blocks
            if state.shared_base_blocks > 0
            else state.retained_prefix_blocks
        )
        shared_blocks = min(base_shared, prompt_blocks) if base_shared > 0 else 0
        delta_blocks = max(1, req_blocks - shared_blocks)
        extra = _ActiveReqFootprint(
            backend_id=state.last_backend_id,
            total_blocks=req_blocks,
            shared_prefix_blocks=shared_blocks,
            unique_delta_blocks=delta_blocks,
        )
        dedup_active = self._current_dedup_active_blocks(state, extra=extra)

        if meta.node_role == NodeRole.PLANNER:
            fanout = meta.expected_fanout if meta.expected_fanout > 0 else 2
            wave = _get_wave_state(self)
            wait_tag = "long" if meta.expected_tool_wait_ms >= 400.0 else "short"
            shape_key = (state.tenant_id, f"planner:{fanout}:{wait_tag}")
            calib = wave.shape_peak_ratio.get(shape_key, 1.0)
            wave.shape_key[meta.task_id] = shape_key
            if meta.expected_tool_wait_ms >= 400.0:
                cushion = min(fanout, 2) * max(8, int(req_blocks * 0.14))
                raw_est = int(req_blocks * 1.15) + cushion
            else:
                replica_factor = 1.32 if fanout > 2 else 1.0
                worker_delta = max(8, int(req_blocks * 0.16))
                raw_est = int(req_blocks * replica_factor) + min(fanout, 2) * worker_delta
            est = max(req_blocks, int(raw_est * calib))
            wave.initial_est.setdefault(meta.task_id, est)
            return est

        if meta.node_role == NodeRole.WORKER:
            # Stage-aware active working set keeping shared base + active delta headroom
            return max(dedup_active, base_shared + delta_blocks)

        # AGGREGATOR or SINGLE: only needs its own active/retained blocks (workers are done)
        return max(dedup_active, req_blocks)

    def _estimate_remaining_turns(self, meta: InferenceRequestMeta) -> int:
        if meta.node_role == NodeRole.PLANNER:
            return 3
        if meta.node_role == NodeRole.WORKER:
            return 2
        return 1

    def register_arrival(self, meta: InferenceRequestMeta) -> TaskWorkingSet:
        """Register an incoming request node and return updated TaskWorkingSet."""
        now_ms = self._clock.now_ms()
        state = self._tasks.get(meta.task_id)
        if state is None:
            state = _TaskState(
                task_id=meta.task_id,
                tenant_id=meta.tenant_id,
                session_id=meta.session_id,
                created_ts_ms=meta.arrival_ts_ms,
                last_active_ts_ms=now_ms,
                deadline_ts_ms=meta.task_deadline_ts_ms,
                expected_fanout=meta.expected_fanout,
            )
            self._tasks[meta.task_id] = state
        else:
            state.last_active_ts_ms = now_ms
            if meta.task_deadline_ts_ms is not None and state.deadline_ts_ms is None:
                state.deadline_ts_ms = meta.task_deadline_ts_ms
            if meta.expected_fanout > state.expected_fanout:
                state.expected_fanout = meta.expected_fanout

        # Task has active inference work now; clear prior idle tool-wait expiry hint
        state.expected_tool_ready_ts_ms = None
        state.last_expected_tool_wait_ms = 0.0
        tool_q_scale = 1.0 + 0.25 * min(8, meta.tool_queue_depth)
        state.inflight_tool_hint_ms[meta.request_id] = meta.expected_tool_wait_ms * tool_q_scale

        if meta.total_siblings > 0:
            state.total_siblings = max(state.total_siblings, meta.total_siblings)
        elif meta.expected_fanout > 0 and state.total_siblings == 0:
            state.total_siblings = meta.expected_fanout

        if meta.completed_siblings > 0:
            state.completed_siblings = max(state.completed_siblings, meta.completed_siblings)
        if meta.node_role == NodeRole.AGGREGATOR:
            state.barrier_first_finish_ts_ms = None
            state.completed_siblings = state.total_siblings

        state.seen_nodes.add(meta.node_id)
        prompt_blocks = self._tokens_to_blocks(meta.prompt_token_count)
        if state.shared_base_blocks == 0 or meta.node_role == NodeRole.PLANNER:
            state.shared_base_blocks = max(state.shared_base_blocks, prompt_blocks)
        if state.retained_prefix_blocks == 0:
            state.retained_prefix_blocks = prompt_blocks
        else:
            # Update only if prefix grows monotonically
            state.retained_prefix_blocks = max(state.retained_prefix_blocks, prompt_blocks)

        state.predicted_peak_blocks = self._estimate_peak_blocks(state, meta)
        state.remaining_critical_turns = self._estimate_remaining_turns(meta)

        return self._to_working_set(state)

    def get_working_set(self, task_id: str) -> TaskWorkingSet | None:
        state = self._tasks.get(task_id)
        return self._to_working_set(state) if state is not None else None

    def is_task_admitted(self, task_id: str) -> bool:
        state = self._tasks.get(task_id)
        return bool(state is not None and state.admitted)

    def mark_admitted(
        self,
        task_id: str,
        request_id: str,
        backend_id: str,
        reserved_blocks: int,
    ) -> None:
        state = self._tasks.get(task_id)
        if state is None:
            return
        state.admitted = True
        state.status = TaskStatus.RUNNING_LLM
        state.last_active_ts_ms = self._clock.now_ms()
        state.last_backend_id = backend_id

        base_shared = (
            state.shared_base_blocks
            if state.shared_base_blocks > 0
            else state.retained_prefix_blocks
        )
        shared = min(base_shared, reserved_blocks)
        delta = max(1, reserved_blocks - shared)
        state.active_requests[request_id] = _ActiveReqFootprint(
            backend_id=backend_id,
            total_blocks=reserved_blocks,
            shared_prefix_blocks=shared,
            unique_delta_blocks=delta,
        )
        dedup_now = self._current_dedup_active_blocks(state)
        wave = _get_wave_state(self)
        wave.peak_observed[task_id] = max(
            wave.peak_observed.get(task_id, 0),
            dedup_now,
            state.retained_prefix_blocks,
        )

    def mark_rejected(self, task_id: str) -> None:
        state = self._tasks.get(task_id)
        if state is None:
            return
        if not state.admitted:
            state.status = TaskStatus.REJECTED

    def mark_request_finished(
        self,
        task_id: str,
        node_id: str,
        request_id: str,
        outcome: RequestOutcome,
        is_terminal_node: bool = False,
        next_tool_wait_ms: float | None = None,
    ) -> None:
        state = self._tasks.get(task_id)
        if state is None:
            return
        now_ms = self._clock.now_ms()
        state.last_active_ts_ms = now_ms
        state.active_requests.pop(request_id, None)
        state.completed_nodes.add(node_id)
        hint_wait_ms = state.inflight_tool_hint_ms.pop(request_id, 0.0)
        tool_wait = next_tool_wait_ms if next_tool_wait_ms is not None else hint_wait_ms

        total_blocks = self._tokens_to_blocks(outcome.prompt_tokens + outcome.output_tokens)
        state.retained_prefix_blocks = max(state.retained_prefix_blocks, total_blocks)
        wave = _get_wave_state(self)
        wave.peak_observed[task_id] = max(
            wave.peak_observed.get(task_id, 0),
            total_blocks,
            self._current_dedup_active_blocks(state),
        )

        if not outcome.success and not state.active_requests:
            state.status = TaskStatus.FAILED
            state.predicted_peak_blocks = 0
            state.expected_tool_ready_ts_ms = None
        elif is_terminal_node and not state.active_requests:
            state.status = TaskStatus.COMPLETED
            state.predicted_peak_blocks = 0
            state.expected_tool_ready_ts_ms = None
        elif not state.active_requests:
            state.status = TaskStatus.WAITING_TOOL
            # During tool wait, retain only the shared prefix footprint
            state.predicted_peak_blocks = min(
                state.predicted_peak_blocks, state.retained_prefix_blocks
            )
            if tool_wait > 0.0:
                state.last_expected_tool_wait_ms = tool_wait
                state.expected_tool_ready_ts_ms = now_ms + tool_wait
            else:
                state.expected_tool_ready_ts_ms = None
        else:
            if state.total_siblings > 0:
                state.completed_siblings = max(
                    state.completed_siblings,
                    min(state.total_siblings, state.completed_siblings + 1),
                )
            if state.barrier_first_finish_ts_ms is None:
                state.barrier_first_finish_ts_ms = now_ms

    def complete_task(self, task_id: str, success: bool = True) -> None:
        """Explicitly close a task lifecycle and update online wave calibration."""
        state = self._tasks.get(task_id)
        wave = _get_wave_state(self)
        peak_obs = wave.peak_observed.pop(task_id, 0)
        init_est = wave.initial_est.pop(task_id, 0)
        s_key = wave.shape_key.pop(task_id, None)
        if success and peak_obs > 0 and init_est > 0 and s_key is not None:
            ratio = max(0.92, min(1.30, peak_obs / max(1, init_est)))
            prev = wave.shape_peak_ratio.get(s_key, 1.0)
            wave.shape_peak_ratio[s_key] = 0.75 * prev + 0.25 * ratio
        if state is None:
            return
        state.active_requests.clear()
        state.inflight_tool_hint_ms.clear()
        state.expected_tool_ready_ts_ms = None
        state.predicted_peak_blocks = 0
        state.status = TaskStatus.COMPLETED if success else TaskStatus.FAILED

    def cancel_task(self, task_id: str, reason: str = "cancelled") -> list[str]:
        """Cancel an active or waiting DAG task and return aborted request IDs."""
        del reason
        wave = _get_wave_state(self)
        wave.peak_observed.pop(task_id, None)
        wave.initial_est.pop(task_id, None)
        wave.shape_key.pop(task_id, None)
        state = self._tasks.get(task_id)
        if state is None:
            return []
        aborted_reqs = list(state.active_requests.keys())
        state.active_requests.clear()
        state.inflight_tool_hint_ms.clear()
        state.expected_tool_ready_ts_ms = None
        state.predicted_peak_blocks = 0
        state.status = TaskStatus.CANCELLED
        return aborted_reqs

    def update_inflight_decode_blocks(
        self,
        task_id: str,
        request_id: str,
        current_total_tokens: int,
    ) -> None:
        """Stream live decode token growth into active KV reservation estimates."""
        state = self._tasks.get(task_id)
        if state is None:
            return
        fp = state.active_requests.get(request_id)
        if fp is None:
            return
        cur_blocks = self._tokens_to_blocks(current_total_tokens)
        if cur_blocks > fp.total_blocks:
            fp.total_blocks = cur_blocks
            fp.unique_delta_blocks = max(1, cur_blocks - fp.shared_prefix_blocks)
            dedup_now = self._current_dedup_active_blocks(state)
            state.predicted_peak_blocks = max(state.predicted_peak_blocks, dedup_now)
            wave = _get_wave_state(self)
            wave.peak_observed[task_id] = max(wave.peak_observed.get(task_id, 0), dedup_now)

    def update_dag_topology(
        self,
        task_id: str,
        *,
        new_expected_fanout: int | None = None,
        added_children: int = 0,
        parent_node_id: str | None = None,
    ) -> TaskWorkingSet | None:
        """Dynamically mutate DAG branching fanout/siblings for recursive sub-agent discovery."""
        del parent_node_id
        state = self._tasks.get(task_id)
        if state is None:
            return None
        if new_expected_fanout is not None:
            state.expected_fanout = max(0, new_expected_fanout)
            state.total_siblings = max(state.total_siblings, state.expected_fanout)
        if added_children > 0:
            state.expected_fanout += added_children
            state.total_siblings += added_children
        if state.expected_fanout > 0:
            state.remaining_critical_turns = max(state.remaining_critical_turns, 2)
        base = max(state.shared_base_blocks, state.retained_prefix_blocks)
        wave_width = min(max(1, state.expected_fanout), 2)
        worker_delta = max(6, int(base * 0.12))
        dedup_now = self._current_dedup_active_blocks(state)
        state.predicted_peak_blocks = max(dedup_now, base + wave_width * worker_delta)
        return self._to_working_set(state)

    def get_barrier_wait_ms(self, task_id: str) -> float:
        """Elapsed time since the first parallel branch in task finished its work."""
        state = self._tasks.get(task_id)
        if state is None or state.barrier_first_finish_ts_ms is None:
            return 0.0
        return max(0.0, self._clock.now_ms() - state.barrier_first_finish_ts_ms)

    def get_tool_wait_backfill_window_ms(self) -> float:
        """Minimum remaining external tool-wait window across WAITING_TOOL tasks."""
        self._evict_expired()
        now_ms = self._clock.now_ms()
        windows = [
            max(0.0, s.expected_tool_ready_ts_ms - now_ms)
            for s in self._tasks.values()
            if s.admitted
            and s.status == TaskStatus.WAITING_TOOL
            and not s.active_requests
            and s.expected_tool_ready_ts_ms is not None
        ]
        if not windows:
            return 0.0
        return min(windows)

    def get_effective_inflight_blocks(self, for_short_backfill: bool = False) -> int:
        """Predicted KV blocks across in-flight tasks, discounting idle long tool-waiters."""
        self._evict_expired()
        now_ms = self._clock.now_ms()
        total = 0.0
        for s in self._tasks.values():
            if not s.admitted:
                continue
            if s.status in (TaskStatus.RUNNING_LLM, TaskStatus.READY):
                total += float(s.predicted_peak_blocks)
            elif s.status == TaskStatus.WAITING_TOOL and not for_short_backfill:
                rem_ms = (
                    max(0.0, s.expected_tool_ready_ts_ms - now_ms)
                    if s.expected_tool_ready_ts_ms is not None
                    else 0.0
                )
                if rem_ms <= 300.0:
                    weight = 1.0
                else:
                    decay_frac = min(1.0, (rem_ms - 300.0) / 1200.0)
                    weight = max(0.15, 1.0 - 0.85 * decay_frac)
                total += weight * s.predicted_peak_blocks
        return int(total)

    def get_inflight_predicted_blocks(self) -> int:
        """Total predicted KV working-set blocks across all admitted active/waiting tasks."""
        return self.get_effective_inflight_blocks(for_short_backfill=False)

    def get_tenant_inflight_blocks(self, tenant_id: str) -> int:
        """Predicted KV blocks currently held by admitted active/waiting tasks of one tenant."""
        self._evict_expired()
        return sum(
            s.predicted_peak_blocks
            for s in self._tasks.values()
            if s.admitted
            and s.tenant_id == tenant_id
            and s.status in (TaskStatus.RUNNING_LLM, TaskStatus.WAITING_TOOL, TaskStatus.READY)
        )

    def get_inflight_task_count(self, tenant_id: str | None = None) -> int:
        self._evict_expired()
        return sum(
            1
            for s in self._tasks.values()
            if s.admitted
            and s.status in (TaskStatus.RUNNING_LLM, TaskStatus.WAITING_TOOL, TaskStatus.READY)
            and (tenant_id is None or s.tenant_id == tenant_id)
        )

    def _evict_expired(self) -> None:
        now_ms = self._clock.now_ms()
        expired = [
            tid
            for tid, s in self._tasks.items()
            if (
                s.status
                in (
                    TaskStatus.COMPLETED,
                    TaskStatus.REJECTED,
                    TaskStatus.FAILED,
                    TaskStatus.CANCELLED,
                )
                and (now_ms - s.last_active_ts_ms > self._idle_task_ttl_ms)
            )
            or (
                s.status == TaskStatus.WAITING_TOOL
                and not s.active_requests
                and (now_ms - s.last_active_ts_ms > self._idle_task_ttl_ms)
            )
        ]
        for tid in expired:
            del self._tasks[tid]

    def _to_working_set(self, state: _TaskState) -> TaskWorkingSet:
        barrier_pressure = (
            state.completed_siblings / state.total_siblings
            if state.total_siblings > 0
            else 0.0
        )
        offload_eligible = (
            state.status == TaskStatus.WAITING_TOOL
            and state.expected_tool_ready_ts_ms is not None
            and (state.expected_tool_ready_ts_ms - self._clock.now_ms()) >= 1_500.0
        )
        return TaskWorkingSet(
            task_id=state.task_id,
            tenant_id=state.tenant_id,
            status=state.status,
            admitted=state.admitted,
            active_kv_blocks=self._current_dedup_active_blocks(state),
            retained_prefix_blocks=state.retained_prefix_blocks,
            predicted_peak_blocks=state.predicted_peak_blocks,
            remaining_critical_turns=state.remaining_critical_turns,
            expected_tool_ready_ts_ms=state.expected_tool_ready_ts_ms,
            offload_eligible=offload_eligible,
            completed_siblings=state.completed_siblings,
            total_siblings=state.total_siblings,
            barrier_pressure=barrier_pressure,
        )


class _WaveState:
    __slots__ = ("shape_peak_ratio", "peak_observed", "initial_est", "shape_key")

    def __init__(self) -> None:
        self.shape_peak_ratio: dict[tuple[str, str], float] = {}
        self.peak_observed: dict[str, int] = {}
        self.initial_est: dict[str, int] = {}
        self.shape_key: dict[str, tuple[str, str]] = {}


def _get_wave_state(tracker: DAGTracker) -> _WaveState:
    st = getattr(tracker, "_wave_ext_state", None)
    if isinstance(st, _WaveState):
        return st
    new_st = _WaveState()
    tracker._wave_ext_state = new_st  # type: ignore[attr-defined]
    return new_st
