import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from aip.clock import Clock, RealClock
from aip.models import (
    BackendHealth,
    BackendSnapshot,
    InferenceRequestMeta,
    NodeRole,
    TaskWorkingSet,
)

if TYPE_CHECKING:
    from aip.graph.dag_tracker import DAGTracker


class BackendUnavailableError(RuntimeError):
    """Raised when a backend becomes UNHEALTHY while queued or before dispatch."""

    def __init__(self, backend_id: str) -> None:
        super().__init__(f"Backend {backend_id!r} became unhealthy")
        self.backend_id = backend_id


@dataclass(slots=True)
class _DispatchWaiter:
    meta: InferenceRequestMeta
    working_set: TaskWorkingSet | None
    enqueue_ts_ms: float
    future: asyncio.Future[None]
    backend_id: str


class BackendDispatchGate:
    """Per-backend priority micro-dispatch queue for DAG critical-path scheduling.

    Limits concurrent in-flight requests per backend (dynamically scaled by KV load)
    so that during contention, critical AGGREGATOR nodes and barrier-blocking
    straggler WORKER nodes jump ahead of new PLANNER arrivals, while overly long
    waits can re-route onto idle healthy replicas.
    """

    def __init__(
        self,
        max_inflight_per_backend: int = 8,
        clock: Clock | None = None,
        unlimited: bool = False,
        dag_tracker: "DAGTracker | None" = None,
        reroute_wait_ms: float = 350.0,
    ) -> None:
        self._max_inflight = max(1, max_inflight_per_backend)
        self._clock: Clock = clock or RealClock()
        self._unlimited = unlimited
        self._dag_tracker = dag_tracker
        self._reroute_wait_ms = max(0.0, reroute_wait_ms)
        self._inflight: dict[str, int] = {}
        self._queues: dict[str, list[_DispatchWaiter]] = {}
        self._kv_ratios: dict[str, float] = {}
        self._unhealthy_backends: set[str] = set()

    @property
    def unlimited(self) -> bool:
        return self._unlimited

    def inflight_count(self, backend_id: str) -> int:
        return self._inflight.get(backend_id, 0)

    def queued_count(self, backend_id: str | None = None) -> int:
        if backend_id is not None:
            return len(self._queues.get(backend_id, ()))
        return sum(len(q) for q in self._queues.values())

    def effective_limit(self, backend_id: str) -> int:
        if backend_id not in self._kv_ratios:
            return self._max_inflight
        kv = self._kv_ratios[backend_id]
        if kv >= 0.82:
            return max(4, self._max_inflight - 3)
        return self._max_inflight

    def invalidate_backend(self, backend_id: str) -> int:
        """Wake all queued waiters for an UNHEALTHY backend so requests fail over immediately."""
        self._unhealthy_backends.add(backend_id)
        self._inflight[backend_id] = 0
        waiters = self._queues.pop(backend_id, [])
        woken = 0
        for waiter in waiters:
            if not waiter.future.done():
                waiter.future.set_exception(BackendUnavailableError(backend_id))
                self._clock.bump()
                woken += 1
        return woken

    def cancel_task(self, task_id: str) -> int:
        """Cancel all queued waiters belonging to a cancelled task."""
        cancelled = 0
        for backend_id in list(self._queues.keys()):
            q = self._queues[backend_id]
            kept: list[_DispatchWaiter] = []
            for waiter in q:
                if waiter.meta.task_id == task_id:
                    if not waiter.future.done():
                        waiter.future.set_exception(BackendUnavailableError(backend_id))
                        self._clock.bump()
                    cancelled += 1
                else:
                    kept.append(waiter)
            self._queues[backend_id] = kept
        return cancelled

    def on_snapshots(self, snapshots: Sequence[BackendSnapshot]) -> None:
        """Update per-backend KV ratios, invalidate dead backends, and drain ready queues."""
        for snap in snapshots:
            self._kv_ratios[snap.backend_id] = snap.kv_usage_ratio
            if snap.health == BackendHealth.UNHEALTHY:
                self.invalidate_backend(snap.backend_id)
            else:
                self._unhealthy_backends.discard(snap.backend_id)
        if self._unlimited:
            return
        for backend_id in list(self._queues.keys()):
            if backend_id not in self._unhealthy_backends:
                self._drain_queue(backend_id)

    def score_waiter(self, waiter: _DispatchWaiter, now_ms: float) -> float:
        meta = waiter.meta
        ws = (
            self._dag_tracker.get_working_set(meta.task_id)
            if self._dag_tracker is not None
            else waiter.working_set
        ) or waiter.working_set

        meta_bp = (
            meta.completed_siblings / meta.total_siblings
            if meta.total_siblings > 0
            else 0.0
        )
        ws_bp = ws.barrier_pressure if ws is not None else 0.0
        barrier_pressure = max(meta_bp, ws_bp)
        live_barrier_wait = (
            self._dag_tracker.get_barrier_wait_ms(meta.task_id)
            if self._dag_tracker is not None
            else 0.0
        )
        barrier_wait_ms = max(meta.barrier_wait_ms, live_barrier_wait)

        if meta.node_role == NodeRole.AGGREGATOR:
            role_score = 150.0
        elif meta.node_role == NodeRole.WORKER:
            role_score = (
                15.0
                + 95.0 * barrier_pressure
                + min(60.0, barrier_wait_ms / 40.0)
            )
        elif meta.node_role == NodeRole.SINGLE:
            role_score = 20.0
        else:
            role_score = 0.0

        slack_score = 0.0
        if meta.task_deadline_ts_ms is not None:
            per_turn_ms = max(100.0, meta.max_output_tokens * 4.0)
            turns = ws.remaining_critical_turns if ws is not None else 1
            rem_ms = per_turn_ms * max(1, turns)
            slack = (meta.task_deadline_ts_ms - now_ms) - rem_ms
            slack_score = min(80.0, 4000.0 / max(50.0, slack))

        class_bonus = {"interactive": 20.0, "standard": 5.0, "batch": 0.0}.get(
            meta.priority_class, 5.0
        )
        wait_ms = max(0.0, now_ms - waiter.enqueue_ts_ms)
        aging = wait_ms / 80.0
        return role_score + slack_score + class_bonus + aging

    async def acquire(
        self,
        backend_id: str,
        meta: InferenceRequestMeta,
        working_set: TaskWorkingSet | None = None,
        allow_reroute: bool = False,
    ) -> bool:
        """Acquire a backend dispatch slot. Returns False if reroute timeout expired."""
        if backend_id in self._unhealthy_backends:
            raise BackendUnavailableError(backend_id)
        if self._unlimited:
            self._inflight[backend_id] = self._inflight.get(backend_id, 0) + 1
            return True

        cur = self._inflight.get(backend_id, 0)
        q = self._queues.setdefault(backend_id, [])
        limit = self.effective_limit(backend_id)
        if not q and cur < limit:
            self._inflight[backend_id] = cur + 1
            return True

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        waiter = _DispatchWaiter(
            meta=meta,
            working_set=working_set,
            enqueue_ts_ms=self._clock.now_ms(),
            future=fut,
            backend_id=backend_id,
        )
        q.append(waiter)
        self._clock.bump()

        if allow_reroute and self._reroute_wait_ms > 0.0:
            timeout_task: asyncio.Task[None] = asyncio.create_task(
                self._clock.sleep_ms(self._reroute_wait_ms)
            )
            waiters: set[asyncio.Future[Any]] = {fut, timeout_task}
            try:
                done, _ = await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
                if fut in done:
                    await fut
                    return True
                if waiter in q:
                    q.remove(waiter)
                if fut.done() and not fut.cancelled():
                    await fut
                    return True
                if not fut.done():
                    fut.cancel()
                return False
            except BaseException:
                if waiter in q:
                    q.remove(waiter)
                if fut.done() and not fut.cancelled() and fut.exception() is None:
                    self.release(backend_id)
                elif not fut.done():
                    fut.cancel()
                raise
            finally:
                if not timeout_task.done():
                    timeout_task.cancel()

        try:
            await fut
            return True
        except BaseException:
            if waiter in q:
                q.remove(waiter)
            if fut.done() and not fut.cancelled() and fut.exception() is None:
                self.release(backend_id)
            elif not fut.done():
                fut.cancel()
            raise

    def _drain_queue(self, backend_id: str) -> None:
        q = self._queues.get(backend_id)
        if not q:
            return
        limit = self.effective_limit(backend_id)
        now_ms = self._clock.now_ms()
        q[:] = [w for w in q if not w.future.done()]
        while q and self._inflight.get(backend_id, 0) < limit:
            best_idx = max(
                range(len(q)),
                key=lambda i: self.score_waiter(q[i], now_ms),
            )
            winner = q.pop(best_idx)
            if winner.future.done():
                continue
            self._inflight[backend_id] = self._inflight.get(backend_id, 0) + 1
            winner.future.set_result(None)
            self._clock.bump()

    def release(self, backend_id: str) -> None:
        cur = self._inflight.get(backend_id, 0)
        self._inflight[backend_id] = max(0, cur - 1)
        if self._unlimited:
            return
        self._drain_queue(backend_id)
