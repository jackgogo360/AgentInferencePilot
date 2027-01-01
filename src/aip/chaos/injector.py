from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from aip.clock import Clock, RealClock
from aip.interfaces import BackendCompletion, BackendRequest, InferenceBackend, StreamChunk
from aip.models import BackendHealth, BackendSnapshot


@dataclass(slots=True)
class ChaosSchedule:
    """Declarative fault injection schedule for an inference backend."""

    down_windows_ms: list[tuple[float, float]] = field(default_factory=list)
    extra_ttft_ms: float = 0.0
    chunk_jitter_ms: float = 0.0
    extra_kv_blocks: int = 0
    extra_preemptions_per_poll: int = 0
    fail_mid_stream: bool = False


class FaultInjectingBackend:
    """InferenceBackend wrapper injecting reproducible outages, latency jitter, & KV pressure."""

    def __init__(
        self,
        inner: InferenceBackend,
        schedule: ChaosSchedule,
        clock: Clock | None = None,
    ) -> None:
        self._inner = inner
        self.backend_id = inner.backend_id
        self._schedule = schedule
        self._clock: Clock = clock or RealClock()
        self._synthetic_preemptions = 0

    def is_down(self, now_ms: float | None = None) -> bool:
        ts = self._clock.now_ms() if now_ms is None else now_ms
        return any(start <= ts < end for start, end in self._schedule.down_windows_ms)

    async def generate_stream(self, req: BackendRequest) -> AsyncIterator[StreamChunk]:
        if self.is_down():
            raise RuntimeError(f"Backend {self.backend_id} is unavailable (chaos down window)")
        if self._schedule.extra_ttft_ms > 0.0:
            await self._clock.sleep_ms(self._schedule.extra_ttft_ms)
            if self.is_down():
                raise RuntimeError(
                    f"Backend {self.backend_id} went unavailable during prefill delay"
                )
        first = True
        async for chunk in self._inner.generate_stream(req):
            if self._schedule.fail_mid_stream and self.is_down():
                raise RuntimeError(
                    f"Backend {self.backend_id} failed mid-stream during chaos window"
                )
            if not first and self._schedule.chunk_jitter_ms > 0.0:
                await self._clock.sleep_ms(self._schedule.chunk_jitter_ms)
            first = False
            yield chunk

    async def complete(self, req: BackendRequest) -> BackendCompletion:
        if self.is_down():
            raise RuntimeError(f"Backend {self.backend_id} is unavailable (chaos down window)")
        if self._schedule.extra_ttft_ms > 0.0:
            await self._clock.sleep_ms(self._schedule.extra_ttft_ms)
            if self.is_down():
                raise RuntimeError(
                    f"Backend {self.backend_id} went unavailable during completion"
                )
        return await self._inner.complete(req)

    async def get_snapshot(self) -> BackendSnapshot:
        inner_snap = await self._inner.get_snapshot()
        if self.is_down():
            return inner_snap.model_copy(
                update={
                    "health": BackendHealth.UNHEALTHY,
                    "running_requests": 0,
                    "waiting_requests": 0,
                }
            )
        if (
            self._schedule.extra_kv_blocks > 0
            or self._schedule.extra_preemptions_per_poll > 0
        ):
            self._synthetic_preemptions += max(0, self._schedule.extra_preemptions_per_poll)
            used = min(
                inner_snap.total_kv_blocks,
                inner_snap.used_kv_blocks + max(0, self._schedule.extra_kv_blocks),
            )
            return inner_snap.model_copy(
                update={
                    "used_kv_blocks": used,
                    "preemption_count_total": (
                        inner_snap.preemption_count_total + self._synthetic_preemptions
                    ),
                }
            )
        return inner_snap

    async def health_check(self) -> bool:
        if self.is_down():
            return False
        return await self._inner.health_check()

    def set_health(self, health: BackendHealth) -> None:
        set_fn = getattr(self._inner, "set_health", None)
        if callable(set_fn):
            set_fn(health)

    def drain_kv_events(self) -> list[object]:
        drain_fn = getattr(self._inner, "drain_kv_events", None)
        if callable(drain_fn):
            return list(drain_fn())
        return []

    async def close(self) -> None:
        close_fn = getattr(self._inner, "close", None)
        if callable(close_fn):
            res = close_fn()
            if hasattr(res, "__await__"):
                await res
