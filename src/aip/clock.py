import asyncio
import heapq
import time
from collections.abc import Coroutine
from typing import Any, Protocol, TypeVar

T = TypeVar("T")


class Clock(Protocol):
    """Time source abstraction enabling real-time serving and deterministic DES replay."""

    def now_ms(self) -> float:
        """Return current clock timestamp in milliseconds."""
        ...

    async def sleep_ms(self, delay_ms: float) -> None:
        """Suspend coroutine for `delay_ms` milliseconds."""
        ...

    def bump(self) -> None:
        """Signal state activity to the clock (no-op for wall-clock)."""
        ...


class RealClock:
    """Wall-clock implementation backed by `time.monotonic` and `asyncio.sleep`."""

    def __init__(self) -> None:
        self._origin = time.monotonic()

    def now_ms(self) -> float:
        return (time.monotonic() - self._origin) * 1000.0

    async def sleep_ms(self, delay_ms: float) -> None:
        if delay_ms <= 0.0:
            await asyncio.sleep(0)
            return
        await asyncio.sleep(delay_ms / 1000.0)

    def bump(self) -> None:
        return


class VirtualClock:
    """Deterministic discrete-event virtual clock for accelerated simulation runs."""

    def __init__(self, start_ms: float = 0.0) -> None:
        self._now_ms: float = start_ms
        self._seq: int = 0
        self._activity: int = 0
        self._timers: list[tuple[float, int, asyncio.Future[None]]] = []

    def now_ms(self) -> float:
        return self._now_ms

    def bump(self) -> None:
        self._activity += 1

    async def sleep_ms(self, delay_ms: float) -> None:
        self._activity += 1
        if delay_ms <= 0.0:
            await asyncio.sleep(0)
            return
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        self._seq += 1
        heapq.heappush(self._timers, (self._now_ms + delay_ms, self._seq, fut))
        await fut

    async def _drain_ready_tasks(self) -> None:
        idle_spins = 0
        while idle_spins < 8:
            prev_activity = self._activity
            await asyncio.sleep(0)
            if self._activity != prev_activity:
                idle_spins = 0
            else:
                idle_spins += 1

    async def run(self, coro: Coroutine[Any, Any, T]) -> T:
        """Run `coro` to completion, advancing virtual time whenever tasks are parked."""
        main_task = asyncio.create_task(coro)
        try:
            while not main_task.done():
                await self._drain_ready_tasks()
                if main_task.done():
                    break

                # Pop next non-cancelled timer
                next_entry: tuple[float, int, asyncio.Future[None]] | None = None
                while self._timers:
                    candidate = heapq.heappop(self._timers)
                    if not candidate[2].cancelled() and not candidate[2].done():
                        next_entry = candidate
                        break

                if next_entry is None:
                    # Give any pending non-timer callbacks one last chance before failing
                    await asyncio.sleep(0)
                    if main_task.done():
                        break
                    if not self._timers:
                        raise RuntimeError(
                            "VirtualClock deadlock: main coroutine did not finish "
                            "and no timers remain"
                        )
                    continue

                wake_ms, _, fut = next_entry
                if wake_ms > self._now_ms:
                    self._now_ms = wake_ms
                fut.set_result(None)
                self._activity += 1

                # Also wake any other timers scheduled for the exact same timestamp
                while self._timers and self._timers[0][0] <= self._now_ms:
                    _, _, co_fut = heapq.heappop(self._timers)
                    if not co_fut.cancelled() and not co_fut.done():
                        co_fut.set_result(None)
                        self._activity += 1

            return await main_task
        finally:
            if not main_task.done():
                main_task.cancel()
            while self._timers:
                _, _, fut = heapq.heappop(self._timers)
                if not fut.done():
                    fut.cancel()
