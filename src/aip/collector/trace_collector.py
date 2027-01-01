from pathlib import Path

import orjson

from aip.clock import Clock, RealClock
from aip.graph.prefix_hasher import compute_chained_text_block_hashes
from aip.models import TraceEvent


class InMemoryTraceCollector:
    """Collects structured TraceEvents in memory with fast orjson JSONL export."""

    def __init__(self, max_events: int = 200_000) -> None:
        self._max_events = max_events
        self._events: list[TraceEvent] = []

    @property
    def events(self) -> list[TraceEvent]:
        return self._events

    async def emit(self, event: TraceEvent) -> None:
        if len(self._events) >= self._max_events:
            # Drop oldest slice to cap memory under long soak runs
            del self._events[: self._max_events // 10]
        self._events.append(event)

    def clear(self) -> None:
        self._events.clear()

    def export_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fp:
            for ev in self._events:
                fp.write(orjson.dumps(ev.model_dump(mode="json")))
                fp.write(b"\n")


class SessionInferrer:
    """Fallback session & prefix tracker when an Agent client omits explicit metadata.

    Matches incoming prompt prefix block hashes against recently active sessions for the
    same `(tenant_id, client_key)` to group multi-turn conversations automatically.
    """

    def __init__(
        self,
        clock: Clock | None = None,
        session_ttl_ms: float = 300_000.0,
        min_shared_blocks: int = 2,
    ) -> None:
        self._clock: Clock = clock or RealClock()
        self._ttl_ms = session_ttl_ms
        self._min_shared_blocks = min_shared_blocks
        # (tenant_id, client_key) -> list of (session_id, block_hashes, last_active_ts_ms, turn_idx)
        self._sessions: dict[tuple[str, str], list[tuple[str, list[int], float, int]]] = {}
        self._counter = 0

    def infer(
        self,
        tenant_id: str,
        client_key: str,
        prompt_text: str,
        approx_chars_per_block: int = 64,
    ) -> tuple[str, int, list[int], float]:
        """Infer `(session_id, turn_index, prefix_hashes, inferred_tool_wait_ms)`."""
        now_ms = self._clock.now_ms()
        hashes = compute_chained_text_block_hashes(
            prompt_text, approx_chars_per_block=approx_chars_per_block
        )
        key = (tenant_id, client_key)
        bucket = self._sessions.get(key, [])

        # Evict expired entries
        bucket = [entry for entry in bucket if now_ms - entry[2] <= self._ttl_ms]

        best_idx = -1
        best_lcp = 0
        for idx, (_, prev_hashes, _, _) in enumerate(bucket):
            lcp = 0
            for a, b in zip(prev_hashes, hashes, strict=False):
                if a == b:
                    lcp += 1
                else:
                    break
            if lcp >= self._min_shared_blocks and lcp > best_lcp:
                best_lcp = lcp
                best_idx = idx

        if best_idx >= 0:
            session_id, _, prev_ts, prev_turn = bucket[best_idx]
            turn_idx = prev_turn + 1
            wait_ms = max(0.0, now_ms - prev_ts)
            bucket[best_idx] = (session_id, hashes, now_ms, turn_idx)
            self._sessions[key] = bucket
            return session_id, turn_idx, hashes, wait_ms

        self._counter += 1
        new_session_id = f"inferred-{tenant_id}-{self._counter}"
        bucket.append((new_session_id, hashes, now_ms, 0))
        self._sessions[key] = bucket
        return new_session_id, 0, hashes, 0.0
