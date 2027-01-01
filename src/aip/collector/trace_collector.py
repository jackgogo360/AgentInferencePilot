from pathlib import Path

import orjson

from aip.clock import Clock, RealClock
from aip.graph.prefix_hasher import TokenizeFn, compute_prefix_hashes_for_text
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
    same `(tenant_id, client_key)` to group multi-turn conversations automatically, and
    learns an EMA of external tool-wait intervals for black-box callers.
    """

    def __init__(
        self,
        clock: Clock | None = None,
        session_ttl_ms: float = 300_000.0,
        min_shared_blocks: int = 2,
        block_size: int = 16,
        tokenizer_fn: TokenizeFn | None = None,
    ) -> None:
        self._clock: Clock = clock or RealClock()
        self._ttl_ms = session_ttl_ms
        self._min_shared_blocks = min_shared_blocks
        self._block_size = max(1, block_size)
        self._tokenizer_fn = tokenizer_fn
        # (tenant_id, client_key) -> list of (session_id, block_hashes, last_active_ts_ms, turn_idx)
        self._sessions: dict[tuple[str, str], list[tuple[str, list[int], float, int]]] = {}
        self._ema_tool_wait_ms: dict[str, float] = {}
        self._client_ema_tool_wait_ms: dict[tuple[str, str], float] = {}
        self._client_gap_samples: dict[tuple[str, str], int] = {}
        self._last_finish_ts_ms: dict[str, float] = {}
        self._last_had_tool_call: dict[str, bool] = {}
        self._counter = 0

    def infer(
        self,
        tenant_id: str,
        client_key: str,
        prompt_text: str,
        approx_chars_per_block: int | None = None,
        tokenizer_fn: TokenizeFn | None = None,
    ) -> tuple[str, int, list[int], float]:
        """Infer `(session_id, turn_index, prefix_hashes, inferred_tool_wait_ms)`."""
        now_ms = self._clock.now_ms()
        tok = tokenizer_fn or self._tokenizer_fn
        chars_per_block = (
            approx_chars_per_block
            if approx_chars_per_block is not None
            else max(1, 4 * self._block_size)
        )
        hashes = compute_prefix_hashes_for_text(
            prompt_text,
            block_size=self._block_size,
            approx_chars_per_block=chars_per_block,
            tokenizer_fn=tok,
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
            finish_ts = self._last_finish_ts_ms.get(session_id, prev_ts)
            tool_gap_ms = max(0.0, now_ms - max(prev_ts, finish_ts))
            if tool_gap_ms >= 300.0:
                sample = min(30_000.0, tool_gap_ms)
                prev_ema = self._ema_tool_wait_ms.get(session_id)
                self._ema_tool_wait_ms[session_id] = (
                    sample if prev_ema is None else 0.7 * prev_ema + 0.3 * sample
                )
                prev_client_ema = self._client_ema_tool_wait_ms.get(key)
                self._client_ema_tool_wait_ms[key] = (
                    sample if prev_client_ema is None else 0.7 * prev_client_ema + 0.3 * sample
                )
                self._client_gap_samples[key] = self._client_gap_samples.get(key, 0) + 1
            bucket[best_idx] = (session_id, hashes, now_ms, turn_idx)
            self._sessions[key] = bucket
            return session_id, turn_idx, hashes, wait_ms

        self._counter += 1
        new_session_id = f"inferred-{tenant_id}-{self._counter}"
        bucket.append((new_session_id, hashes, now_ms, 0))
        self._sessions[key] = bucket
        return new_session_id, 0, hashes, 0.0

    def record_completion(
        self,
        session_id: str,
        *,
        has_tool_call: bool = False,
    ) -> None:
        """Record turn finish timestamp & tool-call presence to calibrate tool-wait gaps."""
        self._last_finish_ts_ms[session_id] = self._clock.now_ms()
        self._last_had_tool_call[session_id] = has_tool_call

    def get_expected_tool_wait_ms(
        self,
        session_id: str,
        *,
        tenant_id: str = "default",
        client_key: str = "anon",
        turn_idx: int = 0,
    ) -> float:
        """Conservative `0.75 * ema_tool_wait_ms` prediction for black-box multi-turn sessions."""
        had_tool_call = self._last_had_tool_call.get(session_id, False)
        sess_ema = self._ema_tool_wait_ms.get(session_id)
        if sess_ema is not None and sess_ema >= 300.0 and (turn_idx >= 1 or had_tool_call):
            return round(0.75 * sess_ema, 2)

        key = (tenant_id, client_key)
        client_ema = self._client_ema_tool_wait_ms.get(key)
        if (
            client_ema is not None
            and client_ema >= 300.0
            and (had_tool_call or (turn_idx >= 1 and self._client_gap_samples.get(key, 0) >= 2))
        ):
            return round(0.75 * client_ema, 2)
        return 0.0
