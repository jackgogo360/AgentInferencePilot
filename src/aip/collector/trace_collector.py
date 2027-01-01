from collections import deque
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
    learns an EMA of external tool-wait intervals, output-token P75, and branching
    fanout keyed by `(tenant_id, sys_prefix_hash)` for black-box callers.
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
        self._prefix_output_samples: dict[tuple[str, int], deque[int]] = {}
        self._prefix_fanout_ema: dict[tuple[str, int], float] = {}
        self._recent_prefix_bursts: dict[tuple[str, int], deque[float]] = {}
        self._session_sys_hash: dict[str, int] = {}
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

        sys_hash = self.compute_sys_prefix_hash(hashes)
        bursts = self._recent_prefix_bursts.setdefault((tenant_id, sys_hash), deque(maxlen=32))
        while bursts and now_ms - bursts[0] > 250.0:
            bursts.popleft()
        bursts.append(now_ms)
        if len(bursts) >= 2:
            prev_fo = self._prefix_fanout_ema.get((tenant_id, sys_hash), 1.0)
            self._prefix_fanout_ema[(tenant_id, sys_hash)] = 0.7 * prev_fo + 0.3 * len(bursts)

        if best_idx >= 0:
            session_id, _, prev_ts, prev_turn = bucket[best_idx]
            turn_idx = prev_turn + 1
            self._session_sys_hash[session_id] = sys_hash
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
        self._session_sys_hash[new_session_id] = sys_hash
        bucket.append((new_session_id, hashes, now_ms, 0))
        self._sessions[key] = bucket
        return new_session_id, 0, hashes, 0.0

    @staticmethod
    def compute_sys_prefix_hash(prefix_hashes: list[int]) -> int:
        """Compute a compact hash identifying the system/template prefix from leading blocks."""
        if not prefix_hashes:
            return 0
        h = 0xCBF29CE484222325
        for blk in prefix_hashes[:4]:
            h ^= blk & 0xFFFFFFFFFFFFFFFF
            h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        return h

    def observe_outcome(
        self,
        *,
        tenant_id: str,
        sys_prefix_hash: int,
        output_tokens: int,
        observed_fanout: int = 0,
    ) -> None:
        """Update empirical output length P75 and branching fanout distributions."""
        if output_tokens > 0:
            buf = self._prefix_output_samples.setdefault(
                (tenant_id, sys_prefix_hash), deque(maxlen=64)
            )
            buf.append(output_tokens)
        if observed_fanout >= 2:
            key = (tenant_id, sys_prefix_hash)
            prev = self._prefix_fanout_ema.get(key, float(observed_fanout))
            self._prefix_fanout_ema[key] = 0.7 * prev + 0.3 * float(observed_fanout)

    def get_predicted_output_p75(
        self,
        tenant_id: str,
        sys_prefix_hash: int,
        default: int = 512,
    ) -> int:
        """Return empirical 75th-percentile output tokens for `(tenant_id, sys_prefix_hash)`."""
        buf = self._prefix_output_samples.get((tenant_id, sys_prefix_hash))
        if not buf or len(buf) < 2:
            return default
        ordered = sorted(buf)
        idx = min(len(ordered) - 1, int(0.75 * (len(ordered) - 1)))
        return max(1, ordered[idx])

    def get_expected_fanout(self, tenant_id: str, sys_prefix_hash: int) -> int:
        """Predict parallel fanout count when online history indicates recurring branching."""
        ema = self._prefix_fanout_ema.get((tenant_id, sys_prefix_hash), 0.0)
        return round(ema) if ema >= 1.5 else 0

    def record_completion(
        self,
        session_id: str,
        *,
        has_tool_call: bool = False,
        tenant_id: str = "default",
        output_tokens: int = 0,
    ) -> None:
        """Record turn finish timestamp, output tokens, & tool-call presence."""
        self._last_finish_ts_ms[session_id] = self._clock.now_ms()
        self._last_had_tool_call[session_id] = has_tool_call
        if output_tokens > 0 and session_id in self._session_sys_hash:
            self.observe_outcome(
                tenant_id=tenant_id,
                sys_prefix_hash=self._session_sys_hash[session_id],
                output_tokens=output_tokens,
            )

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
