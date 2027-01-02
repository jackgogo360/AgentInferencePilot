import asyncio
from collections import OrderedDict, deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from math import ceil

import orjson

from aip.clock import Clock, RealClock
from aip.collector.kv_events import KVBlockEvent, KVEventKind
from aip.interfaces import BackendCompletion, BackendRequest, StreamChunk
from aip.models import BackendHealth, BackendPoolRole, BackendSnapshot


@dataclass(slots=True)
class DesSimConfig:
    """Configuration parameters for the Paged-KV Discrete Event Inference Simulator."""

    backend_id: str = "sim-0"
    pool_role: BackendPoolRole = BackendPoolRole.COLOCATED
    compute_scale: float = 1.0
    total_kv_blocks: int = 512
    block_size: int = 16
    max_num_seqs: int = 32
    prefill_tokens_per_sec: float = 20_000.0
    prefill_base_overhead_ms: float = 8.0
    decode_base_step_ms: float = 4.0
    decode_batch_coeff_ms: float = 0.25
    decode_kv_coeff_ms: float = 0.0025
    step_interval_ms: float = 10.0
    offload_reload_ms_per_block: float = 0.0
    kv_transfer_base_ms: float = 4.0
    kv_transfer_ms_per_block: float = 0.35


@dataclass(slots=True)
class _CachedKVBlock:
    block_hash: int
    ref_count: int = 0


@dataclass(slots=True)
class _SimRequestState:
    req: BackendRequest
    queue: asyncio.Queue[StreamChunk | BaseException | None]
    arrival_ts_ms: float
    pinned_hashes: list[int] = field(default_factory=list)
    anonymous_blocks: int = 0
    cached_prefix_tokens: int = 0
    prefill_remaining_ms: float = 0.0
    prefill_done: bool = False
    generated_tokens: int = 0
    decode_accum_ms: float = 0.0
    preempted_count: int = 0
    recomputed_tokens: int = 0
    finished: bool = False


class DesSimBackend:
    """Paged KV-cache & continuous-batching discrete-time LLM engine simulator.

    Accurately simulates:
    - Longest-prefix block reuse with reference-counted KV cache blocks
    - LRU eviction of unreferenced cached prefix blocks (`ref_count == 0`)
    - Active request preemption & KV prefix recomputation under memory exhaustion
    - Continuous batching prefill/decode step timing coupled to active batch & KV load
    """

    def __init__(
        self,
        config: DesSimConfig | None = None,
        clock: Clock | None = None,
    ) -> None:
        self.cfg = config or DesSimConfig()
        self.backend_id = self.cfg.backend_id
        self._clock: Clock = clock or RealClock()
        self._health = BackendHealth.HEALTHY

        # OrderedDict preserves LRU order: oldest at front, recently accessed at back
        self._kv_pool: OrderedDict[int, _CachedKVBlock] = OrderedDict()
        self._kv_events: deque[KVBlockEvent] = deque(maxlen=16_384)
        self._anonymous_blocks_total = 0

        self._waiting: deque[_SimRequestState] = deque()
        self._running: list[_SimRequestState] = []

        self._preemption_count_total = 0
        self._recent_preemption_ts: deque[float] = deque()
        self._recomputed_tokens_total = 0
        self._prefix_cache_hits_total = 0
        self._prefix_cache_queries_total = 0
        self._ttft_window: deque[float] = deque(maxlen=64)
        self._tpot_window: deque[float] = deque(maxlen=64)

        self._loop_task: asyncio.Task[None] | None = None
        self._wake_event = asyncio.Event()

    def set_health(self, health: BackendHealth) -> None:
        self._health = health

    def drain_kv_events(self) -> list[KVBlockEvent]:
        """Drain buffered KV block store/eviction events emitted by the engine."""
        if not self._kv_events:
            return []
        events = list(self._kv_events)
        self._kv_events.clear()
        return events

    @property
    def recomputed_tokens_total(self) -> int:
        return self._recomputed_tokens_total

    @property
    def preemption_count_total(self) -> int:
        return self._preemption_count_total

    def _total_physical_blocks_used(self) -> int:
        return len(self._kv_pool) + self._anonymous_blocks_total

    def _pinned_blocks_used(self) -> int:
        pinned_cached = sum(1 for b in self._kv_pool.values() if b.ref_count > 0)
        return pinned_cached + self._anonymous_blocks_total

    def _free_or_evictable_blocks(self) -> int:
        return max(0, self.cfg.total_kv_blocks - self._pinned_blocks_used())

    def _evict_lru_one(self) -> bool:
        for block_hash, blk in self._kv_pool.items():
            if blk.ref_count == 0:
                del self._kv_pool[block_hash]
                self._kv_events.append(
                    KVBlockEvent(
                        backend_id=self.backend_id,
                        event_kind=KVEventKind.BLOCK_EVICTED,
                        block_hashes=[block_hash],
                        timestamp_ms=self._clock.now_ms(),
                    )
                )
                return True
        return False

    def _ensure_free_capacity(self, needed: int) -> bool:
        while self._total_physical_blocks_used() + needed > self.cfg.total_kv_blocks:
            if not self._evict_lru_one():
                return False
        return True

    def _match_prefix_blocks(self, hashes: list[int]) -> int:
        matched = 0
        for h in hashes:
            if h in self._kv_pool:
                matched += 1
            else:
                break
        return matched

    def _try_admit_from_waiting(self, state: _SimRequestState) -> bool:
        if len(self._running) >= self.cfg.max_num_seqs:
            return False

        hashes = state.req.prefix_block_hashes
        matched_blocks = self._match_prefix_blocks(hashes)
        uncached_full_blocks = len(hashes) - matched_blocks
        # Include 1 tail/decode initial block
        total_prompt_tokens = state.req.prompt_tokens + state.generated_tokens
        tail_tokens = max(0, total_prompt_tokens - len(hashes) * self.cfg.block_size)
        extra_anon = max(1, ceil(tail_tokens / self.cfg.block_size))

        needed_physical = uncached_full_blocks + extra_anon
        # When resuming while other requests run, require headroom for decode continuation;
        # when running queue is empty, never lock out a valid request via extra headroom.
        headroom = (
            max(8, needed_physical // 3)
            if (state.preempted_count > 0 and self._running)
            else 0
        )
        if not self._ensure_free_capacity(needed_physical + headroom):
            return False

        # Pin matched blocks and allocate new prefix blocks
        pinned: list[int] = []
        newly_stored: list[int] = []
        for idx, h in enumerate(hashes):
            if idx < matched_blocks and h in self._kv_pool:
                blk = self._kv_pool[h]
                blk.ref_count += 1
                self._kv_pool.move_to_end(h)
                pinned.append(h)
            else:
                if h not in self._kv_pool:
                    newly_stored.append(h)
                self._kv_pool[h] = _CachedKVBlock(block_hash=h, ref_count=1)
                pinned.append(h)

        if newly_stored:
            self._kv_events.append(
                KVBlockEvent(
                    backend_id=self.backend_id,
                    event_kind=KVEventKind.BLOCK_STORED,
                    block_hashes=newly_stored,
                    timestamp_ms=self._clock.now_ms(),
                )
            )

        state.pinned_hashes = pinned
        state.anonymous_blocks = extra_anon
        self._anonymous_blocks_total += extra_anon

        if state.preempted_count == 0:
            state.cached_prefix_tokens = matched_blocks * self.cfg.block_size
            self._prefix_cache_queries_total += state.req.prompt_tokens
            self._prefix_cache_hits_total += state.cached_prefix_tokens
        else:
            # On resume after preemption, any previously lost prefix must be recomputed
            effective_cached = matched_blocks * self.cfg.block_size
            lost = max(0, total_prompt_tokens - effective_cached)
            state.recomputed_tokens += lost
            self._recomputed_tokens_total += lost

        scale = max(0.25, self.cfg.compute_scale)
        miss_tokens = max(0, total_prompt_tokens - matched_blocks * self.cfg.block_size)
        prefill_ms = (
            self.cfg.prefill_base_overhead_ms / scale
            + (miss_tokens / (self.cfg.prefill_tokens_per_sec * scale)) * 1000.0
        )
        state.prefill_remaining_ms = prefill_ms
        state.prefill_done = False
        state.decode_accum_ms = 0.0
        self._running.append(state)
        return True

    def _release_request_blocks(self, state: _SimRequestState) -> None:
        for h in state.pinned_hashes:
            blk = self._kv_pool.get(h)
            if blk is not None:
                blk.ref_count = max(0, blk.ref_count - 1)
                self._kv_pool.move_to_end(h)
        state.pinned_hashes.clear()
        self._anonymous_blocks_total = max(0, self._anonymous_blocks_total - state.anonymous_blocks)
        state.anonymous_blocks = 0

    def _preempt_newest_victim(self, exclude: _SimRequestState) -> bool:
        # Pick the newest active unfinished running request (excluding caller)
        candidates = [
            r
            for r in reversed(self._running)
            if r is not exclude
            and not r.finished
            and r.generated_tokens < r.req.max_output_tokens
        ]
        if not candidates:
            return False
        victim = candidates[0]
        self._running.remove(victim)
        self._release_request_blocks(victim)
        victim.preempted_count += 1
        victim.prefill_done = False
        self._preemption_count_total += 1
        self._recent_preemption_ts.append(self._clock.now_ms())
        self._waiting.appendleft(victim)
        self._clock.bump()
        return True

    def _current_tpot_ms(self) -> float:
        batch = max(1, len(self._running))
        active_blocks = self._pinned_blocks_used()
        scale = max(0.25, self.cfg.compute_scale)
        return (
            self.cfg.decode_base_step_ms
            + self.cfg.decode_batch_coeff_ms * (batch - 1)
            + self.cfg.decode_kv_coeff_ms * active_blocks
        ) / scale

    def _ensure_loop_started(self) -> None:
        if self._loop_task is None or self._loop_task.done():
            self._loop_task = asyncio.create_task(self._step_loop())

    async def _step_loop(self) -> None:
        try:
            while self._running or self._waiting:
                # 1. Try promoting waiting requests into running slots
                while self._waiting:
                    head = self._waiting[0]
                    if head.finished:
                        self._waiting.popleft()
                        continue
                    if self._try_admit_from_waiting(head):
                        self._waiting.popleft()
                    else:
                        break

                if not self._running and self._waiting:
                    # Single oversized request exceeding total KV blocks cannot run
                    head = self._waiting[0]
                    tail_tokens = max(
                        0,
                        (head.req.prompt_tokens + head.generated_tokens)
                        - len(head.req.prefix_block_hashes) * self.cfg.block_size,
                    )
                    needed_min = len(head.req.prefix_block_hashes) + max(
                        1, ceil(tail_tokens / self.cfg.block_size)
                    )
                    if needed_min > self.cfg.total_kv_blocks:
                        self._waiting.popleft()
                        head.finished = True
                        await head.queue.put(
                            RuntimeError(
                                f"Request requires {needed_min} blocks > "
                                f"capacity {self.cfg.total_kv_blocks}"
                            )
                        )
                        continue
                    await self._clock.sleep_ms(self.cfg.step_interval_ms)
                    continue

                if not self._running:
                    break

                dt = self.cfg.step_interval_ms
                await self._clock.sleep_ms(dt)

                tpot_ms = self._current_tpot_ms()
                prefilling_count = sum(
                    1 for r in self._running if not r.prefill_done and not r.finished
                )
                # On monolithic engines (vLLM without PD disaggregation), active prefill/recompute
                # contends with running decode iterations.
                decode_dt = dt / (1.0 + 0.65 * prefilling_count) if prefilling_count > 0 else dt
                completed_now: list[_SimRequestState] = []

                # Iterate over a copy since preemption can mutate self._running
                for state in list(self._running):
                    if state not in self._running or state.finished:
                        continue

                    if not state.prefill_done:
                        # Contention slows prefill proportionally to active prefilling batch
                        effective_dt = dt / max(1.0, 0.5 + 0.5 * prefilling_count)
                        state.prefill_remaining_ms -= effective_dt
                        if state.prefill_remaining_ms <= 0.0:
                            state.prefill_done = True
                            state.generated_tokens += 1
                            is_first = state.generated_tokens == 1
                            if is_first:
                                ttft_ms = max(0.0, self._clock.now_ms() - state.arrival_ts_ms)
                                self._ttft_window.append(ttft_ms)
                            is_last = state.generated_tokens >= state.req.max_output_tokens
                            payload = self._make_sse_chunk(
                                token_idx=state.generated_tokens,
                                finished=is_last,
                            )
                            await state.queue.put(
                                StreamChunk(
                                    raw_bytes=payload,
                                    is_first_token=is_first,
                                    is_finished=is_last,
                                    cached_prefix_tokens=state.cached_prefix_tokens,
                                    generated_tokens=state.generated_tokens,
                                    preempted_count=state.preempted_count,
                                    recomputed_tokens=state.recomputed_tokens,
                                )
                            )
                            self._clock.bump()
                            if is_last:
                                state.finished = True
                                completed_now.append(state)
                        continue

                    # Decode step
                    state.decode_accum_ms += decode_dt
                    while (
                        state.decode_accum_ms >= tpot_ms
                        and state.generated_tokens < state.req.max_output_tokens
                    ):
                        state.decode_accum_ms -= tpot_ms
                        state.generated_tokens += 1
                        self._tpot_window.append(tpot_ms)

                        # Allocate 1 KV block per block_size generated tokens
                        if state.generated_tokens % self.cfg.block_size == 0:
                            while not self._ensure_free_capacity(1):
                                if not self._preempt_newest_victim(exclude=state):
                                    # Only this single request is running and it ran out of memory
                                    self._running.remove(state)
                                    self._release_request_blocks(state)
                                    state.finished = True
                                    await state.queue.put(
                                        RuntimeError("KV cache exhausted by single running request")
                                    )
                                    break
                            if state.finished:
                                break
                            state.anonymous_blocks += 1
                            self._anonymous_blocks_total += 1

                        is_last = state.generated_tokens >= state.req.max_output_tokens
                        # Emit chunk on completion or every 8 tokens to limit SSE object churn
                        if is_last or state.generated_tokens % 8 == 0:
                            payload = self._make_sse_chunk(
                                token_idx=state.generated_tokens,
                                finished=is_last,
                            )
                            await state.queue.put(
                                StreamChunk(
                                    raw_bytes=payload,
                                    is_first_token=False,
                                    is_finished=is_last,
                                    cached_prefix_tokens=state.cached_prefix_tokens,
                                    generated_tokens=state.generated_tokens,
                                    preempted_count=state.preempted_count,
                                    recomputed_tokens=state.recomputed_tokens,
                                )
                            )
                            self._clock.bump()

                        if is_last:
                            state.finished = True
                            completed_now.append(state)
                            break

                for done_state in completed_now:
                    if done_state in self._running:
                        self._running.remove(done_state)
                    self._release_request_blocks(done_state)
                    done_state.finished = True
                    await done_state.queue.put(None)
                    self._clock.bump()

        finally:
            self._loop_task = None

    @staticmethod
    def _make_sse_chunk(token_idx: int, finished: bool) -> bytes:
        delta = {"content": f"tok_{token_idx} "}
        choice: dict[str, object] = {
            "index": 0,
            "delta": delta,
            "finish_reason": "stop" if finished else None,
        }
        body = {"object": "chat.completion.chunk", "choices": [choice]}
        return b"data: " + orjson.dumps(body) + b"\n\n"

    async def generate_stream(self, req: BackendRequest) -> AsyncIterator[StreamChunk]:
        if self._health == BackendHealth.UNHEALTHY:
            raise RuntimeError(f"Backend {self.backend_id} is unhealthy")
        if req.kv_transfer_ms > 0.0:
            await self._clock.sleep_ms(req.kv_transfer_ms)

        state = _SimRequestState(
            req=req,
            queue=asyncio.Queue(),
            arrival_ts_ms=self._clock.now_ms(),
        )
        self._waiting.append(state)
        self._clock.bump()
        self._ensure_loop_started()

        try:
            while True:
                item = await state.queue.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        except asyncio.CancelledError:
            if state in self._waiting:
                self._waiting.remove(state)
            if state in self._running:
                self._running.remove(state)
                self._release_request_blocks(state)
            raise

    async def complete(self, req: BackendRequest) -> BackendCompletion:
        parts: list[str] = []
        cached_tokens = 0
        generated = 0
        preempted = 0
        recomputed = 0
        async for chunk in self.generate_stream(req):
            cached_tokens = max(cached_tokens, chunk.cached_prefix_tokens)
            generated = max(generated, chunk.generated_tokens)
            preempted = max(preempted, chunk.preempted_count)
            recomputed = max(recomputed, chunk.recomputed_tokens)
            if chunk.raw_bytes.startswith(b"data: ") and not chunk.raw_bytes.startswith(
                b"data: [DONE]"
            ):
                parsed = orjson.loads(chunk.raw_bytes[6:].strip())
                delta_txt = (
                    parsed.get("choices", [{}])[0].get("delta", {}).get("content", "")
                )
                if delta_txt:
                    parts.append(str(delta_txt))

        body = {
            "id": req.request_id,
            "object": "chat.completion",
            "model": "agent-inference-pilot-sim",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "".join(parts)},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": req.prompt_tokens,
                "completion_tokens": generated,
                "total_tokens": req.prompt_tokens + generated,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
            },
        }
        return BackendCompletion(
            raw_bytes=orjson.dumps(body),
            prompt_tokens=req.prompt_tokens,
            cached_prefix_tokens=cached_tokens,
            generated_tokens=generated,
            preempted_count=preempted,
            recomputed_tokens=recomputed,
        )

    async def get_snapshot(self) -> BackendSnapshot:
        now_ms = self._clock.now_ms()
        while self._recent_preemption_ts and now_ms - self._recent_preemption_ts[0] > 2000.0:
            self._recent_preemption_ts.popleft()

        active_decode_tokens = sum(
            r.req.prompt_tokens + r.generated_tokens for r in self._running
        )
        avg_ttft = sum(self._ttft_window) / len(self._ttft_window) if self._ttft_window else 0.0
        avg_tpot = sum(self._tpot_window) / len(self._tpot_window) if self._tpot_window else 0.0

        return BackendSnapshot(
            backend_id=self.backend_id,
            health=self._health,
            pool_role=self.cfg.pool_role,
            compute_scale=self.cfg.compute_scale,
            total_kv_blocks=self.cfg.total_kv_blocks,
            used_kv_blocks=self._pinned_blocks_used(),
            running_requests=len(self._running),
            waiting_requests=len(self._waiting),
            active_decode_tokens=active_decode_tokens,
            preemption_count_total=self._preemption_count_total,
            preemption_rate_per_sec=len(self._recent_preemption_ts) / 2.0,
            prefix_cache_hits_total=self._prefix_cache_hits_total,
            prefix_cache_queries_total=self._prefix_cache_queries_total,
            avg_ttft_ms=avg_ttft,
            avg_tpot_ms=avg_tpot,
        )

    async def receive_transferred_kv(
        self,
        block_hashes: list[int],
        *,
        source_backend_id: str | None = None,
        transfer_ms: float = 0.0,
    ) -> int:
        """Install KV prefix blocks transferred from a remote Prefill replica."""
        _ = source_backend_id
        if transfer_ms > 0.0:
            await self._clock.sleep_ms(transfer_ms)
        if not block_hashes:
            return 0
        installed = 0
        stored_hashes: list[int] = []
        now_ms = self._clock.now_ms()
        for h in block_hashes:
            if h in self._kv_pool:
                self._kv_pool.move_to_end(h)
                installed += 1
                continue
            if not self._ensure_free_capacity(1):
                break
            self._kv_pool[h] = _CachedKVBlock(block_hash=h, ref_count=0)
            self._kv_pool.move_to_end(h)
            stored_hashes.append(h)
            installed += 1
        if stored_hashes:
            self._kv_events.append(
                KVBlockEvent(
                    backend_id=self.backend_id,
                    event_kind=KVEventKind.BLOCK_STORED,
                    block_hashes=stored_hashes,
                    timestamp_ms=now_ms,
                )
            )
        return installed

    async def health_check(self) -> bool:
        return self._health != BackendHealth.UNHEALTHY
