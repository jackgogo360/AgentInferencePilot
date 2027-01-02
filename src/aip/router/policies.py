import math
from collections import OrderedDict
from collections.abc import Callable, Sequence

from aip.clock import Clock, RealClock
from aip.models import (
    BackendHealth,
    BackendPoolRole,
    BackendSnapshot,
    InferenceRequestMeta,
    RequestOutcome,
)


class RoundRobinRouter:
    """Stateless round-robin routing baseline across healthy backends."""

    def __init__(self) -> None:
        self._cursor = 0

    def select_backend(
        self,
        meta: InferenceRequestMeta,
        snapshots: Sequence[BackendSnapshot],
    ) -> str:
        healthy = [s for s in snapshots if s.health != BackendHealth.UNHEALTHY]
        if not healthy:
            raise RuntimeError("No healthy backend available for routing")
        chosen = healthy[self._cursor % len(healthy)]
        self._cursor += 1
        return chosen.backend_id

    def on_request_dispatched(self, meta: InferenceRequestMeta, backend_id: str) -> None:
        return

    def on_request_finished(
        self, meta: InferenceRequestMeta, backend_id: str, outcome: RequestOutcome
    ) -> None:
        return

    def invalidate_backend(self, backend_id: str) -> None:
        return


class ShortestQueueRouter:
    """Least-queued routing baseline using active running + waiting counts."""

    def select_backend(
        self,
        meta: InferenceRequestMeta,
        snapshots: Sequence[BackendSnapshot],
    ) -> str:
        healthy = [s for s in snapshots if s.health != BackendHealth.UNHEALTHY]
        if not healthy:
            raise RuntimeError("No healthy backend available for routing")
        chosen = min(
            healthy,
            key=lambda s: (s.running_requests + s.waiting_requests, s.kv_usage_ratio, s.backend_id),
        )
        return chosen.backend_id

    def on_request_dispatched(self, meta: InferenceRequestMeta, backend_id: str) -> None:
        return

    def on_request_finished(
        self, meta: InferenceRequestMeta, backend_id: str, outcome: RequestOutcome
    ) -> None:
        return

    def invalidate_backend(self, backend_id: str) -> None:
        return


class CacheAwareRouter:
    """KV-cache affinity + load-balanced + fan-out spread router.

    Combines Dynamo-style prefix hit cost estimation with nonlinear KV congestion
    avoidance and bounded-spread fan-out protection for parallel agent branches.
    """

    def __init__(
        self,
        block_size: int = 16,
        clock: Clock | None = None,
        max_indexed_blocks: int = 50_000,
        block_ttl_ms: float = 180_000.0,
        prefill_cost_weight: float = 1.0,
        decode_cost_weight: float = 0.05,
        queue_cost_weight: float = 350.0,
        kv_congestion_weight: float = 2500.0,
        fanout_cap_per_backend: int = 2,
        fanout_spill_penalty: float = 4000.0,
        session_affinity_bonus: float = 256.0,
        queued_lookup: Callable[[str], int] | None = None,
        enable_pd_disaggregation: bool = False,
        kv_transfer_base_ms: float = 4.0,
        kv_transfer_ms_per_block: float = 0.35,
        kv_transfer_cost_weight: float = 20.0,
    ) -> None:
        self._block_size = block_size
        self._clock: Clock = clock or RealClock()
        self._max_indexed_blocks = max_indexed_blocks
        self._block_ttl_ms = block_ttl_ms

        self._w_prefill = prefill_cost_weight
        self._w_decode = decode_cost_weight
        self._w_queue = queue_cost_weight
        self._w_kv = kv_congestion_weight
        self._fanout_cap = fanout_cap_per_backend
        self._fanout_spill_penalty = fanout_spill_penalty
        self._session_bonus = session_affinity_bonus
        self._queued_lookup = queued_lookup
        self._enable_pd_disaggregation = enable_pd_disaggregation
        self._kv_transfer_base_ms = max(0.0, kv_transfer_base_ms)
        self._kv_transfer_ms_per_block = max(0.0, kv_transfer_ms_per_block)
        self._w_transfer = max(0.0, kv_transfer_cost_weight)

        # block_hash -> dict[backend_id, last_seen_ts_ms]
        self._prefix_index: OrderedDict[int, dict[str, float]] = OrderedDict()
        # session_id -> backend_id
        self._session_pins: dict[str, str] = {}
        # task_id -> dict[backend_id, active_request_count]
        self._task_branches: dict[str, dict[str, int]] = {}
        # backend_id -> locally tracked in-flight dispatches (avoids stale-poll thundering herd)
        self._backend_inflight: dict[str, int] = {}
        # backend_id -> estimated in-flight prompt+output tokens (balances asymmetric workers)
        self._backend_inflight_tokens: dict[str, int] = {}
        self._req_token_weights: dict[str, int] = {}

    def _count_prefix_hits(
        self, block_hashes: list[int], backend_id: str, now_ms: float
    ) -> int:
        hits = 0
        for h in block_hashes:
            owners = self._prefix_index.get(h)
            if owners is None:
                break
            ts = owners.get(backend_id)
            if ts is None or (now_ms - ts) > self._block_ttl_ms:
                break
            hits += 1
        return hits

    def score_backend(
        self,
        meta: InferenceRequestMeta,
        snap: BackendSnapshot,
        now_ms: float,
    ) -> float:
        hits = self._count_prefix_hits(meta.prefix_block_hashes, snap.backend_id, now_ms)
        matched_tokens = hits * self._block_size
        miss_tokens = max(0, meta.prompt_token_count - matched_tokens)

        scale = max(0.25, snap.compute_scale)
        prefill_cost = (self._w_prefill * miss_tokens) / scale
        decode_cost = (self._w_decode * snap.active_decode_tokens) / scale
        gate_queued = self._queued_lookup(snap.backend_id) if self._queued_lookup else 0
        effective_queue = max(
            snap.running_requests + snap.waiting_requests,
            self._backend_inflight.get(snap.backend_id, 0),
        )
        queue_overload = max(0, effective_queue - 6)
        queue_cost = (
            self._w_queue * effective_queue
            + 250.0 * (queue_overload**2)
            + 600.0 * gate_queued
        )

        inflight_tokens = self._backend_inflight_tokens.get(snap.backend_id, 0)
        asymmetric_work_cost = (
            0.04 * inflight_tokens if (effective_queue > 0 or meta.expected_fanout > 0) else 0.0
        )

        kv_excess = max(0.0, snap.kv_usage_ratio - 0.72)
        est_new_blocks = max(
            1, math.ceil((miss_tokens + meta.max_output_tokens) / self._block_size)
        )
        projected_kv = (snap.used_kv_blocks + est_new_blocks) / snap.total_kv_blocks
        projected_excess = max(0.0, projected_kv - 0.80)
        kv_penalty = self._w_kv * (
            (math.exp(8.0 * kv_excess) - 1.0) + (math.exp(10.0 * projected_excess) - 1.0)
        )

        active_branches = self._task_branches.get(meta.task_id, {}).get(snap.backend_id, 0)
        fanout_penalty = 0.0
        if active_branches >= self._fanout_cap or (
            active_branches > 0 and snap.kv_usage_ratio >= 0.78
        ):
            overflow = max(1, active_branches - self._fanout_cap + 1)
            fanout_penalty = self._fanout_spill_penalty * overflow

        pin_bonus = (
            self._session_bonus
            if self._session_pins.get(meta.session_id) == snap.backend_id
            else 0.0
        )
        return (
            prefill_cost
            + decode_cost
            + queue_cost
            + asymmetric_work_cost
            + kv_penalty
            + fanout_penalty
            - pin_bonus
        )

    def estimate_kv_transfer_ms(self, prompt_tokens: int) -> float:
        prompt_blocks = max(1, math.ceil(max(0, prompt_tokens) / self._block_size))
        return self._kv_transfer_base_ms + self._kv_transfer_ms_per_block * prompt_blocks

    def _score_pd_prefill(
        self,
        meta: InferenceRequestMeta,
        snap: BackendSnapshot,
        now_ms: float,
    ) -> float:
        hits = self._count_prefix_hits(meta.prefix_block_hashes, snap.backend_id, now_ms)
        matched_tokens = hits * self._block_size
        miss_tokens = max(0, meta.prompt_token_count - matched_tokens)
        scale = max(0.25, snap.compute_scale)
        prefill_cost = (self._w_prefill * miss_tokens) / scale

        gate_queued = self._queued_lookup(snap.backend_id) if self._queued_lookup else 0
        effective_queue = max(
            snap.running_requests + snap.waiting_requests,
            self._backend_inflight.get(snap.backend_id, 0),
        )
        queue_overload = max(0, effective_queue - 6)
        queue_cost = (
            self._w_queue * effective_queue
            + 250.0 * (queue_overload**2)
            + 600.0 * gate_queued
        )
        kv_excess = max(0.0, snap.kv_usage_ratio - 0.72)
        kv_penalty = self._w_kv * (math.exp(8.0 * kv_excess) - 1.0)
        return prefill_cost + queue_cost + kv_penalty

    def _score_pd_decode(
        self,
        meta: InferenceRequestMeta,
        snap: BackendSnapshot,
        now_ms: float,
    ) -> float:
        scale = max(0.25, snap.compute_scale)
        decode_cost = (self._w_decode * snap.active_decode_tokens) / scale
        gate_queued = self._queued_lookup(snap.backend_id) if self._queued_lookup else 0
        effective_queue = max(
            snap.running_requests + snap.waiting_requests,
            self._backend_inflight.get(snap.backend_id, 0),
        )
        queue_overload = max(0, effective_queue - 6)
        queue_cost = (
            self._w_queue * effective_queue
            + 250.0 * (queue_overload**2)
            + 600.0 * gate_queued
        )
        est_blocks = max(
            1, math.ceil((meta.prompt_token_count + meta.max_output_tokens) / self._block_size)
        )
        kv_excess = max(0.0, snap.kv_usage_ratio - 0.72)
        projected_kv = (snap.used_kv_blocks + est_blocks) / snap.total_kv_blocks
        projected_excess = max(0.0, projected_kv - 0.80)
        kv_penalty = self._w_kv * (
            (math.exp(8.0 * kv_excess) - 1.0) + (math.exp(10.0 * projected_excess) - 1.0)
        )
        active_branches = self._task_branches.get(meta.task_id, {}).get(snap.backend_id, 0)
        fanout_penalty = 0.0
        if active_branches >= self._fanout_cap or (
            active_branches > 0 and snap.kv_usage_ratio >= 0.78
        ):
            overflow = max(1, active_branches - self._fanout_cap + 1)
            fanout_penalty = self._fanout_spill_penalty * overflow
        pin_bonus = (
            self._session_bonus
            if self._session_pins.get(meta.session_id) == snap.backend_id
            else 0.0
        )
        return decode_cost + queue_cost + kv_penalty + fanout_penalty - pin_bonus

    def set_session_pin(self, session_id: str, backend_id: str) -> None:
        self._session_pins[session_id] = backend_id

    def get_session_pin(self, session_id: str) -> str | None:
        return self._session_pins.get(session_id)

    def _eligible_snapshots(
        self,
        snapshots: Sequence[BackendSnapshot],
        exclude_backends: set[str] | None = None,
    ) -> list[BackendSnapshot]:
        healthy = [
            s
            for s in snapshots
            if s.health not in (BackendHealth.UNHEALTHY, BackendHealth.DRAINING)
        ]
        if not healthy:
            healthy = [s for s in snapshots if s.health != BackendHealth.UNHEALTHY]
        if not healthy:
            raise RuntimeError("No healthy backend available for routing")
        candidates = (
            [s for s in healthy if s.backend_id not in exclude_backends]
            if exclude_backends
            else healthy
        )
        return candidates if candidates else healthy

    def select_backend(
        self,
        meta: InferenceRequestMeta,
        snapshots: Sequence[BackendSnapshot],
        exclude_backends: set[str] | None = None,
    ) -> str:
        candidates = self._eligible_snapshots(snapshots, exclude_backends)
        colocated_or_decode = [
            s
            for s in candidates
            if s.pool_role in (BackendPoolRole.COLOCATED, BackendPoolRole.DECODE)
        ]
        if colocated_or_decode:
            candidates = colocated_or_decode
        now_ms = self._clock.now_ms()
        chosen = min(
            candidates,
            key=lambda s: (self.score_backend(meta, s, now_ms), s.backend_id),
        )
        return chosen.backend_id

    def select_pd_pair(
        self,
        meta: InferenceRequestMeta,
        snapshots: Sequence[BackendSnapshot],
        exclude_backends: set[str] | None = None,
    ) -> tuple[str | None, str, float]:
        """Select either a direct backend or a (prefill, decode) pair with transfer ms."""
        candidates = self._eligible_snapshots(snapshots, exclude_backends)
        colocated = [s for s in candidates if s.pool_role == BackendPoolRole.COLOCATED]
        prefill_pool = [s for s in candidates if s.pool_role == BackendPoolRole.PREFILL]
        decode_pool = [s for s in candidates if s.pool_role == BackendPoolRole.DECODE]

        if (
            not self._enable_pd_disaggregation
            or not prefill_pool
            or not (decode_pool or colocated)
        ):
            direct_id = self.select_backend(meta, candidates, exclude_backends=None)
            return None, direct_id, 0.0

        now_ms = self._clock.now_ms()
        decode_candidates = decode_pool if decode_pool else colocated
        best_choice: tuple[float, str, str, str | None, str, float] | None = None

        for snap in colocated:
            score = self.score_backend(meta, snap, now_ms)
            cand: tuple[float, str, str, str | None, str, float] = (
                score,
                snap.backend_id,
                "",
                None,
                snap.backend_id,
                0.0,
            )
            if best_choice is None or cand < best_choice:
                best_choice = cand

        for d in decode_candidates:
            if d.pool_role == BackendPoolRole.DECODE:
                hits = self._count_prefix_hits(meta.prefix_block_hashes, d.backend_id, now_ms)
                miss_on_d = max(0, meta.prompt_token_count - hits * self._block_size)
                if miss_on_d <= self._block_size * 2:
                    score = self.score_backend(meta, d, now_ms)
                    direct_cand: tuple[float, str, str, str | None, str, float] = (
                        score,
                        d.backend_id,
                        "",
                        None,
                        d.backend_id,
                        0.0,
                    )
                    if best_choice is None or direct_cand < best_choice:
                        best_choice = direct_cand

        transfer_ms = self.estimate_kv_transfer_ms(meta.prompt_token_count)
        transfer_cost = self._w_transfer * transfer_ms
        for p in prefill_pool:
            p_score = self._score_pd_prefill(meta, p, now_ms)
            for d in decode_candidates:
                if d.backend_id == p.backend_id:
                    continue
                d_score = self._score_pd_decode(meta, d, now_ms)
                total = p_score + transfer_cost + d_score
                pair_cand: tuple[float, str, str, str | None, str, float] = (
                    total,
                    d.backend_id,
                    p.backend_id,
                    p.backend_id,
                    d.backend_id,
                    transfer_ms,
                )
                if best_choice is None or pair_cand < best_choice:
                    best_choice = pair_cand

        if best_choice is None:
            direct_id = self.select_backend(meta, candidates, exclude_backends=None)
            return None, direct_id, 0.0
        _, _, _, prefill_id, decode_id, est_transfer_ms = best_choice
        return prefill_id, decode_id, est_transfer_ms

    def on_request_dispatched(self, meta: InferenceRequestMeta, backend_id: str) -> None:
        now_ms = self._clock.now_ms()
        self._session_pins[meta.session_id] = backend_id
        self._backend_inflight[backend_id] = self._backend_inflight.get(backend_id, 0) + 1
        req_weight = meta.prompt_token_count + meta.max_output_tokens
        self._req_token_weights[meta.request_id] = req_weight
        self._backend_inflight_tokens[backend_id] = (
            self._backend_inflight_tokens.get(backend_id, 0) + req_weight
        )

        branches = self._task_branches.setdefault(meta.task_id, {})
        branches[backend_id] = branches.get(backend_id, 0) + 1

        for h in meta.prefix_block_hashes:
            owners = self._prefix_index.get(h)
            if owners is None:
                owners = {}
                self._prefix_index[h] = owners
            else:
                self._prefix_index.move_to_end(h)
            owners[backend_id] = now_ms

        while len(self._prefix_index) > self._max_indexed_blocks:
            self._prefix_index.popitem(last=False)

    def on_request_finished(
        self, meta: InferenceRequestMeta, backend_id: str, outcome: RequestOutcome
    ) -> None:
        cur = self._backend_inflight.get(backend_id, 0)
        self._backend_inflight[backend_id] = max(0, cur - 1)
        req_weight = self._req_token_weights.pop(meta.request_id, 0)
        cur_toks = self._backend_inflight_tokens.get(backend_id, 0)
        self._backend_inflight_tokens[backend_id] = max(0, cur_toks - req_weight)

        branches = self._task_branches.get(meta.task_id)
        if branches is not None:
            cnt = branches.get(backend_id, 0)
            if cnt <= 1:
                branches.pop(backend_id, None)
            else:
                branches[backend_id] = cnt - 1
            if not branches:
                del self._task_branches[meta.task_id]

        # If backend experienced preemption during this request, refresh/decay tail blocks
        if outcome.preempted_count > 0 and meta.prefix_block_hashes:
            tail_start = len(meta.prefix_block_hashes) // 2
            for h in meta.prefix_block_hashes[tail_start:]:
                owners = self._prefix_index.get(h)
                if owners is not None:
                    owners.pop(backend_id, None)

    def apply_kv_events(self, events: Sequence[object]) -> int:
        """Apply exact engine BlockStored/BlockEvicted/AllBlocksCleared events."""
        from aip.collector.kv_events import KVBlockEvent, KVEventKind

        applied = 0
        for raw_ev in events:
            if not isinstance(raw_ev, KVBlockEvent):
                continue
            applied += 1
            if raw_ev.event_kind == KVEventKind.ALL_CLEARED:
                self.invalidate_backend(raw_ev.backend_id)
            elif raw_ev.event_kind == KVEventKind.BLOCK_EVICTED:
                for h in raw_ev.block_hashes:
                    owners = self._prefix_index.get(h)
                    if owners is not None:
                        owners.pop(raw_ev.backend_id, None)
                        if not owners:
                            self._prefix_index.pop(h, None)
            elif raw_ev.event_kind == KVEventKind.BLOCK_STORED:
                ts = raw_ev.timestamp_ms or self._clock.now_ms()
                for h in raw_ev.block_hashes:
                    owners = self._prefix_index.get(h)
                    if owners is None:
                        owners = {}
                        self._prefix_index[h] = owners
                    else:
                        self._prefix_index.move_to_end(h)
                    owners[raw_ev.backend_id] = ts
                while len(self._prefix_index) > self._max_indexed_blocks:
                    self._prefix_index.popitem(last=False)
        return applied

    def invalidate_backend(self, backend_id: str) -> None:
        self._backend_inflight.pop(backend_id, None)
        self._backend_inflight_tokens.pop(backend_id, None)
        for owners in self._prefix_index.values():
            owners.pop(backend_id, None)
        for session_id, pinned in list(self._session_pins.items()):
            if pinned == backend_id:
                del self._session_pins[session_id]


class ThunderAgentOriginRouter:
    """Strict session-level origin-affinity router matching llm-d#3076 (ThunderAgent).

    Pins every session_id to a single origin backend so prefix KV reuse is preserved
    for single-stream sessions, without cross-replica DAG fan-out spreading or
    asymmetric branch load balancing.
    """

    def __init__(self) -> None:
        self._session_origins: dict[str, str] = {}
        self._backend_inflight: dict[str, int] = {}

    def peek_origin(
        self, session_id: str, snapshots: Sequence[BackendSnapshot]
    ) -> str:
        alive = [s for s in snapshots if s.health != BackendHealth.UNHEALTHY]
        if not alive:
            raise RuntimeError("No healthy backend available for routing")
        alive_ids = {s.backend_id for s in alive}
        pinned = self._session_origins.get(session_id)
        if pinned is not None and pinned in alive_ids:
            return pinned
        non_draining = [s for s in alive if s.health != BackendHealth.DRAINING]
        if not non_draining:
            raise RuntimeError("No non-draining healthy backend available for routing")
        chosen = min(
            non_draining,
            key=lambda s: (
                s.kv_usage_ratio,
                max(
                    s.running_requests + s.waiting_requests,
                    self._backend_inflight.get(s.backend_id, 0),
                ),
                s.backend_id,
            ),
        )
        return chosen.backend_id

    def select_backend(
        self,
        meta: InferenceRequestMeta,
        snapshots: Sequence[BackendSnapshot],
    ) -> str:
        return self.peek_origin(meta.session_id, snapshots)

    def on_request_dispatched(self, meta: InferenceRequestMeta, backend_id: str) -> None:
        self._session_origins[meta.session_id] = backend_id
        self._backend_inflight[backend_id] = self._backend_inflight.get(backend_id, 0) + 1

    def on_request_finished(
        self, meta: InferenceRequestMeta, backend_id: str, outcome: RequestOutcome
    ) -> None:
        cur = self._backend_inflight.get(backend_id, 0)
        self._backend_inflight[backend_id] = max(0, cur - 1)

    def invalidate_backend(self, backend_id: str) -> None:
        self._backend_inflight.pop(backend_id, None)
        for session_id, origin in list(self._session_origins.items()):
            if origin == backend_id:
                del self._session_origins[session_id]

