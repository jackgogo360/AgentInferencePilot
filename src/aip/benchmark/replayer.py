import asyncio
from dataclasses import dataclass, field

from aip.benchmark.workloads import ScheduledTrace
from aip.clock import Clock
from aip.graph import compute_synthetic_prefix_hashes
from aip.interfaces import BackendRequest
from aip.models import (
    AgentTrace,
    InferenceRequestMeta,
    NodeRole,
    RequestOutcome,
    TraceNode,
)
from aip.scheduler import PilotSchedulerService


@dataclass(slots=True)
class RequestMetricsRecord:
    """Per-request execution metrics captured during trace replay."""

    task_id: str
    tenant_id: str
    node_id: str
    node_role: NodeRole
    is_warmup: bool
    admitted: bool
    success: bool
    reject_reason: str | None
    backend_id: str | None
    prompt_tokens: int
    cached_prefix_tokens: int
    output_tokens: int
    ttft_ms: float
    tpot_ms: float
    e2e_latency_ms: float
    queue_wait_ms: float
    scheduler_overhead_ms: float
    preempted_count: int
    recomputed_tokens: int


@dataclass(slots=True)
class TaskMetricsRecord:
    """End-to-end task-level metrics aggregated across an entire DAG execution."""

    task_id: str
    tenant_id: str
    is_warmup: bool
    completed: bool
    rejected: bool
    failed: bool
    slo_ms: float | None
    slo_met: bool
    e2e_ms: float
    node_count: int
    total_prompt_tokens: int
    total_cached_tokens: int
    total_output_tokens: int
    total_recomputed_tokens: int
    total_preemptions: int


@dataclass(slots=True)
class ReplayResult:
    """Full raw telemetry returned from a single trace replay run."""

    requests: list[RequestMetricsRecord] = field(default_factory=list)
    tasks: list[TaskMetricsRecord] = field(default_factory=list)
    total_backend_preemptions: int = 0
    total_backend_recomputed_tokens: int = 0
    elapsed_ms: float = 0.0


class TraceReplayer:
    """Closed-loop DAG workload driver executing AgentTrace workflows against Scheduler."""

    def __init__(
        self,
        scheduler: PilotSchedulerService,
        clock: Clock,
        block_size: int = 16,
    ) -> None:
        self._scheduler = scheduler
        self._clock = clock
        self._block_size = block_size

    async def run(self, scheduled_traces: list[ScheduledTrace]) -> ReplayResult:
        result = ReplayResult()
        start_ms = self._clock.now_ms()

        await self._scheduler.start()
        try:
            await asyncio.gather(
                *(self._run_single_trace(item, start_ms, result) for item in scheduled_traces)
            )
        finally:
            await self._scheduler.stop()

        result.elapsed_ms = max(0.0, self._clock.now_ms() - start_ms)
        snaps = await self._scheduler.refresh_snapshots()
        result.total_backend_preemptions = sum(s.preemption_count_total for s in snaps)
        result.total_backend_recomputed_tokens = sum(
            int(getattr(b, "recomputed_tokens_total", 0))
            for b in self._scheduler.backends.values()
        )
        return result

    async def run_n_lanes(
        self,
        traces: list[AgentTrace | ScheduledTrace],
        concurrency_lanes: int,
        duration_ms: float | None = None,
        max_tasks: int | None = None,
    ) -> ReplayResult:
        """Run steady-state closed-loop N-lane tree recycling across trace templates."""
        if not traces:
            raise ValueError("traces must not be empty for run_n_lanes")
        if concurrency_lanes <= 0:
            raise ValueError("concurrency_lanes must be > 0")

        raw_templates: list[tuple[AgentTrace, bool]] = [
            (item.trace, item.is_warmup) if isinstance(item, ScheduledTrace) else (item, False)
            for item in traces
        ]
        steady_templates = [t for t, w in raw_templates if not w]
        if not steady_templates:
            steady_templates = [t for t, _ in raw_templates]
        target_tasks = max_tasks
        if duration_ms is None and target_tasks is None:
            target_tasks = len(steady_templates)

        result = ReplayResult()
        start_ms = self._clock.now_ms()
        issued = 0

        async def _lane_worker(lane_id: int) -> None:
            nonlocal issued
            while True:
                if duration_ms is not None and (self._clock.now_ms() - start_ms) >= duration_ms:
                    return
                if target_tasks is not None and issued >= target_tasks:
                    return
                seq_idx = issued
                issued += 1
                template = steady_templates[seq_idx % len(steady_templates)]
                cloned = template.model_copy(
                    update={
                        "trace_id": f"{template.trace_id}-l{lane_id}-{seq_idx}",
                        "task_id": f"{template.task_id}-l{lane_id}-{seq_idx}",
                    }
                )
                scheduled = ScheduledTrace(
                    arrival_offset_ms=0.0,
                    trace=cloned,
                    is_warmup=False,
                )
                await self._run_single_trace(scheduled, self._clock.now_ms(), result)

        await self._scheduler.start()
        try:
            await asyncio.gather(*(_lane_worker(lane_id) for lane_id in range(concurrency_lanes)))
        finally:
            await self._scheduler.stop()

        result.elapsed_ms = max(0.0, self._clock.now_ms() - start_ms)
        snaps = await self._scheduler.refresh_snapshots()
        result.total_backend_preemptions = sum(s.preemption_count_total for s in snaps)
        result.total_backend_recomputed_tokens = sum(
            int(getattr(b, "recomputed_tokens_total", 0))
            for b in self._scheduler.backends.values()
        )
        return result

    async def _run_single_trace(
        self,
        item: ScheduledTrace,
        origin_ms: float,
        result: ReplayResult,
    ) -> None:
        target_start = origin_ms + item.arrival_offset_ms
        delay = target_start - self._clock.now_ms()
        if delay > 0.0:
            await self._clock.sleep_ms(delay)

        trace = item.trace
        task_start_ms = self._clock.now_ms()
        deadline_ms = (
            task_start_ms + trace.task_slo_ms if trace.task_slo_ms is not None else None
        )
        priority_class = "interactive" if "interactive" in trace.tenant_id else "standard"
        node_map: dict[str, TraceNode] = {n.node_id: n for n in trace.nodes}

        # Identify fanout count, downstream join barriers, and sibling completion state
        children_count: dict[str, int] = {n.node_id: 0 for n in trace.nodes}
        for n in trace.nodes:
            for p in n.parent_ids:
                if p in children_count:
                    children_count[p] += 1

        join_nodes = [n for n in trace.nodes if len(n.parent_ids) > 1]
        join_parent_sets: list[set[str]] = [set(n.parent_ids) for n in join_nodes]
        node_to_join_idx: dict[str, int] = {}
        for idx, pset in enumerate(join_parent_sets):
            for p in pset:
                node_to_join_idx[p] = idx

        # Also track direct parent-fanout sibling completion
        fanout_completed: dict[str, int] = {n.node_id: 0 for n in trace.nodes}
        fanout_first_finish: dict[str, float | None] = {n.node_id: None for n in trace.nodes}
        join_completed: list[int] = [0 for _ in join_nodes]
        join_first_finish: list[float | None] = [None for _ in join_nodes]

        node_tasks: dict[str, asyncio.Task[bool]] = {}
        node_records: list[RequestMetricsRecord] = []
        cascade_aborted = False

        def _trigger_cascade_abort(failed_node_id: str) -> None:
            nonlocal cascade_aborted
            if cascade_aborted:
                return
            cascade_aborted = True
            for nid, t in node_tasks.items():
                if nid != failed_node_id and not t.done():
                    t.cancel()

        def _mark_branch_done(node: TraceNode, done_ms: float) -> None:
            for p in node.parent_ids:
                if children_count.get(p, 0) > 1:
                    fanout_completed[p] = fanout_completed.get(p, 0) + 1
                    if fanout_first_finish.get(p) is None:
                        fanout_first_finish[p] = done_ms
            j_idx = node_to_join_idx.get(node.node_id)
            if j_idx is not None:
                join_completed[j_idx] += 1
                if join_first_finish[j_idx] is None:
                    join_first_finish[j_idx] = done_ms

        async def run_node(node: TraceNode) -> bool:
            try:
                # Await upstream DAG dependencies
                if node.parent_ids:
                    parent_ok = await asyncio.gather(*(node_tasks[p] for p in node.parent_ids))
                    if not all(parent_ok) or cascade_aborted:
                        return False
                if cascade_aborted:
                    return False

                req_id = f"{trace.task_id}:{node.node_id}"
                hashes = (
                    list(node.external_block_hashes)
                    if node.external_block_hashes
                    else compute_synthetic_prefix_hashes(
                        shared_prefix_id=node.shared_prefix_id,
                        prompt_tokens=node.prompt_tokens,
                        reuse_tokens=node.prefix_reuse_tokens,
                        unique_suffix_seed=req_id,
                        block_size=self._block_size,
                    )
                )
                arrival_ms = self._clock.now_ms()
                expected_fanout = (
                    children_count.get(node.node_id, 0)
                    if node.role == NodeRole.PLANNER
                    else 0
                )

                total_sibs = 0
                comp_sibs = 0
                b_wait_ms = 0.0
                j_idx = node_to_join_idx.get(node.node_id)
                if j_idx is not None:
                    total_sibs = len(join_parent_sets[j_idx])
                    comp_sibs = join_completed[j_idx]
                    first_ts = join_first_finish[j_idx]
                    if first_ts is not None:
                        b_wait_ms = max(0.0, arrival_ms - first_ts)
                elif len(node.parent_ids) == 1:
                    parent_id = node.parent_ids[0]
                    if children_count.get(parent_id, 0) > 1:
                        total_sibs = children_count[parent_id]
                        comp_sibs = fanout_completed.get(parent_id, 0)
                        first_ts = fanout_first_finish.get(parent_id)
                        if first_ts is not None:
                            b_wait_ms = max(0.0, arrival_ms - first_ts)

                meta = InferenceRequestMeta(
                    request_id=req_id,
                    tenant_id=trace.tenant_id,
                    session_id=trace.task_id,
                    task_id=trace.task_id,
                    node_id=node.node_id,
                    parent_node_ids=list(node.parent_ids),
                    node_role=node.role,
                    priority_class=priority_class,
                    prompt_token_count=node.prompt_tokens,
                    max_output_tokens=node.output_tokens,
                    prefix_block_hashes=hashes,
                    arrival_ts_ms=arrival_ms,
                    task_deadline_ts_ms=deadline_ms,
                    expected_fanout=expected_fanout,
                    completed_siblings=comp_sibs,
                    total_siblings=total_sibs,
                    barrier_wait_ms=b_wait_ms,
                    expected_tool_wait_ms=node.think_or_tool_wait_ms,
                )

                decision = await self._scheduler.acquire_schedule(meta)
                if not decision.admitted or decision.lease is None:
                    rec = RequestMetricsRecord(
                        task_id=trace.task_id,
                        tenant_id=trace.tenant_id,
                        node_id=node.node_id,
                        node_role=node.role,
                        is_warmup=item.is_warmup,
                        admitted=False,
                        success=False,
                        reject_reason=decision.reject_reason,
                        backend_id=None,
                        prompt_tokens=node.prompt_tokens,
                        cached_prefix_tokens=0,
                        output_tokens=0,
                        ttft_ms=0.0,
                        tpot_ms=0.0,
                        e2e_latency_ms=decision.queue_wait_ms,
                        queue_wait_ms=decision.queue_wait_ms,
                        scheduler_overhead_ms=decision.scheduler_overhead_ms,
                        preempted_count=0,
                        recomputed_tokens=0,
                    )
                    node_records.append(rec)
                    result.requests.append(rec)
                    _trigger_cascade_abort(node.node_id)
                    await self._scheduler.cancel_task(
                        trace.task_id, reason="dag_cascade_rejected"
                    )
                    return False

                excluded_backends: set[str] = set()
                lease = decision.lease
                queue_wait_total = decision.queue_wait_ms
                overhead_total = decision.scheduler_overhead_ms
                first_tok_ms: float | None = None
                cached_tok = 0
                out_tok = 0
                preempted = 0
                recomputed = 0
                ok = True
                err: str | None = None

                for attempt in range(2):
                    backend = self._scheduler.backends[lease.backend_id]
                    first_tok_ms = None
                    cached_tok = 0
                    out_tok = 0
                    preempted = 0
                    recomputed = 0
                    ok = True
                    err = None
                    try:
                        transfer_residual_ms = 0.0
                        if (
                            lease.prefill_backend_id is not None
                            and lease.prefill_backend_id != lease.backend_id
                            and lease.prefill_backend_id in self._scheduler.backends
                        ):
                            prefill_backend = self._scheduler.backends[lease.prefill_backend_id]
                            prefill_req = BackendRequest(
                                request_id=f"{req_id}:prefill",
                                raw_body=b"{}",
                                prompt_tokens=node.prompt_tokens,
                                max_output_tokens=1,
                                prefix_block_hashes=hashes,
                                stream=False,
                            )
                            await prefill_backend.complete(prefill_req)
                            recv_kv = getattr(backend, "receive_transferred_kv", None)
                            if callable(recv_kv):
                                await recv_kv(
                                    hashes,
                                    source_backend_id=lease.prefill_backend_id,
                                    transfer_ms=lease.estimated_kv_transfer_ms,
                                )
                            else:
                                transfer_residual_ms = lease.estimated_kv_transfer_ms

                        backend_req = BackendRequest(
                            request_id=req_id,
                            raw_body=b"{}",
                            prompt_tokens=node.prompt_tokens,
                            max_output_tokens=node.output_tokens,
                            prefix_block_hashes=hashes,
                            stream=True,
                            remote_kv_source=lease.prefill_backend_id,
                            kv_transfer_ms=transfer_residual_ms,
                        )
                        async for chunk in backend.generate_stream(backend_req):
                            if cascade_aborted:
                                ok = False
                                err = "dag_cascade_aborted"
                                break
                            if chunk.is_first_token and first_tok_ms is None:
                                first_tok_ms = self._clock.now_ms()
                            cached_tok = max(cached_tok, chunk.cached_prefix_tokens)
                            out_tok = max(out_tok, chunk.generated_tokens)
                            preempted = max(preempted, chunk.preempted_count)
                            recomputed = max(recomputed, chunk.recomputed_tokens)
                        break
                    except Exception as exc:
                        ok = False
                        err = str(exc)
                        if (
                            attempt == 0
                            and first_tok_ms is None
                            and len(self._scheduler.backends) > len(excluded_backends) + 1
                        ):
                            excluded_backends.add(lease.backend_id)
                            fail_outcome = RequestOutcome(
                                request_id=req_id,
                                backend_id=lease.backend_id,
                                success=False,
                                prompt_tokens=node.prompt_tokens,
                                error_message=err,
                            )
                            await self._scheduler.release_schedule(
                                lease, fail_outcome, is_terminal_node=False
                            )
                            retry_dec = await self._scheduler.acquire_schedule(
                                meta, exclude_backends=excluded_backends
                            )
                            queue_wait_total += retry_dec.queue_wait_ms
                            overhead_total += retry_dec.scheduler_overhead_ms
                            if retry_dec.admitted and retry_dec.lease is not None:
                                lease = retry_dec.lease
                                continue
                        break

                end_ms = self._clock.now_ms()
                ttft = (
                    max(0.0, first_tok_ms - arrival_ms)
                    if first_tok_ms is not None
                    else max(0.0, end_ms - arrival_ms)
                )
                tpot = (
                    max(0.0, (end_ms - first_tok_ms) / max(1, out_tok - 1))
                    if first_tok_ms is not None and out_tok > 1
                    else 0.0
                )
                outcome = RequestOutcome(
                    request_id=req_id,
                    backend_id=lease.backend_id,
                    success=ok,
                    prompt_tokens=node.prompt_tokens,
                    cached_prefix_tokens=cached_tok,
                    output_tokens=out_tok,
                    ttft_ms=ttft,
                    tpot_ms=tpot,
                    e2e_latency_ms=max(0.0, end_ms - arrival_ms),
                    preempted_count=preempted,
                    recomputed_tokens=recomputed,
                    error_message=err,
                )
                is_terminal = children_count.get(node.node_id, 0) == 0
                await self._scheduler.release_schedule(
                    lease, outcome, is_terminal_node=is_terminal
                )

                rec = RequestMetricsRecord(
                    task_id=trace.task_id,
                    tenant_id=trace.tenant_id,
                    node_id=node.node_id,
                    node_role=node.role,
                    is_warmup=item.is_warmup,
                    admitted=True,
                    success=ok,
                    reject_reason=None,
                    backend_id=lease.backend_id,
                    prompt_tokens=node.prompt_tokens,
                    cached_prefix_tokens=cached_tok,
                    output_tokens=out_tok,
                    ttft_ms=ttft,
                    tpot_ms=tpot,
                    e2e_latency_ms=outcome.e2e_latency_ms,
                    queue_wait_ms=queue_wait_total,
                    scheduler_overhead_ms=overhead_total,
                    preempted_count=preempted,
                    recomputed_tokens=recomputed,
                )
                node_records.append(rec)
                result.requests.append(rec)

                if not ok:
                    _trigger_cascade_abort(node.node_id)
                    await self._scheduler.cancel_task(
                        trace.task_id, reason="dag_cascade_failed"
                    )
                    return False

                if node.think_or_tool_wait_ms > 0.0:
                    await self._clock.sleep_ms(node.think_or_tool_wait_ms)
                _mark_branch_done(node, self._clock.now_ms())
                return True
            except asyncio.CancelledError:
                return False

        # Create tasks in topological order (parents before children)
        remaining = list(trace.nodes)
        while remaining:
            progressed = False
            next_remaining: list[TraceNode] = []
            for n in remaining:
                if all(p in node_tasks for p in n.parent_ids):
                    node_tasks[n.node_id] = asyncio.create_task(run_node(n))
                    progressed = True
                else:
                    next_remaining.append(n)
            if not progressed:
                raise ValueError(
                    f"Cycle or missing parent in trace {trace.trace_id}: {node_map.keys()}"
                )
            remaining = next_remaining

        raw_outcomes = await asyncio.gather(*node_tasks.values(), return_exceptions=True)
        outcomes = [o is True for o in raw_outcomes]
        task_end_ms = self._clock.now_ms()
        task_e2e = max(0.0, task_end_ms - task_start_ms)

        all_ok = all(outcomes) and not cascade_aborted
        any_rejected = any(not r.admitted for r in node_records)
        any_failed = any(r.admitted and not r.success for r in node_records)

        if not cascade_aborted:
            await self._scheduler.complete_task(trace.task_id, success=all_ok)

        slo_met = all_ok and (trace.task_slo_ms is None or task_e2e <= trace.task_slo_ms)
        result.tasks.append(
            TaskMetricsRecord(
                task_id=trace.task_id,
                tenant_id=trace.tenant_id,
                is_warmup=item.is_warmup,
                completed=all_ok,
                rejected=any_rejected,
                failed=any_failed,
                slo_ms=trace.task_slo_ms,
                slo_met=slo_met,
                e2e_ms=task_e2e,
                node_count=len(trace.nodes),
                total_prompt_tokens=sum(r.prompt_tokens for r in node_records),
                total_cached_tokens=sum(r.cached_prefix_tokens for r in node_records),
                total_output_tokens=sum(r.output_tokens for r in node_records),
                total_recomputed_tokens=sum(r.recomputed_tokens for r in node_records),
                total_preemptions=sum(r.preempted_count for r in node_records),
            )
        )
