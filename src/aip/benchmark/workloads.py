import random
from dataclasses import dataclass
from pathlib import Path

import orjson

from aip.models import AgentTrace, NodeRole, TraceNode


@dataclass(slots=True)
class ScheduledTrace:
    """Trace paired with arrival schedule and warmup indicator."""

    trace: AgentTrace
    arrival_offset_ms: float
    is_warmup: bool = False


def load_traces_from_jsonl(path: Path) -> list[AgentTrace]:
    traces: list[AgentTrace] = []
    with path.open("rb") as fp:
        for line in fp:
            stripped = line.strip()
            if not stripped:
                continue
            traces.append(AgentTrace.model_validate(orjson.loads(stripped)))
    return traces


def save_traces_to_jsonl(traces: list[AgentTrace], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fp:
        for t in traces:
            fp.write(orjson.dumps(t.model_dump(mode="json")))
            fp.write(b"\n")


def generate_react_coding_workload(
    seed: int,
    num_tasks: int = 14,
    warmup_tasks: int = 2,
    mean_interarrival_ms: float = 1100.0,
) -> list[ScheduledTrace]:
    """Workload A: Long-context multi-turn ReAct coding agent with tool waits."""
    rng = random.Random(seed)
    scheduled: list[ScheduledTrace] = []
    t_ms = 0.0

    for i in range(num_tasks + warmup_tasks):
        if i > 0:
            t_ms += rng.expovariate(1.0 / mean_interarrival_ms)
        task_id = f"react-{seed}-{i:04d}"
        turns = rng.randint(6, 9)
        base_prompt = rng.randint(1024, 1536)
        nodes: list[TraceNode] = []
        prev_prompt = base_prompt
        parent_ids: list[str] = []

        for turn in range(turns):
            delta = rng.randint(160, 320) if turn > 0 else 0
            prompt_tokens = prev_prompt + delta
            output_tokens = rng.randint(96, 192)
            wait_ms = rng.uniform(120.0, 360.0) if turn < turns - 1 else 0.0
            node_id = f"n{turn}"
            nodes.append(
                TraceNode(
                    node_id=node_id,
                    parent_ids=parent_ids,
                    role=NodeRole.SINGLE if turn < turns - 1 else NodeRole.AGGREGATOR,
                    shared_prefix_id=f"prefix:{task_id}",
                    prompt_tokens=prompt_tokens,
                    prefix_reuse_tokens=prompt_tokens if turn == 0 else prev_prompt,
                    output_tokens=output_tokens,
                    think_or_tool_wait_ms=wait_ms,
                )
            )
            prev_prompt = prompt_tokens + output_tokens
            parent_ids = [node_id]

        slo_ms = 12_000.0 + turns * 1200.0
        scheduled.append(
            ScheduledTrace(
                trace=AgentTrace(
                    trace_id=f"trace-{task_id}",
                    tenant_id="tenant-coding",
                    task_id=task_id,
                    task_slo_ms=slo_ms,
                    nodes=nodes,
                ),
                arrival_offset_ms=t_ms,
                is_warmup=(i < warmup_tasks),
            )
        )
    return scheduled


def generate_multi_agent_fanout_workload(
    seed: int,
    num_tasks: int = 16,
    warmup_tasks: int = 2,
    burst_size: int = 3,
    burst_interval_ms: float = 3800.0,
) -> list[ScheduledTrace]:
    """Workload B: Bursty Multi-Agent Fan-Out / Fan-In (Planner -> Workers -> Aggregator).

    Designed to reproduce KV cache thrashing under bursty arrivals when engine queues
    admit too many concurrent planners whose downstream aggregators exceed KV capacity.
    """
    rng = random.Random(seed)
    scheduled: list[ScheduledTrace] = []
    t_ms = 0.0

    total = num_tasks + warmup_tasks
    for i in range(total):
        if i > 0:
            if i % burst_size == 0:
                t_ms += rng.uniform(burst_interval_ms * 0.8, burst_interval_ms * 1.2)
            else:
                t_ms += rng.uniform(25.0, 90.0)

        task_id = f"fanout-{seed}-{i:04d}"
        fanout = rng.randint(4, 5)
        planner_prompt = rng.randint(1536, 2048)
        planner_out = rng.randint(128, 192)

        nodes: list[TraceNode] = [
            TraceNode(
                node_id="n0",
                parent_ids=[],
                role=NodeRole.PLANNER,
                shared_prefix_id=f"prefix:{task_id}",
                prompt_tokens=planner_prompt,
                prefix_reuse_tokens=planner_prompt,
                output_tokens=planner_out,
                think_or_tool_wait_ms=rng.uniform(40.0, 100.0),
            )
        ]

        worker_ids: list[str] = []
        for w in range(fanout):
            wid = f"w{w}"
            worker_ids.append(wid)
            w_prompt = planner_prompt + rng.randint(384, 768)
            nodes.append(
                TraceNode(
                    node_id=wid,
                    parent_ids=["n0"],
                    role=NodeRole.WORKER,
                    shared_prefix_id=f"prefix:{task_id}",
                    prompt_tokens=w_prompt,
                    prefix_reuse_tokens=planner_prompt,
                    output_tokens=rng.randint(160, 256),
                    think_or_tool_wait_ms=rng.uniform(60.0, 180.0),
                )
            )

        agg_prompt = planner_prompt + fanout * rng.randint(420, 560)
        nodes.append(
            TraceNode(
                node_id="agg",
                parent_ids=worker_ids,
                role=NodeRole.AGGREGATOR,
                shared_prefix_id=f"prefix:{task_id}",
                prompt_tokens=agg_prompt,
                prefix_reuse_tokens=planner_prompt,
                output_tokens=rng.randint(192, 288),
                think_or_tool_wait_ms=0.0,
            )
        )

        scheduled.append(
            ScheduledTrace(
                trace=AgentTrace(
                    trace_id=f"trace-{task_id}",
                    tenant_id="tenant-swarm",
                    task_id=task_id,
                    task_slo_ms=14_000.0,
                    nodes=nodes,
                ),
                arrival_offset_ms=t_ms,
                is_warmup=(i < warmup_tasks),
            )
        )
    return scheduled


def generate_mixed_multitenant_workload(
    seed: int,
    num_tasks: int = 16,
    warmup_tasks: int = 2,
) -> list[ScheduledTrace]:
    """Workload C: Interactive high-priority tenant vs heavy batch multi-agent tenant."""
    rng = random.Random(seed)
    scheduled: list[ScheduledTrace] = []
    t_ms = 0.0

    for i in range(num_tasks + warmup_tasks):
        if i > 0:
            t_ms += rng.uniform(550.0, 950.0)
        is_interactive = (i % 2 == 0)
        task_id = f"mt-{seed}-{i:04d}"

        if is_interactive:
            p_tok = rng.randint(1024, 1408)
            nodes = [
                TraceNode(
                    node_id="n0",
                    parent_ids=[],
                    role=NodeRole.PLANNER,
                    shared_prefix_id=f"prefix:{task_id}",
                    prompt_tokens=p_tok,
                    prefix_reuse_tokens=p_tok,
                    output_tokens=112,
                    think_or_tool_wait_ms=60.0,
                ),
                TraceNode(
                    node_id="n1",
                    parent_ids=["n0"],
                    role=NodeRole.WORKER,
                    shared_prefix_id=f"prefix:{task_id}",
                    prompt_tokens=p_tok + 320,
                    prefix_reuse_tokens=p_tok,
                    output_tokens=128,
                    think_or_tool_wait_ms=60.0,
                ),
                TraceNode(
                    node_id="agg",
                    parent_ids=["n1"],
                    role=NodeRole.AGGREGATOR,
                    shared_prefix_id=f"prefix:{task_id}",
                    prompt_tokens=p_tok + 640,
                    prefix_reuse_tokens=p_tok,
                    output_tokens=160,
                    think_or_tool_wait_ms=0.0,
                ),
            ]
            tenant = "tenant-interactive"
            slo_ms = 7_500.0
        else:
            p_tok = rng.randint(1536, 2048)
            fanout = 4
            nodes = [
                TraceNode(
                    node_id="n0",
                    parent_ids=[],
                    role=NodeRole.PLANNER,
                    shared_prefix_id=f"prefix:{task_id}",
                    prompt_tokens=p_tok,
                    prefix_reuse_tokens=p_tok,
                    output_tokens=160,
                    think_or_tool_wait_ms=50.0,
                )
            ]
            w_ids: list[str] = []
            for w in range(fanout):
                wid = f"w{w}"
                w_ids.append(wid)
                nodes.append(
                    TraceNode(
                        node_id=wid,
                        parent_ids=["n0"],
                        role=NodeRole.WORKER,
                        shared_prefix_id=f"prefix:{task_id}",
                        prompt_tokens=p_tok + 448,
                        prefix_reuse_tokens=p_tok,
                        output_tokens=200,
                        think_or_tool_wait_ms=80.0,
                    )
                )
            nodes.append(
                TraceNode(
                    node_id="agg",
                    parent_ids=w_ids,
                    role=NodeRole.AGGREGATOR,
                    shared_prefix_id=f"prefix:{task_id}",
                    prompt_tokens=p_tok + 2048,
                    prefix_reuse_tokens=p_tok,
                    output_tokens=256,
                    think_or_tool_wait_ms=0.0,
                )
            )
            tenant = "tenant-batch"
            slo_ms = 18_000.0

        scheduled.append(
            ScheduledTrace(
                trace=AgentTrace(
                    trace_id=f"trace-{task_id}",
                    tenant_id=tenant,
                    task_id=task_id,
                    task_slo_ms=slo_ms,
                    nodes=nodes,
                ),
                arrival_offset_ms=t_ms,
                is_warmup=(i < warmup_tasks),
            )
        )
    return scheduled


def generate_asymmetric_dag_toolwait_workload(
    seed: int,
    num_dag_tasks: int = 12,
    num_short_tasks: int = 14,
    warmup_tasks: int = 2,
) -> list[ScheduledTrace]:
    """Workload D: Asymmetric fan-out DAGs with straggler branches & long external tool waits
    interleaved with short interactive tasks that can backfill during tool stalls.
    """
    rng = random.Random(seed)
    scheduled: list[ScheduledTrace] = []
    t_ms = 0.0

    # Bursty overlapping multi-branch DAGs with 2-hop heavy straggler + long tool wait
    for i in range(num_dag_tasks + warmup_tasks):
        if i > 0:
            t_ms += 180.0 if (i % 2 == 1) else rng.uniform(1250.0, 1750.0)
        task_id = f"asym-dag-{seed}-{i:04d}"
        planner_prompt = rng.randint(1024, 1344)
        fanout = 5

        nodes: list[TraceNode] = [
            TraceNode(
                node_id="n0",
                parent_ids=[],
                role=NodeRole.PLANNER,
                shared_prefix_id=f"prefix:{task_id}",
                prompt_tokens=planner_prompt,
                prefix_reuse_tokens=planner_prompt,
                output_tokens=rng.randint(112, 144),
                think_or_tool_wait_ms=rng.uniform(1100.0, 1600.0),
            )
        ]

        join_parents: list[str] = []
        for w in range(fanout - 1):
            wid = f"w{w}"
            join_parents.append(wid)
            nodes.append(
                TraceNode(
                    node_id=wid,
                    parent_ids=["n0"],
                    role=NodeRole.WORKER,
                    shared_prefix_id=f"prefix:{task_id}",
                    prompt_tokens=planner_prompt + rng.randint(384, 576),
                    prefix_reuse_tokens=planner_prompt,
                    output_tokens=rng.randint(128, 192),
                    think_or_tool_wait_ms=rng.uniform(60.0, 140.0),
                )
            )

        # Asymmetric slow straggler branch: w4a -> long external tool call -> w4b -> agg barrier
        straggler_a = "w4a"
        straggler_b = "w4b"
        join_parents.append(straggler_b)
        nodes.append(
            TraceNode(
                node_id=straggler_a,
                parent_ids=["n0"],
                role=NodeRole.WORKER,
                shared_prefix_id=f"prefix:{task_id}",
                prompt_tokens=planner_prompt + rng.randint(768, 1024),
                prefix_reuse_tokens=planner_prompt,
                output_tokens=rng.randint(224, 288),
                think_or_tool_wait_ms=rng.uniform(1400.0, 2100.0),
            )
        )
        nodes.append(
            TraceNode(
                node_id=straggler_b,
                parent_ids=[straggler_a],
                role=NodeRole.WORKER,
                shared_prefix_id=f"prefix:{task_id}",
                prompt_tokens=planner_prompt + rng.randint(1152, 1408),
                prefix_reuse_tokens=planner_prompt,
                output_tokens=rng.randint(224, 288),
                think_or_tool_wait_ms=0.0,
            )
        )
        nodes.append(
            TraceNode(
                node_id="agg",
                parent_ids=join_parents,
                role=NodeRole.AGGREGATOR,
                shared_prefix_id=f"prefix:{task_id}",
                prompt_tokens=planner_prompt + rng.randint(2048, 2560),
                prefix_reuse_tokens=planner_prompt,
                output_tokens=rng.randint(192, 256),
                think_or_tool_wait_ms=0.0,
            )
        )

        scheduled.append(
            ScheduledTrace(
                trace=AgentTrace(
                    trace_id=f"trace-{task_id}",
                    tenant_id="tenant-swarm",
                    task_id=task_id,
                    task_slo_ms=13_500.0,
                    nodes=nodes,
                ),
                arrival_offset_ms=t_ms,
                is_warmup=(i < warmup_tasks),
            )
        )

    # Interleave compact short interactive tasks that benefit from tool-wait backfill
    dag_span_ms = max(2000.0, t_ms)
    for j in range(num_short_tasks):
        short_offset = (j + 0.5) * (dag_span_ms / max(1, num_short_tasks)) + rng.uniform(
            50.0, 250.0
        )
        task_id = f"asym-short-{seed}-{j:04d}"
        s_prompt = rng.randint(384, 640)
        scheduled.append(
            ScheduledTrace(
                trace=AgentTrace(
                    trace_id=f"trace-{task_id}",
                    tenant_id="tenant-interactive",
                    task_id=task_id,
                    task_slo_ms=2_800.0,
                    nodes=[
                        TraceNode(
                            node_id="s0",
                            parent_ids=[],
                            role=NodeRole.SINGLE,
                            shared_prefix_id=f"prefix:{task_id}",
                            prompt_tokens=s_prompt,
                            prefix_reuse_tokens=0,
                            output_tokens=rng.randint(48, 80),
                            think_or_tool_wait_ms=0.0,
                        )
                    ],
                ),
                arrival_offset_ms=short_offset,
                is_warmup=False,
            )
        )

    scheduled.sort(key=lambda item: item.arrival_offset_ms)
    return scheduled


def generate_workload_by_name(name: str, seed: int) -> list[ScheduledTrace]:
    if name == "react_coding":
        return generate_react_coding_workload(seed=seed)
    if name == "multi_agent_fanout":
        return generate_multi_agent_fanout_workload(seed=seed)
    if name == "mixed_multitenant":
        return generate_mixed_multitenant_workload(seed=seed)
    if name == "asymmetric_dag_toolwait":
        return generate_asymmetric_dag_toolwait_workload(seed=seed)
    raise ValueError(f"Unknown workload name: {name}")
