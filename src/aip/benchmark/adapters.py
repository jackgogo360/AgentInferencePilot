"""Adapters converting AgentX/Weka traces and OpenTelemetry spans into AgentTrace."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from aip.benchmark.workloads import ScheduledTrace
from aip.models.domain import NodeRole
from aip.models.trace import AgentTrace, TraceNode


def _coerce_block_hashes(raw_hashes: Any) -> list[int] | None:
    if raw_hashes is None or not isinstance(raw_hashes, list):
        return None
    parsed: list[int] = []
    for item in raw_hashes:
        if isinstance(item, bool):
            continue
        if isinstance(item, int):
            parsed.append(item & 0xFFFFFFFFFFFFFFFF)
        elif isinstance(item, str):
            val = item.strip()
            if not val:
                continue
            try:
                parsed.append(int(val, 16) & 0xFFFFFFFFFFFFFFFF)
            except ValueError:
                digest = hashlib.blake2b(val.encode("utf-8"), digest_size=8).digest()
                parsed.append(int.from_bytes(digest, "little", signed=False))
    return parsed or None


def _coerce_role(raw_role: Any) -> NodeRole | None:
    if raw_role is None:
        return None
    normalized = str(raw_role).strip().lower()
    mapping = {
        "single": NodeRole.SINGLE,
        "planner": NodeRole.PLANNER,
        "orchestrator": NodeRole.PLANNER,
        "root": NodeRole.PLANNER,
        "worker": NodeRole.WORKER,
        "subagent": NodeRole.WORKER,
        "child": NodeRole.WORKER,
        "aggregator": NodeRole.AGGREGATOR,
        "synthesizer": NodeRole.AGGREGATOR,
        "join": NodeRole.AGGREGATOR,
    }
    return mapping.get(normalized)


def _infer_roles_from_dag(
    nodes: list[TraceNode],
    explicit_roles: dict[str, NodeRole | None],
) -> list[TraceNode]:
    children: dict[str, list[str]] = defaultdict(list)
    for node in nodes:
        for parent_id in node.parent_ids:
            children[parent_id].append(node.node_id)

    resolved: list[TraceNode] = []
    for node in nodes:
        role = explicit_roles.get(node.node_id)
        if role is None:
            if len(children.get(node.node_id, [])) >= 2:
                role = NodeRole.PLANNER
            elif len(node.parent_ids) >= 2:
                role = NodeRole.AGGREGATOR
            elif any(len(children.get(p, [])) >= 2 for p in node.parent_ids):
                role = NodeRole.WORKER
            else:
                role = NodeRole.SINGLE
        resolved.append(node.model_copy(update={"role": role}))
    return resolved


def _read_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return []
    if raw_text[0] == "[":
        loaded = json.loads(raw_text)
        return [item for item in loaded if isinstance(item, dict)]
    if raw_text[0] == "{":
        try:
            loaded_obj = json.loads(raw_text)
            if isinstance(loaded_obj, dict):
                if isinstance(loaded_obj.get("traces"), list):
                    return [item for item in loaded_obj["traces"] if isinstance(item, dict)]
                if isinstance(loaded_obj.get("spans"), list):
                    return [item for item in loaded_obj["spans"] if isinstance(item, dict)]
                if isinstance(loaded_obj.get("resourceSpans"), list):
                    return [loaded_obj]
        except json.JSONDecodeError:
            pass
    records: list[dict[str, Any]] = []
    for line in raw_text.splitlines():
        line_s = line.strip()
        if not line_s:
            continue
        parsed = json.loads(line_s)
        if isinstance(parsed, dict):
            records.append(parsed)
    return records


def _extract_node_from_step(
    raw: dict[str, Any],
    fallback_idx: int,
    default_prefix_id: str,
    prev_node_id: str | None,
) -> tuple[TraceNode, NodeRole | None]:
    node_id = str(
        raw.get("node_id")
        or raw.get("step_id")
        or raw.get("call_id")
        or raw.get("span_id")
        or f"step-{fallback_idx}"
    )
    raw_parents = raw.get("parent_ids")
    if isinstance(raw_parents, list):
        parent_ids = [str(p) for p in raw_parents if p]
    elif raw.get("parent_id"):
        parent_ids = [str(raw["parent_id"])]
    elif raw.get("parent_span_id"):
        parent_ids = [str(raw["parent_span_id"])]
    elif prev_node_id is not None and not raw.get("is_root", False):
        parent_ids = [prev_node_id]
    else:
        parent_ids = []

    prompt_tokens = max(
        1,
        int(
            raw.get("prompt_tokens")
            or raw.get("input_tokens")
            or raw.get("context_tokens")
            or 256
        ),
    )
    output_tokens = max(
        1,
        int(
            raw.get("output_tokens")
            or raw.get("completion_tokens")
            or raw.get("generated_tokens")
            or 64
        ),
    )
    reuse_tokens = max(
        0,
        int(
            raw.get("prefix_reuse_tokens")
            or raw.get("cached_tokens")
            or raw.get("cached_prompt_tokens")
            or 0
        ),
    )
    reuse_tokens = min(reuse_tokens, prompt_tokens)
    tool_wait_ms = max(
        0.0,
        float(
            raw.get("think_or_tool_wait_ms")
            or raw.get("tool_wait_ms")
            or raw.get("think_time_ms")
            or raw.get("wait_ms")
            or 0.0
        ),
    )
    ext_hashes = _coerce_block_hashes(
        raw.get("external_block_hashes")
        or raw.get("prefix_block_hashes")
        or raw.get("block_hashes")
    )
    shared_prefix = str(
        raw.get("shared_prefix_id")
        or raw.get("sys_prefix_id")
        or raw.get("system_prompt_id")
        or (f"blk-{ext_hashes[0]}" if ext_hashes else default_prefix_id)
    )
    reasoning_tokens = int(raw.get("reasoning_tokens", 0) or 0)
    is_reasoning = bool(raw.get("is_reasoning_heavy", False)) or reasoning_tokens >= 128
    tool_cost = max(0.0, float(raw.get("tool_resource_cost", 0.0) or 0.0))

    explicit_role = _coerce_role(raw.get("role") or raw.get("agent_role"))
    node = TraceNode(
        node_id=node_id,
        parent_ids=parent_ids,
        role=explicit_role or NodeRole.SINGLE,
        shared_prefix_id=shared_prefix,
        prompt_tokens=prompt_tokens,
        prefix_reuse_tokens=reuse_tokens,
        output_tokens=output_tokens,
        think_or_tool_wait_ms=tool_wait_ms,
        external_block_hashes=ext_hashes,
        is_reasoning_heavy=is_reasoning,
        tool_resource_cost=tool_cost,
    )
    return node, explicit_role


def parse_agentx_records(
    records: Iterable[dict[str, Any]],
    *,
    default_slo_ms: float | None = None,
) -> list[ScheduledTrace]:
    """Convert AgentX/Weka task or flat step JSONL records into ScheduledTrace objects."""
    task_records: list[dict[str, Any]] = []
    flat_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in records:
        if any(k in rec for k in ("turns", "nodes", "events")) and isinstance(
            rec.get("turns") or rec.get("nodes") or rec.get("events"), list
        ):
            task_records.append(rec)
        else:
            task_key = str(
                rec.get("task_id")
                or rec.get("trajectory_id")
                or rec.get("session_id")
                or rec.get("trace_id")
                or "agentx-task-0"
            )
            flat_groups[task_key].append(rec)

    scheduled: list[ScheduledTrace] = []
    raw_entries: list[tuple[float, AgentTrace, bool]] = []

    for idx, rec in enumerate(task_records):
        task_id = str(rec.get("task_id") or rec.get("trajectory_id") or f"agentx-{idx}")
        trace_id = str(rec.get("trace_id") or task_id)
        tenant_id = str(rec.get("tenant_id") or rec.get("user_id") or "default")
        slo_raw = rec.get("task_slo_ms") or rec.get("slo_ms") or default_slo_ms
        slo_ms = float(slo_raw) if slo_raw is not None and float(slo_raw) > 0.0 else None
        raw_steps = rec.get("nodes") or rec.get("turns") or rec.get("events") or []

        nodes: list[TraceNode] = []
        explicit_roles: dict[str, NodeRole | None] = {}
        prev_id: str | None = None
        for s_idx, step in enumerate(raw_steps):
            if not isinstance(step, dict):
                continue
            node, exp_role = _extract_node_from_step(
                step,
                fallback_idx=s_idx,
                default_prefix_id=f"{task_id}-shared",
                prev_node_id=prev_id,
            )
            nodes.append(node)
            explicit_roles[node.node_id] = exp_role
            prev_id = node.node_id

        if not nodes:
            continue
        valid_ids = {n.node_id for n in nodes}
        cleaned_nodes = [
            n.model_copy(update={"parent_ids": [p for p in n.parent_ids if p in valid_ids]})
            for n in nodes
        ]
        resolved_nodes = _infer_roles_from_dag(cleaned_nodes, explicit_roles)
        arrival_raw = rec.get("arrival_offset_ms")
        arrival = (
            float(arrival_raw)
            if arrival_raw is not None
            else float(rec.get("arrival_ms") or 0.0)
        )
        raw_entries.append(
            (
                arrival,
                AgentTrace(
                    trace_id=trace_id,
                    tenant_id=tenant_id,
                    task_id=task_id,
                    task_slo_ms=slo_ms,
                    nodes=resolved_nodes,
                ),
                bool(rec.get("is_warmup", False)),
            )
        )

    for task_id, steps in flat_groups.items():
        steps_sorted = sorted(
            steps,
            key=lambda s: float(s.get("timestamp_ms") or s.get("arrival_ms") or 0.0),
        )
        first = steps_sorted[0]
        tenant_id = str(first.get("tenant_id") or first.get("user_id") or "default")
        trace_id = str(first.get("trace_id") or task_id)
        slo_raw = first.get("task_slo_ms") or first.get("slo_ms") or default_slo_ms
        slo_ms = float(slo_raw) if slo_raw is not None and float(slo_raw) > 0.0 else None

        nodes = []
        explicit_roles = {}
        prev_id = None
        for s_idx, step in enumerate(steps_sorted):
            node, exp_role = _extract_node_from_step(
                step,
                fallback_idx=s_idx,
                default_prefix_id=f"{task_id}-shared",
                prev_node_id=prev_id,
            )
            nodes.append(node)
            explicit_roles[node.node_id] = exp_role
            prev_id = node.node_id

        valid_ids = {n.node_id for n in nodes}
        cleaned_nodes = [
            n.model_copy(update={"parent_ids": [p for p in n.parent_ids if p in valid_ids]})
            for n in nodes
        ]
        resolved_nodes = _infer_roles_from_dag(cleaned_nodes, explicit_roles)
        arrival_raw = first.get("arrival_offset_ms")
        arrival = (
            float(arrival_raw)
            if arrival_raw is not None
            else float(first.get("timestamp_ms") or first.get("arrival_ms") or 0.0)
        )
        raw_entries.append(
            (
                arrival,
                AgentTrace(
                    trace_id=trace_id,
                    tenant_id=tenant_id,
                    task_id=task_id,
                    task_slo_ms=slo_ms,
                    nodes=resolved_nodes,
                ),
                bool(first.get("is_warmup", False)),
            )
        )

    if not raw_entries:
        return []
    min_arrival = min(item[0] for item in raw_entries)
    base = min_arrival if min_arrival > 100_000.0 else 0.0
    for arrival, trace, is_warmup in sorted(raw_entries, key=lambda x: x[0]):
        scheduled.append(
            ScheduledTrace(
                arrival_offset_ms=max(0.0, arrival - base),
                trace=trace,
                is_warmup=is_warmup,
            )
        )
    return scheduled


def load_agentx_traces(
    path: Path,
    *,
    default_slo_ms: float | None = None,
) -> list[ScheduledTrace]:
    """Load AgentX or Weka prefix-hash traces from JSON/JSONL."""
    return parse_agentx_records(_read_json_or_jsonl(path), default_slo_ms=default_slo_ms)


def _decode_otel_attrs(raw_attrs: Any) -> dict[str, Any]:
    if isinstance(raw_attrs, dict):
        return dict(raw_attrs)
    decoded: dict[str, Any] = {}
    if isinstance(raw_attrs, list):
        for entry in raw_attrs:
            if not isinstance(entry, dict) or "key" not in entry:
                continue
            val_obj = entry.get("value", {})
            if not isinstance(val_obj, dict):
                decoded[str(entry["key"])] = val_obj
                continue
            for v_key in (
                "stringValue",
                "intValue",
                "doubleValue",
                "boolValue",
                "arrayValue",
            ):
                if v_key in val_obj:
                    decoded[str(entry["key"])] = val_obj[v_key]
                    break
    return decoded


def _flatten_otel_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    flat: list[dict[str, Any]] = []
    for rec in records:
        if isinstance(rec.get("resourceSpans"), list):
            for rs in rec["resourceSpans"]:
                if not isinstance(rs, dict):
                    continue
                for ss in rs.get("scopeSpans", []) or []:
                    if not isinstance(ss, dict):
                        continue
                    for sp in ss.get("spans", []) or []:
                        if isinstance(sp, dict):
                            flat.append(sp)
        elif isinstance(rec.get("spans"), list):
            for sp in rec["spans"]:
                if isinstance(sp, dict):
                    flat.append(sp)
        else:
            flat.append(rec)
    return flat


def parse_otel_spans(
    records: Iterable[dict[str, Any]],
    *,
    default_slo_ms: float | None = None,
) -> list[ScheduledTrace]:
    """Convert OpenTelemetry agent span records (LLM + Tool spans) into ScheduledTraces."""
    spans = _flatten_otel_records(records)
    by_trace: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sp in spans:
        attrs = _decode_otel_attrs(sp.get("attributes"))
        tid = str(sp.get("traceId") or sp.get("trace_id") or attrs.get("task_id") or "otel-0")
        by_trace[tid].append(sp)

    raw_traces: list[tuple[float, AgentTrace]] = []
    for trace_id, trace_spans in by_trace.items():
        llm_spans: dict[str, dict[str, Any]] = {}
        tool_spans: dict[str, dict[str, Any]] = {}
        parent_of: dict[str, str | None] = {}
        times: dict[str, tuple[float, float]] = {}

        for sp in trace_spans:
            span_id = str(sp.get("spanId") or sp.get("span_id") or "")
            if not span_id:
                continue
            parent_id_raw = sp.get("parentSpanId") or sp.get("parent_span_id")
            parent_of[span_id] = str(parent_id_raw) if parent_id_raw else None
            if "startTimeUnixNano" in sp or "start_ns" in sp:
                start_ns = float(sp.get("startTimeUnixNano") or sp.get("start_ns") or 0.0)
                end_ns = float(sp.get("endTimeUnixNano") or sp.get("end_ns") or start_ns)
                start_ms = start_ns / 1_000_000.0
                end_ms = end_ns / 1_000_000.0
            else:
                start_ms = float(sp.get("start_ms") or 0.0)
                end_ms = float(sp.get("end_ms") or start_ms)
            times[span_id] = (start_ms, max(start_ms, end_ms))

            attrs = _decode_otel_attrs(sp.get("attributes"))
            kind_str = str(attrs.get("aip.span_kind") or attrs.get("span_kind") or "").lower()
            name_str = str(sp.get("name") or "").lower()
            has_llm_tokens = any(
                k in attrs
                for k in (
                    "gen_ai.usage.input_tokens",
                    "gen_ai.prompt.tokens",
                    "llm.input_tokens",
                    "prompt_tokens",
                )
            )
            if kind_str == "llm" or has_llm_tokens or "llm" in name_str:
                llm_spans[span_id] = {**sp, "_attrs": attrs}
            elif kind_str == "tool" or "gen_ai.tool.name" in attrs or "tool" in name_str:
                tool_spans[span_id] = {**sp, "_attrs": attrs}

        if not llm_spans:
            continue

        def _nearest_llm_ancestor(
            sid: str,
            _llm_map: dict[str, dict[str, Any]] = llm_spans,
            _p_map: dict[str, str | None] = parent_of,
        ) -> list[str]:
            cur = _p_map.get(sid)
            visited: set[str] = set()
            while cur and cur not in visited:
                visited.add(cur)
                if cur in _llm_map:
                    return [cur]
                cur = _p_map.get(cur)
            return []

        # Aggregate tool wait attributed to parent LLM span
        tool_wait_by_llm: dict[str, float] = defaultdict(float)
        tool_cost_by_llm: dict[str, float] = defaultdict(float)
        for tid_span, tsp in tool_spans.items():
            s_ms, e_ms = times[tid_span]
            dur_ms = max(0.0, e_ms - s_ms)
            anc = _nearest_llm_ancestor(tid_span)
            t_attrs = tsp["_attrs"]
            if anc:
                tool_wait_by_llm[anc[0]] += dur_ms
                tool_cost_by_llm[anc[0]] += max(
                    0.0, float(t_attrs.get("tool_resource_cost", 0.0) or 0.0)
                )

        # Link LLM spans chronologically if parentSpanId points to an outer wrapper span
        ordered_llm_ids = sorted(llm_spans.keys(), key=lambda sid: times[sid][0])
        nodes: list[TraceNode] = []
        explicit_roles: dict[str, NodeRole | None] = {}
        tenant_id = "default"
        slo_ms = default_slo_ms
        task_id = trace_id

        for idx, sid in enumerate(ordered_llm_ids):
            sp = llm_spans[sid]
            attrs = sp["_attrs"]
            if idx == 0:
                tenant_id = str(
                    attrs.get("tenant.id")
                    or attrs.get("gen_ai.tenant.id")
                    or attrs.get("tenant_id")
                    or "default"
                )
                task_id = str(attrs.get("task_id") or trace_id)
                if attrs.get("aip.slo_ms") is not None:
                    slo_ms = float(attrs["aip.slo_ms"])

            raw_parents = attrs.get("aip.parent_node_ids")
            if isinstance(raw_parents, list):
                parent_ids = [str(p) for p in raw_parents if str(p) in llm_spans]
            else:
                parent_ids = _nearest_llm_ancestor(sid)

            prompt_tok = max(
                1,
                int(
                    attrs.get("gen_ai.usage.input_tokens")
                    or attrs.get("gen_ai.prompt.tokens")
                    or attrs.get("llm.input_tokens")
                    or attrs.get("prompt_tokens")
                    or 256
                ),
            )
            out_tok = max(
                1,
                int(
                    attrs.get("gen_ai.usage.output_tokens")
                    or attrs.get("gen_ai.completion.tokens")
                    or attrs.get("llm.output_tokens")
                    or attrs.get("output_tokens")
                    or 64
                ),
            )
            cached_tok = min(
                prompt_tok,
                max(
                    0,
                    int(
                        attrs.get("gen_ai.usage.cached_tokens")
                        or attrs.get("llm.cached_tokens")
                        or 0
                    ),
                ),
            )
            ext_hashes = _coerce_block_hashes(
                attrs.get("llm.prefix_block_hashes") or attrs.get("prefix_block_hashes")
            )
            explicit_wait = float(attrs.get("tool_wait_ms", 0.0) or 0.0)
            wait_ms = max(explicit_wait, tool_wait_by_llm.get(sid, 0.0))
            role_hint = _coerce_role(attrs.get("aip.node_role") or attrs.get("node_role"))
            explicit_roles[sid] = role_hint

            nodes.append(
                TraceNode(
                    node_id=sid,
                    parent_ids=parent_ids,
                    role=role_hint or NodeRole.SINGLE,
                    shared_prefix_id=str(
                        attrs.get("sys_prefix_id")
                        or (f"blk-{ext_hashes[0]}" if ext_hashes else f"{task_id}-otel")
                    ),
                    prompt_tokens=prompt_tok,
                    prefix_reuse_tokens=cached_tok,
                    output_tokens=out_tok,
                    think_or_tool_wait_ms=wait_ms,
                    external_block_hashes=ext_hashes,
                    is_reasoning_heavy=bool(attrs.get("is_reasoning_heavy", False)),
                    tool_resource_cost=tool_cost_by_llm.get(sid, 0.0),
                )
            )

        resolved_nodes = _infer_roles_from_dag(nodes, explicit_roles)
        first_start_ms = min(times[sid][0] for sid in ordered_llm_ids)
        raw_traces.append(
            (
                first_start_ms,
                AgentTrace(
                    trace_id=trace_id,
                    tenant_id=tenant_id,
                    task_id=task_id,
                    task_slo_ms=slo_ms,
                    nodes=resolved_nodes,
                ),
            )
        )

    if not raw_traces:
        return []
    min_ts = min(item[0] for item in raw_traces)
    return [
        ScheduledTrace(arrival_offset_ms=max(0.0, ts - min_ts), trace=tr)
        for ts, tr in sorted(raw_traces, key=lambda x: x[0])
    ]


def load_otel_agent_traces(
    path: Path,
    *,
    default_slo_ms: float | None = None,
) -> list[ScheduledTrace]:
    """Load OpenTelemetry agent spans from JSON or JSONL into ScheduledTrace list."""
    return parse_otel_spans(_read_json_or_jsonl(path), default_slo_ms=default_slo_ms)
