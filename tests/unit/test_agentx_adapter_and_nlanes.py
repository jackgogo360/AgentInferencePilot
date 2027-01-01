from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from aip.backends import DesSimBackend, DesSimConfig
from aip.benchmark import (
    TraceReplayer,
    load_agentx_traces,
    load_otel_agent_traces,
    parse_agentx_records,
    summarize_replay,
)
from aip.clock import RealClock, VirtualClock
from aip.config import AdmissionMode, AIPSettings, PolicyKind
from aip.models import AgentTrace, NodeRole, TraceNode
from aip.scheduler import build_scheduler_for_policy


def test_parse_agentx_records_and_external_hashes(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "agentx_trace.jsonl"
    records = [
        {
            "task_id": "ax-task-1",
            "tenant_id": "tenant-a",
            "arrival_offset_ms": 100.0,
            "task_slo_ms": 9000.0,
            "turns": [
                {
                    "step_id": "plan",
                    "prompt_tokens": 512,
                    "output_tokens": 64,
                    "cached_tokens": 256,
                    "block_hashes": ["deadbeef", "cafebabe"],
                    "tool_wait_ms": 120.0,
                    "reasoning_tokens": 200,
                    "tool_resource_cost": 1.5,
                },
                {
                    "step_id": "w1",
                    "parent_id": "plan",
                    "prompt_tokens": 640,
                    "output_tokens": 48,
                    "cached_tokens": 512,
                    "block_hashes": ["deadbeef", "cafebabe", "11112222"],
                },
                {
                    "step_id": "w2",
                    "parent_id": "plan",
                    "prompt_tokens": 640,
                    "output_tokens": 48,
                    "cached_tokens": 512,
                    "block_hashes": ["deadbeef", "cafebabe", "33334444"],
                },
                {
                    "step_id": "agg",
                    "parent_ids": ["w1", "w2"],
                    "prompt_tokens": 900,
                    "output_tokens": 128,
                    "cached_tokens": 512,
                },
            ],
        }
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    loaded = load_agentx_traces(jsonl_path)
    assert len(loaded) == 1
    tr = loaded[0].trace
    assert tr.task_id == "ax-task-1"
    roles = {n.node_id: n.role for n in tr.nodes}
    assert roles == {
        "plan": NodeRole.PLANNER,
        "w1": NodeRole.WORKER,
        "w2": NodeRole.WORKER,
        "agg": NodeRole.AGGREGATOR,
    }
    plan_node = next(n for n in tr.nodes if n.node_id == "plan")
    assert plan_node.external_block_hashes == [0xDEADBEEF, 0xCAFEBABE]
    assert plan_node.is_reasoning_heavy is True
    assert plan_node.tool_resource_cost == 1.5

    # Also verify flat step-level records grouping
    flat = parse_agentx_records(
        [
            {"task_id": "flat-1", "step_id": "s1", "prompt_tokens": 200, "output_tokens": 20},
            {
                "task_id": "flat-1",
                "step_id": "s2",
                "parent_id": "s1",
                "prompt_tokens": 260,
                "output_tokens": 30,
            },
        ]
    )
    assert len(flat) == 1
    assert len(flat[0].trace.nodes) == 2
    assert flat[0].trace.nodes[1].parent_ids == ["s1"]


def test_load_otel_agent_traces_links_tool_wait(tmp_path: Path) -> None:
    otel_path = tmp_path / "otel.json"
    payload = {
        "resourceSpans": [
            {
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": "tr-otel-1",
                                "spanId": "llm-root",
                                "name": "chat.completion",
                                "startTimeUnixNano": 1_000_000_000,
                                "endTimeUnixNano": 1_050_000_000,
                                "attributes": {
                                    "tenant.id": "tenant-otel",
                                    "gen_ai.usage.input_tokens": 400,
                                    "gen_ai.usage.output_tokens": 50,
                                    "llm.prefix_block_hashes": [101, 102],
                                },
                            },
                            {
                                "traceId": "tr-otel-1",
                                "spanId": "tool-1",
                                "parentSpanId": "llm-root",
                                "name": "tool.bash",
                                "startTimeUnixNano": 1_050_000_000,
                                "endTimeUnixNano": 1_650_000_000,
                                "attributes": {
                                    "gen_ai.tool.name": "bash",
                                    "tool_resource_cost": 2.0,
                                },
                            },
                            {
                                "traceId": "tr-otel-1",
                                "spanId": "llm-child",
                                "parentSpanId": "tool-1",
                                "name": "chat.completion",
                                "startTimeUnixNano": 1_650_000_000,
                                "endTimeUnixNano": 1_700_000_000,
                                "attributes": {
                                    "gen_ai.usage.input_tokens": 520,
                                    "gen_ai.usage.output_tokens": 40,
                                    "gen_ai.usage.cached_tokens": 400,
                                },
                            },
                        ]
                    }
                ]
            }
        ]
    }
    otel_path.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_otel_agent_traces(otel_path)
    assert len(loaded) == 1
    tr = loaded[0].trace
    assert tr.tenant_id == "tenant-otel"
    by_id = {n.node_id: n for n in tr.nodes}
    assert by_id["llm-root"].think_or_tool_wait_ms == 600.0
    assert by_id["llm-root"].tool_resource_cost == 2.0
    assert by_id["llm-root"].external_block_hashes == [101, 102]
    assert by_id["llm-child"].parent_ids == ["llm-root"]


async def test_replayer_n_lanes_and_external_hashes_end_to_end() -> None:
    clock = VirtualClock()
    backends = {
        f"sim-{i}": DesSimBackend(
            DesSimConfig(
                backend_id=f"sim-{i}",
                total_kv_blocks=256,
                block_size=16,
                max_num_seqs=16,
            ),
            clock=clock,
        )
        for i in range(2)
    }
    settings = AIPSettings(
        policy=PolicyKind.TASK_AWARE_FULL,
        admission_mode=AdmissionMode.BEST_EFFORT,
        kv_block_size_tokens=16,
    )
    scheduler = build_scheduler_for_policy(PolicyKind.TASK_AWARE_FULL, backends, settings, clock)
    template = AgentTrace(
        trace_id="ax-n",
        tenant_id="tenant-interactive",
        task_id="ax-n",
        task_slo_ms=10_000.0,
        nodes=[
            TraceNode(
                node_id="n0",
                role=NodeRole.SINGLE,
                prompt_tokens=64,
                output_tokens=16,
                external_block_hashes=[11, 22, 33, 44],
            ),
            TraceNode(
                node_id="n1",
                parent_ids=["n0"],
                role=NodeRole.SINGLE,
                prompt_tokens=96,
                output_tokens=16,
                external_block_hashes=[11, 22, 33, 44, 55, 66],
            ),
        ],
    )
    replayer = TraceReplayer(scheduler=scheduler, clock=clock, block_size=16)
    replay = await clock.run(replayer.run_n_lanes([template], concurrency_lanes=4, max_tasks=10))
    assert len(replay.tasks) == 10
    summary = summarize_replay("n_lane_ext", PolicyKind.TASK_AWARE_FULL, 42, replay)
    assert summary.completed_tasks == 10
    assert summary.output_tokens_per_sec > 0.0
    assert summary.kv_cache_hit_rate_pct > 25.0


def test_sim_replica_http_app_endpoints() -> None:
    import importlib.util

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "run_sim_cluster.py"
    spec = importlib.util.spec_from_file_location("run_sim_cluster", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    clock = RealClock()
    backend = DesSimBackend(DesSimConfig(backend_id="sim-http-0", total_kv_blocks=128), clock=clock)
    app = mod.build_sim_replica_app(backend, model_name="Qwen/Qwen3-0.6B")
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["backend_id"] == "sim-http-0"

    r_chat = client.post(
        "/v1/chat/completions",
        json={
            "model": "Qwen/Qwen3-0.6B",
            "messages": [{"role": "user", "content": "Hello test prompt"}],
            "max_tokens": 4,
            "stream": False,
        },
    )
    assert r_chat.status_code == 200
    assert r_chat.json()["usage"]["completion_tokens"] == 4

    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    assert "vllm:kv_cache_usage_perc" in r_metrics.text
