from pathlib import Path

from aip.config import AdmissionMode, AIPSettings, PolicyKind
from aip.models import (
    AgentTrace,
    BackendHealth,
    BackendSnapshot,
    NodeRole,
)


def test_backend_snapshot_kv_ratio() -> None:
    snap = BackendSnapshot(
        backend_id="vllm-sim-0",
        health=BackendHealth.HEALTHY,
        total_kv_blocks=1000,
        used_kv_blocks=750,
        running_requests=4,
        waiting_requests=1,
    )
    assert snap.kv_usage_ratio == 0.75


def test_sample_trace_loads_cleanly() -> None:
    trace_path = Path(__file__).resolve().parents[2] / "traces/samples/multi_agent_fanout.jsonl"
    raw_line = trace_path.read_text(encoding="utf-8").splitlines()[0]
    trace = AgentTrace.model_validate_json(raw_line)
    assert trace.task_id == "task-001"
    assert [n.role for n in trace.nodes] == [
        NodeRole.PLANNER,
        NodeRole.WORKER,
        NodeRole.WORKER,
        NodeRole.AGGREGATOR,
    ]


def test_settings_defaults() -> None:
    cfg = AIPSettings()
    assert cfg.policy == PolicyKind.TASK_AWARE_FULL
    assert cfg.admission_mode == AdmissionMode.STRICT_SLO
    assert cfg.kv_block_size_tokens == 16
