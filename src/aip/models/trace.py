from pydantic import BaseModel, Field

from aip.models.domain import NodeRole


class TraceNode(BaseModel):
    """Single LLM call node inside a recorded or synthetic agentic DAG."""

    node_id: str
    parent_ids: list[str] = Field(default_factory=list)
    role: NodeRole = NodeRole.SINGLE
    shared_prefix_id: str = "default"
    prompt_tokens: int = Field(gt=0)
    prefix_reuse_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(gt=0)
    think_or_tool_wait_ms: float = Field(default=0.0, ge=0.0)
    external_block_hashes: list[int] | None = Field(default=None)
    is_reasoning_heavy: bool = Field(default=False)
    tool_resource_cost: float = Field(default=0.0, ge=0.0)


class AgentTrace(BaseModel):
    """Reproducible multi-turn / multi-agent DAG trace schema."""

    schema_version: str = "1.0"
    trace_id: str
    tenant_id: str = "default"
    task_id: str
    task_slo_ms: float | None = Field(default=None, gt=0.0)
    nodes: list[TraceNode] = Field(min_length=1)


class TraceEvent(BaseModel):
    """Observed runtime span emitted by TraceCollector during replay or live serving."""

    event_ts_ms: float
    event_type: str
    tenant_id: str
    session_id: str
    task_id: str
    node_id: str
    request_id: str
    backend_id: str | None = None
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)
