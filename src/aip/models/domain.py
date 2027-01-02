from enum import StrEnum

from pydantic import BaseModel, Field


class NodeRole(StrEnum):
    """Logical role of a request node within an agentic workflow DAG."""

    SINGLE = "single"
    PLANNER = "planner"
    WORKER = "worker"
    AGGREGATOR = "aggregator"


class TaskStatus(StrEnum):
    """Lifecycle status of an agentic task."""

    PENDING_ADMISSION = "pending_admission"
    READY = "ready"
    RUNNING_LLM = "running_llm"
    WAITING_TOOL = "waiting_tool"
    COMPLETED = "completed"
    REJECTED = "rejected"
    FAILED = "failed"
    CANCELLED = "cancelled"


class BackendHealth(StrEnum):
    """Health state of an inference engine replica."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    DRAINING = "draining"
    UNHEALTHY = "unhealthy"


class InferenceRequestMeta(BaseModel):
    """Lightweight metadata extracted at ingress without copying full payloads."""

    request_id: str
    tenant_id: str = "default"
    session_id: str
    task_id: str
    node_id: str
    parent_node_ids: list[str] = Field(default_factory=list)
    node_role: NodeRole = NodeRole.SINGLE
    priority_class: str = "standard"
    prompt_token_count: int = Field(ge=0)
    max_output_tokens: int = Field(default=512, ge=1)
    prefix_block_hashes: list[int] = Field(default_factory=list)
    arrival_ts_ms: float = Field(ge=0.0)
    task_deadline_ts_ms: float | None = None
    expected_fanout: int = Field(default=0, ge=0)
    completed_siblings: int = Field(default=0, ge=0)
    total_siblings: int = Field(default=0, ge=0)
    barrier_wait_ms: float = Field(default=0.0, ge=0.0)
    expected_tool_wait_ms: float = Field(default=0.0, ge=0.0)
    tool_queue_depth: int = Field(default=0, ge=0)


class TaskWorkingSet(BaseModel):
    """Predicted and active KV-cache footprint for an in-flight agentic task."""

    task_id: str
    tenant_id: str
    status: TaskStatus = TaskStatus.PENDING_ADMISSION
    admitted: bool = False
    active_kv_blocks: int = Field(default=0, ge=0)
    retained_prefix_blocks: int = Field(default=0, ge=0)
    predicted_peak_blocks: int = Field(default=0, ge=0)
    remaining_critical_turns: int = Field(default=1, ge=0)
    expected_tool_ready_ts_ms: float | None = None
    offload_eligible: bool = False
    completed_siblings: int = Field(default=0, ge=0)
    total_siblings: int = Field(default=0, ge=0)
    barrier_pressure: float = Field(default=0.0, ge=0.0)


class BackendPoolRole(StrEnum):
    """Execution pool role for homogeneous or disaggregated P/D backends."""

    COLOCATED = "colocated"
    PREFILL = "prefill"
    DECODE = "decode"


class BackendSnapshot(BaseModel):
    """Point-in-time capacity and telemetry snapshot from an inference backend."""

    backend_id: str
    health: BackendHealth = BackendHealth.HEALTHY
    pool_role: BackendPoolRole = BackendPoolRole.COLOCATED
    compute_scale: float = Field(default=1.0, gt=0.0)
    total_kv_blocks: int = Field(gt=0)
    used_kv_blocks: int = Field(ge=0)
    running_requests: int = Field(ge=0)
    waiting_requests: int = Field(ge=0)
    active_decode_tokens: int = Field(default=0, ge=0)
    preemption_count_total: int = Field(default=0, ge=0)
    preemption_rate_per_sec: float = Field(default=0.0, ge=0.0)
    prefix_cache_hits_total: int = Field(default=0, ge=0)
    prefix_cache_queries_total: int = Field(default=0, ge=0)
    avg_ttft_ms: float = Field(default=0.0, ge=0.0)
    avg_tpot_ms: float = Field(default=0.0, ge=0.0)

    @property
    def kv_usage_ratio(self) -> float:
        return self.used_kv_blocks / self.total_kv_blocks

    @property
    def engine_prefix_hit_rate(self) -> float:
        if self.prefix_cache_queries_total <= 0:
            return 0.0
        return self.prefix_cache_hits_total / self.prefix_cache_queries_total


class DispatchLease(BaseModel):
    """Lease token representing an admitted and routed inference dispatch."""

    lease_id: str
    request_id: str
    task_id: str
    tenant_id: str
    backend_id: str
    prefill_backend_id: str | None = None
    estimated_kv_transfer_ms: float = Field(default=0.0, ge=0.0)
    reserved_kv_blocks: int = Field(default=0, ge=0)
    issued_ts_ms: float


class SchedulingDecision(BaseModel):
    """Result returned by SchedulerDecisionService to the data plane."""

    admitted: bool
    lease: DispatchLease | None = None
    reject_reason: str | None = None
    queue_wait_ms: float = Field(default=0.0, ge=0.0)
    scheduler_overhead_ms: float = Field(default=0.0, ge=0.0)


class RequestOutcome(BaseModel):
    """Execution summary reported back when an inference call terminates."""

    request_id: str
    backend_id: str
    success: bool
    prompt_tokens: int = Field(default=0, ge=0)
    cached_prefix_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    ttft_ms: float = Field(default=0.0, ge=0.0)
    tpot_ms: float = Field(default=0.0, ge=0.0)
    e2e_latency_ms: float = Field(default=0.0, ge=0.0)
    preempted_count: int = Field(default=0, ge=0)
    recomputed_tokens: int = Field(default=0, ge=0)
    error_message: str | None = None
