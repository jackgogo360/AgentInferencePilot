from enum import StrEnum

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AdmissionMode(StrEnum):
    """Overload handling mode in the admission controller."""

    STRICT_SLO = "strict_slo"
    BEST_EFFORT = "best_effort"


class PolicyKind(StrEnum):
    """Supported end-to-end scheduling policy presets."""

    ROUND_ROBIN = "round_robin"
    SHORTEST_QUEUE = "shortest_queue"
    CACHE_AWARE_ONLY = "cache_aware_only"
    THUNDER_AGENT_SESSION = "thunder_agent_session"
    TASK_AWARE_FULL = "task_aware_full"


class BackendKind(StrEnum):
    """Supported inference backend transport types."""

    DES_SIM = "sim"
    HTTP_OPENAI = "http"


class AIPSettings(BaseSettings):
    """Runtime configuration for AgentInferencePilot control and data planes."""

    model_config = SettingsConfigDict(
        env_prefix="AIP_",
        env_file=".env",
        extra="ignore",
    )

    host: str = "0.0.0.0"
    port: int = 8080
    policy: PolicyKind = PolicyKind.TASK_AWARE_FULL
    admission_mode: AdmissionMode = AdmissionMode.STRICT_SLO
    backend_type: BackendKind = BackendKind.DES_SIM
    backend_urls: list[str] = Field(
        default_factory=lambda: ["http://127.0.0.1:8101", "http://127.0.0.1:8102"]
    )
    default_backend_kv_blocks: int = Field(default=1024, ge=16)
    served_model_name: str = "Qwen/Qwen3-0.6B"
    tokenizer_model: str | None = None

    # KV cache block alignment (matches vLLM default 16 tokens/block)
    kv_block_size_tokens: int = Field(default=16, ge=1)

    # Cardea-inspired AIMD KV watermark bounds
    kv_watermark_init: float = Field(default=0.88, gt=0.1, le=0.98)
    kv_watermark_min: float = Field(default=0.68, gt=0.1, le=0.95)
    kv_watermark_max: float = Field(default=0.94, gt=0.1, le=0.99)
    telemetry_poll_interval_ms: int = Field(default=200, ge=20)
    max_backend_inflight: int = Field(default=8, ge=1)
    enable_tool_wait_backfill: bool = True
    slo_reject_grace_ratio: float = Field(default=1.08, ge=1.0, le=1.5)
    dispatch_reroute_wait_ms: float = Field(default=350.0, ge=0.0)
    tenant_cost_half_life_ms: float = Field(default=30_000.0, gt=0.0)
    max_tenant_kv_share: float = Field(default=0.75, gt=0.1, le=1.0)

    # Gray-failure slow-node circuit breaker and resilience options
    enable_gray_circuit_breaker: bool = True
    gray_failure_ttft_ratio: float = Field(default=3.0, gt=1.2)
    gray_breaker_cooldown_ms: float = Field(default=2_000.0, gt=50.0)
    enable_partial_prefix_resume: bool = False

    # Pre-tool KV offload/prefetch hints and wave calibration
    enable_tool_wait_offload_hint: bool = True
    offload_tool_wait_threshold_ms: float = Field(default=1_500.0, ge=0.0)

    # Disaggregated Prefill-Decode (P/D) and heterogeneous routing
    enable_pd_disaggregation: bool = False
    kv_transfer_base_ms: float = Field(default=4.0, ge=0.0)
    kv_transfer_ms_per_block: float = Field(default=0.35, ge=0.0)
    backend_roles: dict[str, str] = Field(default_factory=dict)
    backend_compute_scales: dict[str, float] = Field(default_factory=dict)

    # Kubernetes EndpointSlice cluster discovery
    discovery_mode: str = Field(default="static", pattern=r"^(static|k8s_endpointslice)$")
    k8s_namespace: str = "default"
    k8s_service_name: str = ""
    k8s_label_selector: str = ""
    k8s_api_server: str = ""
    discovery_poll_interval_ms: int = Field(default=2_000, ge=100)

    # Multi-control-plane shared state synchronization
    shared_state_backend: str = Field(default="memory", pattern=r"^(memory|redis)$")
    redis_url: str = "redis://127.0.0.1:6379/0"
    control_plane_id: str = ""
