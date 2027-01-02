from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Protocol

from aip.models import (
    BackendSnapshot,
    DispatchLease,
    InferenceRequestMeta,
    RequestOutcome,
    SchedulingDecision,
    TaskWorkingSet,
    TraceEvent,
)


@dataclass(slots=True)
class BackendRequest:
    """Normalized request payload sent from Data Plane to an InferenceBackend."""

    request_id: str
    raw_body: bytes
    prompt_tokens: int
    max_output_tokens: int
    prefix_block_hashes: list[int]
    stream: bool = True
    extra_headers: dict[str, str] | None = None
    remote_kv_source: str | None = None
    kv_transfer_ms: float = 0.0


@dataclass(slots=True)
class StreamChunk:
    """Single streamed token/SSE chunk yielded by an InferenceBackend."""

    raw_bytes: bytes
    is_first_token: bool = False
    is_finished: bool = False
    cached_prefix_tokens: int = 0
    generated_tokens: int = 0
    preempted_count: int = 0
    recomputed_tokens: int = 0


@dataclass(slots=True)
class BackendCompletion:
    """Full non-streaming OpenAI chat completion response returned by a backend."""

    raw_bytes: bytes
    prompt_tokens: int = 0
    cached_prefix_tokens: int = 0
    generated_tokens: int = 0
    preempted_count: int = 0
    recomputed_tokens: int = 0


class SchedulerDecisionService(Protocol):
    """Control-plane scheduling boundary decoupled from HTTP/SSE forwarding."""

    async def acquire_schedule(self, meta: InferenceRequestMeta) -> SchedulingDecision:
        """Admit, prioritize, and route a request, returning a dispatch lease."""
        ...

    async def release_schedule(
        self, lease: DispatchLease, outcome: RequestOutcome
    ) -> None:
        """Release resources associated with a completed or aborted dispatch."""
        ...


class AdmissionPolicy(Protocol):
    """Task-level admission control and multi-tenant queueing gate."""

    async def admit_or_wait(
        self,
        meta: InferenceRequestMeta,
        working_set: TaskWorkingSet,
        snapshots: Sequence[BackendSnapshot],
    ) -> bool:
        """Return True if admitted; False if rejected under load shedding."""
        ...


class RoutingPolicy(Protocol):
    """Selects the optimal healthy backend instance for an admitted request."""

    def select_backend(
        self,
        meta: InferenceRequestMeta,
        snapshots: Sequence[BackendSnapshot],
    ) -> str:
        """Return chosen backend_id."""
        ...


class InferenceBackend(Protocol):
    """Unified execution backend abstraction (DES simulator, HTTP sim, or vLLM)."""

    backend_id: str

    def generate_stream(self, req: BackendRequest) -> AsyncIterator[StreamChunk]:
        """Execute streaming inference and yield SSE chunks."""
        ...

    async def complete(self, req: BackendRequest) -> BackendCompletion:
        """Execute non-streaming inference and return full JSON completion body."""
        ...

    async def get_snapshot(self) -> BackendSnapshot:
        """Return current KV usage, queue depth, and preemption telemetry."""
        ...

    async def health_check(self) -> bool:
        """Probe backend liveness."""
        ...


class TraceSink(Protocol):
    """Async sink for emitting structured trace spans."""

    async def emit(self, event: TraceEvent) -> None:
        """Record a single trace event."""
        ...
