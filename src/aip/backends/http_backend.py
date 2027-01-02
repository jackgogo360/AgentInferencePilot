import re
import time
from collections.abc import AsyncIterator

import httpx
import orjson

from aip.interfaces import BackendCompletion, BackendRequest, StreamChunk
from aip.models import BackendHealth, BackendPoolRole, BackendSnapshot

_METRIC_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([0-9eE.+_-]+)$"
)
_NUM_GPU_BLOCKS_LABEL_RE = re.compile(r'num_(?:gpu_blocks|blocks_gpu)="(\d+)"')


class HttpOpenAIBackend:
    """HTTP streaming & Prometheus telemetry adapter for vLLM and llm-d-inference-sim."""

    def __init__(
        self,
        backend_id: str,
        base_url: str,
        default_total_kv_blocks: int = 2048,
        timeout_s: float = 180.0,
        inject_stream_usage: bool = True,
        pool_role: BackendPoolRole = BackendPoolRole.COLOCATED,
        compute_scale: float = 1.0,
    ) -> None:
        self.backend_id = backend_id
        self.base_url = base_url.rstrip("/")
        self._default_total_kv_blocks = default_total_kv_blocks
        self._inject_stream_usage = inject_stream_usage
        self.pool_role = pool_role
        self.compute_scale = max(0.25, compute_scale)
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout_s, connect=5.0),
        )
        self._last_preemption_total = 0
        self._last_poll_s = time.monotonic()

    async def close(self) -> None:
        await self._client.aclose()

    def _prepare_stream_body(self, raw_body: bytes) -> bytes:
        if not self._inject_stream_usage or b"stream_options" in raw_body:
            return raw_body
        try:
            payload = orjson.loads(raw_body)
        except orjson.JSONDecodeError:
            return raw_body
        if isinstance(payload, dict) and payload.get("stream"):
            payload["stream_options"] = {"include_usage": True}
            return orjson.dumps(payload)
        return raw_body

    def _build_headers(self, req: BackendRequest) -> dict[str, str]:
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "X-AIP-Pool-Role": self.pool_role.value,
        }
        if req.remote_kv_source:
            headers["X-AIP-Prefill-Backend"] = req.remote_kv_source
        if req.extra_headers:
            headers.update(req.extra_headers)
        return headers

    async def generate_stream(self, req: BackendRequest) -> AsyncIterator[StreamChunk]:
        headers = self._build_headers(req)
        body_bytes = self._prepare_stream_body(req.raw_body)
        first_seen = False
        generated_tokens = 0
        cached_tokens = 0

        async with self._client.stream(
            "POST",
            "/v1/chat/completions",
            content=body_bytes,
            headers=headers,
        ) as resp:
            resp.raise_for_status()
            async for raw_line in resp.aiter_lines():
                if not raw_line:
                    continue
                line_bytes = raw_line.encode("utf-8") + b"\n\n"
                if raw_line == "data: [DONE]":
                    yield StreamChunk(
                        raw_bytes=line_bytes,
                        is_first_token=False,
                        is_finished=True,
                        cached_prefix_tokens=cached_tokens,
                        generated_tokens=generated_tokens,
                    )
                    break

                if raw_line.startswith("data: "):
                    try:
                        payload = orjson.loads(raw_line[6:])
                    except orjson.JSONDecodeError:
                        yield StreamChunk(raw_bytes=line_bytes)
                        continue

                    usage = payload.get("usage")
                    if isinstance(usage, dict):
                        details = usage.get("prompt_tokens_details")
                        if isinstance(details, dict) and details.get("cached_tokens") is not None:
                            cached_tokens = int(details["cached_tokens"])
                        if usage.get("completion_tokens") is not None:
                            generated_tokens = max(
                                generated_tokens, int(usage["completion_tokens"])
                            )

                    choices = payload.get("choices") or []
                    is_first = False
                    if choices:
                        delta = choices[0].get("delta") or {}
                        if (
                            delta.get("content")
                            or delta.get("reasoning_content")
                            or delta.get("tool_calls")
                        ):
                            generated_tokens += 1
                            if not first_seen:
                                first_seen = True
                                is_first = True

                    yield StreamChunk(
                        raw_bytes=line_bytes,
                        is_first_token=is_first,
                        is_finished=False,
                        cached_prefix_tokens=cached_tokens,
                        generated_tokens=generated_tokens,
                    )

    async def complete(self, req: BackendRequest) -> BackendCompletion:
        headers = self._build_headers(req)
        resp = await self._client.post(
            "/v1/chat/completions",
            content=req.raw_body,
            headers=headers,
        )
        resp.raise_for_status()
        raw = resp.content

        prompt_tokens = req.prompt_tokens
        cached_tokens = 0
        generated_tokens = 0
        try:
            payload = orjson.loads(raw)
            usage = payload.get("usage")
            if isinstance(usage, dict):
                if usage.get("prompt_tokens") is not None:
                    prompt_tokens = int(usage["prompt_tokens"])
                if usage.get("completion_tokens") is not None:
                    generated_tokens = int(usage["completion_tokens"])
                details = usage.get("prompt_tokens_details")
                if isinstance(details, dict) and details.get("cached_tokens") is not None:
                    cached_tokens = int(details["cached_tokens"])
        except orjson.JSONDecodeError:
            pass

        return BackendCompletion(
            raw_bytes=raw,
            prompt_tokens=prompt_tokens,
            cached_prefix_tokens=cached_tokens,
            generated_tokens=generated_tokens,
        )

    async def get_snapshot(self) -> BackendSnapshot:
        try:
            resp = await self._client.get("/metrics", timeout=2.0)
            resp.raise_for_status()
        except Exception:
            return BackendSnapshot(
                backend_id=self.backend_id,
                health=BackendHealth.UNHEALTHY,
                total_kv_blocks=self._default_total_kv_blocks,
                used_kv_blocks=0,
                running_requests=0,
                waiting_requests=0,
            )

        kv_ratio = 0.0
        total_blocks = self._default_total_kv_blocks
        running = 0
        waiting = 0
        preemptions = 0
        prefix_hits = 0
        prefix_queries = 0

        for line in resp.text.splitlines():
            if not line or line.startswith("#"):
                continue
            match = _METRIC_LINE_RE.match(line.strip())
            if not match:
                continue
            name, labels, raw_val = match.groups()
            val = float(raw_val)
            if name in ("vllm:gpu_cache_usage_perc", "vllm:kv_cache_usage_perc"):
                kv_ratio = max(0.0, min(1.0, val))
            elif name in ("vllm:num_blocks_gpu", "vllm:num_gpu_blocks") and val > 0:
                total_blocks = int(val)
                self._default_total_kv_blocks = total_blocks
            elif name == "vllm:cache_config_info" and labels:
                blk_match = _NUM_GPU_BLOCKS_LABEL_RE.search(labels)
                if blk_match:
                    parsed_blocks = int(blk_match.group(1))
                    if parsed_blocks > 0:
                        total_blocks = parsed_blocks
                        self._default_total_kv_blocks = total_blocks
            elif name == "vllm:num_requests_running":
                running = int(val)
            elif name == "vllm:num_requests_waiting":
                waiting = int(val)
            elif name in ("vllm:num_preemptions", "vllm:num_preemptions_total"):
                preemptions = int(val)
            elif name in ("vllm:prefix_cache_hits", "vllm:prefix_cache_hits_total"):
                prefix_hits = int(val)
            elif name in ("vllm:prefix_cache_queries", "vllm:prefix_cache_queries_total"):
                prefix_queries = int(val)

        now_s = time.monotonic()
        dt_s = max(0.05, now_s - self._last_poll_s)
        delta_preemptions = max(0, preemptions - self._last_preemption_total)
        self._last_preemption_total = preemptions
        self._last_poll_s = now_s
        used_blocks = int(kv_ratio * total_blocks)

        return BackendSnapshot(
            backend_id=self.backend_id,
            health=BackendHealth.HEALTHY,
            pool_role=self.pool_role,
            compute_scale=self.compute_scale,
            total_kv_blocks=total_blocks,
            used_kv_blocks=used_blocks,
            running_requests=running,
            waiting_requests=waiting,
            preemption_count_total=preemptions,
            preemption_rate_per_sec=delta_preemptions / dt_s,
            prefix_cache_hits_total=prefix_hits,
            prefix_cache_queries_total=prefix_queries,
        )

    async def health_check(self) -> bool:
        try:
            resp = await self._client.get("/health", timeout=2.0)
            return resp.status_code == 200
        except Exception:
            return False
