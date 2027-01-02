from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from aip.admission import TaskAwareAdmissionController
from aip.backends import DesSimBackend, DesSimConfig
from aip.benchmark import TraceReplayer
from aip.clock import RealClock, VirtualClock
from aip.collector.kv_events import KVBlockEvent, KVEventKind
from aip.config import AdmissionMode, AIPSettings, BackendKind, PolicyKind
from aip.discovery import (
    BackendEndpoint,
    InMemorySharedStateStore,
    K8sEndpointSliceDiscovery,
    RedisSharedStateStore,
    parse_endpoint_slices,
)
from aip.graph import compute_synthetic_prefix_hashes
from aip.interfaces import BackendCompletion, BackendRequest, InferenceBackend, StreamChunk
from aip.main import create_app
from aip.models import (
    AgentTrace,
    BackendHealth,
    BackendPoolRole,
    BackendSnapshot,
    InferenceRequestMeta,
    NodeRole,
    RequestOutcome,
    TraceNode,
)
from aip.router import CacheAwareRouter
from aip.scheduler import build_scheduler_for_policy


class _FakeHttpBackend:
    """Lightweight backend double recording endpoint lifecycle and P/D calls."""

    def __init__(self, endpoint: BackendEndpoint) -> None:
        self.backend_id = endpoint.backend_id
        self.base_url = endpoint.base_url
        self.pool_role = endpoint.pool_role
        self.compute_scale = endpoint.compute_scale
        self.health = endpoint.target_health
        self.closed = False

    def set_health(self, health: BackendHealth) -> None:
        self.health = health

    async def generate_stream(self, req: BackendRequest) -> AsyncIterator[StreamChunk]:
        _ = req
        yield StreamChunk(
            raw_bytes=b'data: {"choices":[]}\n\n',
            is_first_token=True,
            generated_tokens=4,
        )
        yield StreamChunk(raw_bytes=b"data: [DONE]\n\n", is_finished=True, generated_tokens=4)

    async def complete(self, req: BackendRequest) -> BackendCompletion:
        _ = req
        return BackendCompletion(
            raw_bytes=b"{}",
            prompt_tokens=req.prompt_tokens,
            generated_tokens=req.max_output_tokens,
        )

    async def get_snapshot(self) -> BackendSnapshot:
        return BackendSnapshot(
            backend_id=self.backend_id,
            health=self.health,
            pool_role=self.pool_role,
            compute_scale=self.compute_scale,
            total_kv_blocks=512,
            used_kv_blocks=32,
            running_requests=0,
            waiting_requests=0,
        )

    async def health_check(self) -> bool:
        return self.health != BackendHealth.UNHEALTHY

    async def close(self) -> None:
        self.closed = True


class _MiniResp2Server:
    """Minimal in-process asyncio RESP2 server for testing RedisSharedStateStore."""

    def __init__(self) -> None:
        self.kv: dict[str, tuple[bytes, float | None]] = {}
        self.sets: dict[str, set[str]] = {}
        self.lists: dict[str, list[bytes]] = {}
        self.counters: dict[str, int] = {}
        self.password: str | None = "secret"
        self.server: asyncio.Server | None = None
        self.port: int = 0

    async def start(self) -> int:
        self.server = await asyncio.start_server(self._handle_client, "127.0.0.1", 0)
        sock = self.server.sockets[0]
        self.port = int(sock.getsockname()[1])
        return self.port

    async def stop(self) -> None:
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()
            self.server = None

    def _is_expired(self, key: str) -> bool:
        entry = self.kv.get(key)
        if entry is None:
            return True
        _, exp = entry
        if exp is not None and time.monotonic() >= exp:
            del self.kv[key]
            return True
        return False

    @staticmethod
    def _bulk(val: bytes | None) -> bytes:
        if val is None:
            return b"$-1\r\n"
        return f"${len(val)}\r\n".encode("ascii") + val + b"\r\n"

    @classmethod
    def _array(cls, items: list[bytes | None]) -> bytes:
        out = [f"*{len(items)}\r\n".encode("ascii")]
        for item in items:
            out.append(cls._bulk(item))
        return b"".join(out)

    async def _read_command(self, reader: asyncio.StreamReader) -> list[bytes] | None:
        header = await reader.readline()
        if not header:
            return None
        if not header.startswith(b"*"):
            return None
        n = int(header[1:].strip())
        parts: list[bytes] = []
        for _ in range(n):
            len_line = await reader.readline()
            length = int(len_line[1:].strip())
            data = await reader.readexactly(length + 2)
            parts.append(data[:-2])
        return parts

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            while True:
                parts = await self._read_command(reader)
                if parts is None:
                    break
                cmd = parts[0].decode("ascii").upper()
                args = parts[1:]

                if cmd == "PING":
                    writer.write(b"+PONG\r\n")
                elif cmd == "AUTH":
                    pw = args[-1].decode("utf-8")
                    if self.password and pw != self.password:
                        writer.write(b"-WRONGPASS invalid password\r\n")
                    else:
                        writer.write(b"+OK\r\n")
                elif cmd == "SELECT":
                    writer.write(b"+OK\r\n")
                elif cmd == "SET":
                    key = args[0].decode("utf-8")
                    val = args[1]
                    exp: float | None = None
                    if len(args) >= 4 and args[2].decode("ascii").upper() == "PX":
                        exp = time.monotonic() + (int(args[3]) / 1000.0)
                    self.kv[key] = (val, exp)
                    writer.write(b"+OK\r\n")
                elif cmd == "GET":
                    key = args[0].decode("utf-8")
                    if key in self.counters:
                        writer.write(self._bulk(str(self.counters[key]).encode("ascii")))
                    elif self._is_expired(key):
                        writer.write(b"$-1\r\n")
                    else:
                        writer.write(self._bulk(self.kv[key][0]))
                elif cmd == "DEL":
                    removed = 0
                    for a in args:
                        k = a.decode("utf-8")
                        if k in self.kv:
                            del self.kv[k]
                            removed += 1
                    writer.write(f":{removed}\r\n".encode("ascii"))
                elif cmd == "MGET":
                    vals: list[bytes | None] = []
                    for a in args:
                        k = a.decode("utf-8")
                        vals.append(None if self._is_expired(k) else self.kv[k][0])
                    writer.write(self._array(vals))
                elif cmd == "SADD":
                    skey = args[0].decode("utf-8")
                    s = self.sets.setdefault(skey, set())
                    added = 0
                    for a in args[1:]:
                        m = a.decode("utf-8")
                        if m not in s:
                            s.add(m)
                            added += 1
                    writer.write(f":{added}\r\n".encode("ascii"))
                elif cmd == "SREM":
                    skey = args[0].decode("utf-8")
                    s = self.sets.setdefault(skey, set())
                    removed = 0
                    for a in args[1:]:
                        m = a.decode("utf-8")
                        if m in s:
                            s.remove(m)
                            removed += 1
                    writer.write(f":{removed}\r\n".encode("ascii"))
                elif cmd == "SMEMBERS":
                    skey = args[0].decode("utf-8")
                    members = sorted(self.sets.get(skey, set()))
                    writer.write(self._array([m.encode("utf-8") for m in members]))
                elif cmd == "INCR":
                    key = args[0].decode("utf-8")
                    self.counters[key] = self.counters.get(key, 0) + 1
                    writer.write(f":{self.counters[key]}\r\n".encode("ascii"))
                elif cmd == "RPUSH":
                    lkey = args[0].decode("utf-8")
                    lst = self.lists.setdefault(lkey, [])
                    lst.extend(args[1:])
                    writer.write(f":{len(lst)}\r\n".encode("ascii"))
                elif cmd == "LRANGE":
                    lkey = args[0].decode("utf-8")
                    lst = self.lists.get(lkey, [])
                    start = int(args[1])
                    stop = int(args[2])
                    if stop < 0:
                        stop = len(lst) + stop
                    sliced = lst[start : stop + 1] if lst else []
                    writer.write(self._array(list(sliced)))
                elif cmd == "LTRIM":
                    lkey = args[0].decode("utf-8")
                    lst = self.lists.get(lkey, [])
                    if lst:
                        start = int(args[1])
                        stop = int(args[2])
                        if start < 0:
                            start = max(0, len(lst) + start)
                        if stop < 0:
                            stop = len(lst) + stop
                        self.lists[lkey] = lst[start : stop + 1]
                    writer.write(b"+OK\r\n")
                else:
                    writer.write(f"-ERR unsupported command {cmd}\r\n".encode("ascii"))
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionResetError, EOFError):
            pass
        finally:
            writer.close()


async def test_heterogeneous_compute_scale_des_and_router() -> None:
    clock = VirtualClock()
    slow = DesSimBackend(
        DesSimConfig(backend_id="a10-slow", compute_scale=0.5, prefill_tokens_per_sec=10_000.0),
        clock=clock,
    )
    fast = DesSimBackend(
        DesSimConfig(backend_id="h100-fast", compute_scale=2.0, prefill_tokens_per_sec=10_000.0),
        clock=clock,
    )

    async def _run_once(backend: DesSimBackend) -> tuple[float, float]:
        t0 = clock.now_ms()
        first_ms: float | None = None
        async for chunk in backend.generate_stream(
            BackendRequest(
                request_id=f"r-{backend.backend_id}",
                raw_body=b"{}",
                prompt_tokens=600,
                max_output_tokens=16,
                prefix_block_hashes=[1, 2, 3],
            )
        ):
            if chunk.is_first_token and first_ms is None:
                first_ms = clock.now_ms()
        assert first_ms is not None
        return first_ms - t0, clock.now_ms() - t0

    async def _run_both() -> tuple[tuple[float, float], tuple[float, float]]:
        r1 = await _run_once(slow)
        r2 = await _run_once(fast)
        return r1, r2

    (slow_ttft, slow_e2e), (fast_ttft, fast_e2e) = await clock.run(_run_both())
    assert fast_ttft < slow_ttft
    assert fast_e2e < slow_e2e

    router = CacheAwareRouter(block_size=16, clock=clock)
    meta = InferenceRequestMeta(
        request_id="req-het",
        tenant_id="t1",
        session_id="s1",
        task_id="task-het",
        node_id="n0",
        prompt_token_count=512,
        max_output_tokens=64,
        prefix_block_hashes=[],
        arrival_ts_ms=clock.now_ms(),
    )
    snaps = [await slow.get_snapshot(), await fast.get_snapshot()]
    assert router.select_backend(meta, snaps) == "h100-fast"


def test_pd_disaggregated_routing_cost_tradeoff() -> None:
    clock = RealClock()
    router = CacheAwareRouter(
        block_size=16,
        clock=clock,
        enable_pd_disaggregation=True,
        kv_transfer_base_ms=4.0,
        kv_transfer_ms_per_block=0.35,
    )
    p0 = BackendSnapshot(
        backend_id="prefill-0",
        pool_role=BackendPoolRole.PREFILL,
        compute_scale=2.0,
        total_kv_blocks=1024,
        used_kv_blocks=100,
        running_requests=0,
        waiting_requests=0,
    )
    d0 = BackendSnapshot(
        backend_id="decode-0",
        pool_role=BackendPoolRole.DECODE,
        compute_scale=1.0,
        total_kv_blocks=1024,
        used_kv_blocks=320,
        running_requests=2,
        waiting_requests=0,
        active_decode_tokens=14_000,
    )
    c0 = BackendSnapshot(
        backend_id="coloc-0",
        pool_role=BackendPoolRole.COLOCATED,
        compute_scale=1.0,
        total_kv_blocks=1024,
        used_kv_blocks=320,
        running_requests=2,
        waiting_requests=0,
        active_decode_tokens=14_000,
    )

    # Short prompt favors direct colocated execution to avoid KV transfer fixed overhead
    short_meta = InferenceRequestMeta(
        request_id="short-req",
        tenant_id="t1",
        session_id="s-short",
        task_id="task-short",
        node_id="n0",
        prompt_token_count=96,
        max_output_tokens=32,
        prefix_block_hashes=[11, 12],
        arrival_ts_ms=clock.now_ms(),
    )
    prefill_short, decode_short, xfer_short = router.select_pd_pair(short_meta, [p0, d0, c0])
    assert prefill_short is None
    assert decode_short == "coloc-0"
    assert xfer_short == 0.0

    # Long uncached prompt wins by offloading prefill onto fast prefill-0 + transferring to decode
    long_hashes = list(range(100, 228))
    long_meta = InferenceRequestMeta(
        request_id="long-req",
        tenant_id="t1",
        session_id="s-long",
        task_id="task-long",
        node_id="n0",
        prompt_token_count=2048,
        max_output_tokens=64,
        prefix_block_hashes=long_hashes,
        arrival_ts_ms=clock.now_ms(),
    )
    prefill_long, decode_long, xfer_long = router.select_pd_pair(long_meta, [p0, d0, c0])
    assert prefill_long == "prefill-0"
    assert decode_long in ("decode-0", "coloc-0")
    assert xfer_long > 4.0

    # When decode-0 already caches almost the entire prefix, skip transfer & run direct on decode-0
    router.apply_kv_events(
        [
            KVBlockEvent(
                backend_id="decode-0",
                event_kind=KVEventKind.BLOCK_STORED,
                block_hashes=long_hashes,
                timestamp_ms=clock.now_ms(),
            )
        ]
    )
    prefill_warm, decode_warm, xfer_warm = router.select_pd_pair(long_meta, [p0, d0])
    assert prefill_warm is None
    assert decode_warm == "decode-0"
    assert xfer_warm == 0.0


async def test_pd_disaggregated_e2e_des_replayer() -> None:
    clock = VirtualClock()
    p0 = DesSimBackend(
        DesSimConfig(
            backend_id="prefill-0",
            pool_role=BackendPoolRole.PREFILL,
            compute_scale=2.0,
            total_kv_blocks=1024,
        ),
        clock=clock,
    )
    d0 = DesSimBackend(
        DesSimConfig(
            backend_id="decode-0",
            pool_role=BackendPoolRole.DECODE,
            compute_scale=1.25,
            total_kv_blocks=1024,
        ),
        clock=clock,
    )
    d1 = DesSimBackend(
        DesSimConfig(
            backend_id="decode-1",
            pool_role=BackendPoolRole.DECODE,
            compute_scale=1.25,
            total_kv_blocks=1024,
        ),
        clock=clock,
    )
    settings = AIPSettings(
        policy=PolicyKind.TASK_AWARE_FULL,
        enable_pd_disaggregation=True,
        kv_transfer_base_ms=3.0,
        kv_transfer_ms_per_block=0.2,
    )
    scheduler = build_scheduler_for_policy(
        policy_kind=PolicyKind.TASK_AWARE_FULL,
        backends={"prefill-0": p0, "decode-0": d0, "decode-1": d1},
        settings=settings,
        clock=clock,
    )
    replayer = TraceReplayer(scheduler=scheduler, clock=clock, block_size=16)

    trace = AgentTrace(
        trace_id="pd-trace",
        task_id="pd-task-1",
        tenant_id="interactive-1",
        task_slo_ms=10_000.0,
        nodes=[
            TraceNode(
                node_id="plan",
                role=NodeRole.PLANNER,
                prompt_tokens=1024,
                output_tokens=24,
                shared_prefix_id="pd-sys",
                prefix_reuse_tokens=512,
            ),
            TraceNode(
                node_id="synth",
                role=NodeRole.AGGREGATOR,
                parent_ids=["plan"],
                prompt_tokens=1280,
                output_tokens=32,
                shared_prefix_id="pd-sys",
                prefix_reuse_tokens=512,
            ),
        ],
    )
    from aip.benchmark.workloads import ScheduledTrace

    replay = await clock.run(replayer.run([ScheduledTrace(arrival_offset_ms=0.0, trace=trace)]))
    assert len(replay.tasks) == 1
    assert replay.tasks[0].completed
    assert not replay.tasks[0].failed
    # Decode replicas should hold all execution targets, never routing final decode to prefill-0
    assert all(req.backend_id in ("decode-0", "decode-1") for req in replay.requests)
    # Transferred prefix KV blocks should generate cache hits on the decode pool
    decode_snaps = [await d0.get_snapshot(), await d1.get_snapshot()]
    assert sum(s.prefix_cache_hits_total for s in decode_snaps) > 0


def test_pd_disaggregated_http_proxy_e2e() -> None:
    clock = RealClock()
    p0 = DesSimBackend(
        DesSimConfig(
            backend_id="p0",
            pool_role=BackendPoolRole.PREFILL,
            compute_scale=2.0,
            total_kv_blocks=1024,
            step_interval_ms=2.0,
        ),
        clock=clock,
    )
    d0 = DesSimBackend(
        DesSimConfig(
            backend_id="d0",
            pool_role=BackendPoolRole.DECODE,
            compute_scale=1.2,
            total_kv_blocks=1024,
            step_interval_ms=2.0,
        ),
        clock=clock,
    )
    settings = AIPSettings(
        policy=PolicyKind.TASK_AWARE_FULL,
        backend_type=BackendKind.DES_SIM,
        enable_pd_disaggregation=True,
        kv_transfer_base_ms=1.0,
        kv_transfer_ms_per_block=0.05,
        kv_block_size_tokens=16,
    )
    app = create_app(settings=settings, backends={"p0": p0, "d0": d0}, clock=clock)

    long_prompt = "agent workflow planning token " * 45
    with TestClient(app) as client:
        cluster_resp = client.get("/v1/aip/cluster")
        assert cluster_resp.status_code == 200
        cluster_json = cluster_resp.json()
        assert cluster_json["pd_disaggregation_enabled"] is True
        roles = {b["backend_id"]: b["pool_role"] for b in cluster_json["backends"]}
        assert roles == {"p0": "prefill", "d0": "decode"}

        non_stream_resp = client.post(
            "/v1/chat/completions",
            headers={"X-AIP-Task-Id": "http-pd-1", "X-AIP-Session-Id": "sess-pd-1"},
            json={
                "model": "qwen3-0.6b",
                "stream": False,
                "max_tokens": 8,
                "messages": [{"role": "user", "content": long_prompt}],
            },
        )
        assert non_stream_resp.status_code == 200
        assert non_stream_resp.headers.get("X-AIP-Backend-Id") == "d0"
        assert non_stream_resp.headers.get("X-AIP-Prefill-Backend") == "p0"

        # Second turn with a fresh uncached long prompt streaming SSE
        stream_resp = client.post(
            "/v1/chat/completions",
            headers={"X-AIP-Task-Id": "http-pd-2", "X-AIP-Session-Id": "sess-pd-2"},
            json={
                "model": "qwen3-0.6b",
                "stream": True,
                "max_tokens": 8,
                "messages": [{"role": "user", "content": "different prompt context " * 45}],
            },
        )
        assert stream_resp.status_code == 200
        assert stream_resp.headers.get("X-AIP-Backend-Id") == "d0"
        assert stream_resp.headers.get("X-AIP-Prefill-Backend") == "p0"
        assert "data: [DONE]" in stream_resp.text


async def test_k8s_endpointslice_parser_and_dynamic_reconcile() -> None:
    wave = {"step": 1}

    def _slice_payload(step: int) -> dict[str, Any]:
        if step == 1:
            return {
                "apiVersion": "discovery.k8s.io/v1",
                "kind": "EndpointSliceList",
                "items": [
                    {
                        "metadata": {
                            "name": "vllm-prefill-abc",
                            "annotations": {
                                "aip.io/pool-role": "prefill",
                                "aip.io/compute-scale": "2.0",
                            },
                        },
                        "ports": [{"name": "http", "port": 8001}],
                        "endpoints": [
                            {
                                "addresses": ["10.0.1.10"],
                                "conditions": {
                                    "ready": True,
                                    "serving": True,
                                    "terminating": False,
                                },
                                "targetRef": {"kind": "Pod", "name": "vllm-prefill-0"},
                            }
                        ],
                    },
                    {
                        "metadata": {
                            "name": "vllm-decode-def",
                            "annotations": {
                                "aip.io/pool-role": "decode",
                                "aip.io/compute-scale": "1.0",
                            },
                        },
                        "ports": [{"name": "http", "port": 8002}],
                        "endpoints": [
                            {
                                "addresses": ["10.0.2.10"],
                                "conditions": {
                                    "ready": True,
                                    "serving": True,
                                    "terminating": False,
                                },
                                "targetRef": {"kind": "Pod", "name": "vllm-decode-0"},
                            }
                        ],
                    },
                ],
            }
        if step == 2:
            return {
                "apiVersion": "discovery.k8s.io/v1",
                "kind": "EndpointSliceList",
                "items": [
                    {
                        "metadata": {
                            "name": "vllm-decode-def",
                            "annotations": {"aip.io/pool-role": "decode"},
                        },
                        "ports": [{"name": "http", "port": 8002}],
                        "endpoints": [
                            {
                                "addresses": ["10.0.2.10"],
                                "conditions": {
                                    "ready": False,
                                    "serving": True,
                                    "terminating": True,
                                },
                                "targetRef": {"kind": "Pod", "name": "vllm-decode-0"},
                            },
                            {
                                "addresses": ["10.0.2.11"],
                                "conditions": {
                                    "ready": True,
                                    "serving": True,
                                    "terminating": False,
                                },
                                "targetRef": {"kind": "Pod", "name": "vllm-decode-1"},
                            },
                        ],
                    }
                ],
            }
        return {"apiVersion": "discovery.k8s.io/v1", "kind": "EndpointSliceList", "items": []}

    parsed_w1 = parse_endpoint_slices(_slice_payload(1))
    assert [ep.backend_id for ep in parsed_w1] == ["vllm-decode-0", "vllm-prefill-0"]
    assert parsed_w1[1].pool_role == BackendPoolRole.PREFILL
    assert parsed_w1[1].compute_scale == pytest.approx(2.0)

    def _transport_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/apis/discovery.k8s.io/v1/namespaces/prod/endpointslices"
        return httpx.Response(200, json=_slice_payload(wave["step"]))

    mock_client = httpx.AsyncClient(
        base_url="http://k8s-api.local",
        transport=httpx.MockTransport(_transport_handler),
    )
    discovery = K8sEndpointSliceDiscovery(
        namespace="prod",
        service_name="vllm-workers",
        api_server="http://k8s-api.local",
        client=mock_client,
    )

    created_backends: dict[str, _FakeHttpBackend] = {}

    def _factory(ep: BackendEndpoint) -> InferenceBackend:
        b = _FakeHttpBackend(ep)
        created_backends[ep.backend_id] = b
        return b

    scheduler = build_scheduler_for_policy(
        policy_kind=PolicyKind.TASK_AWARE_FULL,
        backends={},
        discovery=discovery,
        backend_factory=_factory,
    )

    # Wave 1 adds both pods
    await scheduler.reconcile_endpoints()
    assert set(scheduler.backends.keys()) == {"vllm-prefill-0", "vllm-decode-0"}

    # Wave 2: prefill pod disappears, decode-0 transitions to terminating (DRAINING), decode-1 added
    wave["step"] = 2
    diff2 = await scheduler.reconcile_endpoints()
    assert [e.backend_id for e in diff2.added] == ["vllm-decode-1"]
    assert [e.backend_id for e in diff2.draining] == ["vllm-decode-0"]
    assert diff2.removed_ids == ["vllm-prefill-0"]
    assert created_backends["vllm-prefill-0"].closed is True
    assert set(scheduler.backends.keys()) == {"vllm-decode-0", "vllm-decode-1"}

    snaps = await scheduler.refresh_snapshots()
    health_map = {s.backend_id: s.health for s in snaps}
    assert health_map["vllm-decode-0"] == BackendHealth.DRAINING
    assert health_map["vllm-decode-1"] == BackendHealth.HEALTHY

    # Wave 3: all endpoints removed
    wave["step"] = 3
    await scheduler.reconcile_endpoints()
    assert scheduler.backends == {}
    assert created_backends["vllm-decode-0"].closed is True
    assert created_backends["vllm-decode-1"].closed is True
    await mock_client.aclose()


async def test_multi_proxy_shared_state_prevents_kv_overcommit() -> None:
    clock = VirtualClock()
    shared_state = InMemorySharedStateStore(clock=clock)

    # Both proxies point to the same underlying shared capacity (total=128 blocks, budget~112)
    shared_backend = DesSimBackend(
        DesSimConfig(backend_id="shared-0", total_kv_blocks=128, block_size=16),
        clock=clock,
    )
    settings = AIPSettings(
        policy=PolicyKind.TASK_AWARE_FULL,
        admission_mode=AdmissionMode.STRICT_SLO,
        kv_watermark_init=0.88,
        kv_block_size_tokens=16,
    )
    proxy_a = build_scheduler_for_policy(
        policy_kind=PolicyKind.TASK_AWARE_FULL,
        backends={"shared-0": shared_backend},
        settings=settings,
        clock=clock,
        shared_state=shared_state,
        control_plane_id="proxy-a",
    )
    proxy_b = build_scheduler_for_policy(
        policy_kind=PolicyKind.TASK_AWARE_FULL,
        backends={"shared-0": shared_backend},
        settings=settings,
        clock=clock,
        shared_state=shared_state,
        control_plane_id="proxy-b",
    )
    # Use a short max_queue_wait_ms on proxy_b's admission controller so test completes rapidly
    assert isinstance(proxy_b.admission, TaskAwareAdmissionController)
    proxy_b.admission._max_queue_wait_ms = 80.0

    async def _scenario() -> None:
        hashes_a = compute_synthetic_prefix_hashes("shared-sys", 1280, 512, "req-a", 16)
        meta_a = InferenceRequestMeta(
            request_id="req-a",
            tenant_id="t1",
            session_id="sess-shared",
            task_id="task-a",
            node_id="n0",
            prompt_token_count=1280,
            max_output_tokens=160,  # 90 reserved blocks
            prefix_block_hashes=hashes_a,
            arrival_ts_ms=clock.now_ms(),
        )
        dec_a = await proxy_a.acquire_schedule(meta_a)
        assert dec_a.admitted and dec_a.lease is not None

        # Even though engine snapshot hasn't run prefill yet (used_kv_blocks == 0), proxy_b sees
        # proxy_a's 90-block reservation via shared_state and refuses concurrent over-admission.
        hashes_b = compute_synthetic_prefix_hashes("other-sys", 1280, 0, "req-b", 16)
        meta_b = InferenceRequestMeta(
            request_id="req-b",
            tenant_id="t2",
            session_id="sess-b",
            task_id="task-b",
            node_id="n0",
            prompt_token_count=1280,
            max_output_tokens=160,
            prefix_block_hashes=hashes_b,
            arrival_ts_ms=clock.now_ms(),
        )
        dec_b_blocked = await proxy_b.acquire_schedule(meta_b)
        assert dec_b_blocked.admitted is False
        assert dec_b_blocked.reject_reason == "queue_timeout"

        # Publish KV block event from proxy-a and verify proxy-b learns it + session pin
        await shared_state.publish_kv_events(
            "proxy-a",
            [
                KVBlockEvent(
                    backend_id="shared-0",
                    event_kind=KVEventKind.BLOCK_STORED,
                    block_hashes=hashes_a[:8],
                    timestamp_ms=clock.now_ms(),
                )
            ],
        )
        await proxy_a.release_schedule(
            dec_a.lease,
            RequestOutcome(request_id="req-a", backend_id="shared-0", success=True),
            is_terminal_node=True,
        )

        # Now proxy_b refreshes state, admits req-b2, and pulls the KV events + session pin
        meta_b2 = meta_b.model_copy(
            update={
                "request_id": "req-b2",
                "task_id": "task-b2",
                "session_id": "sess-shared",
                "arrival_ts_ms": clock.now_ms(),
            }
        )
        dec_b2 = await proxy_b.acquire_schedule(meta_b2)
        assert dec_b2.admitted and dec_b2.lease is not None
        assert isinstance(proxy_b.router, CacheAwareRouter)
        assert proxy_b.router.get_session_pin("sess-shared") == "shared-0"
        assert proxy_b.router._count_prefix_hits(hashes_a[:8], "shared-0", clock.now_ms()) == 8
        await proxy_b.release_schedule(
            dec_b2.lease,
            RequestOutcome(request_id="req-b2", backend_id="shared-0", success=True),
            is_terminal_node=True,
        )

    await clock.run(_scenario())


async def test_redis_shared_state_store_against_mock_resp2_server() -> None:
    server = _MiniResp2Server()
    port = await server.start()
    store = RedisSharedStateStore(f"redis://:secret@127.0.0.1:{port}/2", key_prefix="test:")
    try:
        assert await store.ping() is True

        await store.allocate_kv_reservation("lease-1", "cp-1", "vllm-0", 48, ttl_ms=5_000.0)
        await store.allocate_kv_reservation("lease-2", "cp-2", "vllm-0", 32, ttl_ms=5_000.0)

        assert await store.get_backend_reserved_blocks("vllm-0") == 80
        assert (
            await store.get_backend_reserved_blocks("vllm-0", exclude_control_plane_id="cp-1")
            == 32
        )
        assert await store.get_all_reserved_blocks(exclude_control_plane_id="cp-2") == {
            "vllm-0": 48
        }

        await store.release_kv_reservation("lease-1")
        assert await store.get_backend_reserved_blocks("vllm-0") == 32

        # Short TTL expiration
        await store.allocate_kv_reservation("lease-exp", "cp-3", "vllm-1", 64, ttl_ms=100.0)
        await asyncio.sleep(0.14)
        assert await store.get_backend_reserved_blocks("vllm-1") == 0

        await store.set_session_pin("sess-1", "vllm-0", ttl_ms=5_000.0)
        assert await store.get_session_pin("sess-1") == "vllm-0"

        seq1 = await store.publish_kv_events(
            "cp-1",
            [
                KVBlockEvent(
                    backend_id="vllm-0",
                    event_kind=KVEventKind.BLOCK_STORED,
                    block_hashes=[101, 102],
                    timestamp_ms=1234.5,
                    parent_block_hash=99,
                )
            ],
        )
        assert seq1 == 1
        latest_self, evs_self = await store.pull_kv_events(0, exclude_emitter_id="cp-1")
        assert latest_self == 1
        assert evs_self == []

        latest_peer, evs_peer = await store.pull_kv_events(0, exclude_emitter_id="cp-2")
        assert latest_peer == 1
        assert len(evs_peer) == 1
        assert evs_peer[0].backend_id == "vllm-0"
        assert evs_peer[0].event_kind == KVEventKind.BLOCK_STORED
        assert evs_peer[0].block_hashes == [101, 102]
        assert evs_peer[0].parent_block_hash == 99
    finally:
        await store.close()
        await server.stop()

    assert await store.ping() is False
