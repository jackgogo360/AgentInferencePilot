import httpx
import orjson
from fastapi import FastAPI, Request, Response
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from aip.backends import HttpOpenAIBackend
from aip.config import AIPSettings, PolicyKind
from aip.interfaces import BackendRequest
from aip.main import create_app


def _build_mock_vllm_app(hits: int = 128, queries: int = 256, preemptions: int = 1) -> FastAPI:
    mock = FastAPI()
    mock.state.seen_bodies = []

    @mock.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @mock.get("/metrics")
    async def metrics() -> Response:
        text = (
            "# HELP vllm:kv_cache_usage_perc KV cache usage\n"
            "# TYPE vllm:kv_cache_usage_perc gauge\n"
            'vllm:kv_cache_usage_perc{model_name="Qwen/Qwen3-0.6B"} 0.375\n'
            'vllm:num_requests_running{model_name="Qwen/Qwen3-0.6B"} 2.0\n'
            'vllm:num_requests_waiting{model_name="Qwen/Qwen3-0.6B"} 1.0\n'
            f'vllm:num_preemptions{{model_name="Qwen/Qwen3-0.6B"}} {preemptions}.0\n'
            f'vllm:prefix_cache_hits{{model_name="Qwen/Qwen3-0.6B"}} {hits}.0\n'
            f'vllm:prefix_cache_queries{{model_name="Qwen/Qwen3-0.6B"}} {queries}.0\n'
        )
        return Response(content=text, media_type="text/plain")

    @mock.post("/v1/chat/completions")
    async def chat(request: Request) -> Response:
        body = orjson.loads(await request.body())
        mock.state.seen_bodies.append(body)
        if body.get("stream"):
            async def gen():  # type: ignore[no-untyped-def]
                chunk1 = {
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": "hello "}}],
                }
                chunk2 = {
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": 128,
                        "completion_tokens": 4,
                        "prompt_tokens_details": {"cached_tokens": 96},
                    },
                }
                yield b"data: " + orjson.dumps(chunk1) + b"\n\n"
                yield b"data: " + orjson.dumps(chunk2) + b"\n\n"
                yield b"data: [DONE]\n\n"

            return StreamingResponse(gen(), media_type="text/event-stream")

        resp_obj = {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "model": "Qwen/Qwen3-0.6B",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {
                "prompt_tokens": 256,
                "completion_tokens": 12,
                "total_tokens": 268,
                "prompt_tokens_details": {"cached_tokens": 192},
            },
        }
        return Response(content=orjson.dumps(resp_obj), media_type="application/json")

    return mock


async def test_http_backend_parses_vllm_v1_metrics_and_streams() -> None:
    mock_app = _build_mock_vllm_app(hits=160, queries=320, preemptions=2)
    transport = httpx.ASGITransport(app=mock_app)
    backend = HttpOpenAIBackend(
        backend_id="vllm-0",
        base_url="http://mock-vllm",
        default_total_kv_blocks=1000,
    )
    await backend._client.aclose()
    backend._client = httpx.AsyncClient(base_url="http://mock-vllm", transport=transport)

    try:
        assert await backend.health_check() is True
        snap = await backend.get_snapshot()
        assert snap.used_kv_blocks == 375
        assert snap.running_requests == 2
        assert snap.waiting_requests == 1
        assert snap.preemption_count_total == 2
        assert snap.prefix_cache_hits_total == 160
        assert snap.prefix_cache_queries_total == 320
        assert snap.engine_prefix_hit_rate == 0.5

        req = BackendRequest(
            request_id="r-stream",
            raw_body=orjson.dumps(
                {
                    "model": "Qwen/Qwen3-0.6B",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                }
            ),
            prompt_tokens=128,
            max_output_tokens=16,
            prefix_block_hashes=[],
            stream=True,
        )
        chunks = [c async for c in backend.generate_stream(req)]
        assert chunks[-1].is_finished is True
        assert chunks[-1].cached_prefix_tokens == 96
        assert chunks[-1].generated_tokens == 4
        assert mock_app.state.seen_bodies[-1]["stream_options"] == {"include_usage": True}
    finally:
        await backend.close()


def test_proxy_strips_agent_meta_and_preserves_tool_calls() -> None:
    mock_app = _build_mock_vllm_app()
    transport = httpx.ASGITransport(app=mock_app)
    backend = HttpOpenAIBackend(
        backend_id="vllm-0",
        base_url="http://mock-vllm",
        default_total_kv_blocks=1000,
    )
    backend._client = httpx.AsyncClient(base_url="http://mock-vllm", transport=transport)

    app = create_app(
        settings=AIPSettings(policy=PolicyKind.TASK_AWARE_FULL),
        backends={"vllm-0": backend},
    )
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "Qwen/Qwen3-0.6B",
                "messages": [{"role": "user", "content": "Read a.py"}],
                "agent_meta": {
                    "tenant_id": "t1",
                    "session_id": "s1",
                    "task_id": "task-1",
                    "node_id": "n0",
                    "node_role": "planner",
                },
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "read_file"
        assert data["usage"]["prompt_tokens_details"]["cached_tokens"] == 192
        # Verify AIP-private metadata was stripped before forwarding to vLLM
        forwarded = mock_app.state.seen_bodies[-1]
        assert "agent_meta" not in forwarded
        assert "extra_body" not in forwarded

        status_resp = client.get("/v1/aip/status")
        assert status_resp.status_code == 200
        assert status_resp.json()["backends"][0]["prefix_cache_hits_total"] == 128
