from fastapi.testclient import TestClient

from aip.config import AIPSettings, PolicyKind
from aip.main import create_app


def test_openai_proxy_non_streaming_and_session_affinity() -> None:
    app = create_app(AIPSettings(policy=PolicyKind.TASK_AWARE_FULL))
    with TestClient(app) as client:
        base_prompt = "You are a helpful coding assistant. " * 20
        r1 = client.post(
            "/v1/chat/completions",
            json={
                "model": "Qwen3-0.6B",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": base_prompt + "Turn 1"}],
            },
            headers={"User-Agent": "agent-harness-test"},
        )
        assert r1.status_code == 200
        body1 = r1.json()
        session_id = r1.headers["X-AIP-Session-Id"]
        backend_1 = r1.headers["X-AIP-Backend-Id"]
        assert body1["usage"]["completion_tokens"] == 16

        # Turn 2 omits explicit headers, relying on SessionInferrer + prefix reuse
        r2 = client.post(
            "/v1/chat/completions",
            json={
                "model": "Qwen3-0.6B",
                "max_tokens": 16,
                "messages": [
                    {"role": "user", "content": base_prompt + "Turn 1"},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": base_prompt + "Turn 2"},
                ],
            },
            headers={"User-Agent": "agent-harness-test"},
        )
        assert r2.status_code == 200
        body2 = r2.json()
        assert r2.headers["X-AIP-Session-Id"] == session_id
        assert r2.headers["X-AIP-Backend-Id"] == backend_1
        assert body2["usage"]["prompt_tokens_details"]["cached_tokens"] > 0


def test_openai_proxy_streaming_sse() -> None:
    app = create_app(AIPSettings(policy=PolicyKind.TASK_AWARE_FULL))
    with TestClient(app) as client, client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "Qwen3-0.6B",
            "stream": True,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "Explain KV cache thrashing."}],
            "extra_body": {
                "agent_meta": {
                    "tenant_id": "tenant-a",
                    "session_id": "sess-stream-1",
                    "task_id": "task-stream-1",
                    "node_id": "n0",
                    "node_role": "planner",
                }
            },
        },
    ) as resp:
        assert resp.status_code == 200
        lines = [line for line in resp.iter_lines() if line]
        assert any("chat.completion.chunk" in line for line in lines)
        assert lines[-1] == "data: [DONE]"
