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


def test_blackbox_inferrer_learns_ema_tool_wait_across_turns() -> None:
    from aip.clock import RealClock

    class _SteppingRealClock(RealClock):
        def __init__(self) -> None:
            super().__init__()
            self.offset_ms: float = 0.0

        def now_ms(self) -> float:
            return super().now_ms() + self.offset_ms

    clock = _SteppingRealClock()
    app = create_app(AIPSettings(policy=PolicyKind.TASK_AWARE_FULL), clock=clock)
    with TestClient(app) as client:
        prefix = "System specification block. " * 25
        r1 = client.post(
            "/v1/chat/completions",
            json={
                "model": "Qwen3-0.6B",
                "max_tokens": 12,
                "messages": [{"role": "user", "content": f"{prefix}Turn 0"}],
            },
            headers={"User-Agent": "blackbox-client"},
        )
        assert r1.status_code == 200
        sess_id = r1.headers["X-AIP-Session-Id"]

        # Simulate external tool execution gap (1200ms)
        clock.offset_ms += 1200.0
        r2 = client.post(
            "/v1/chat/completions",
            json={
                "model": "Qwen3-0.6B",
                "max_tokens": 12,
                "messages": [
                    {"role": "user", "content": f"{prefix}Turn 0"},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": f"{prefix}Turn 1"},
                ],
            },
            headers={"User-Agent": "blackbox-client"},
        )
        assert r2.status_code == 200
        assert r2.headers["X-AIP-Session-Id"] == sess_id

        ws = app.state.scheduler.dag_tracker.get_working_set(sess_id)
        assert ws is not None
        # Second turn inferred ~1200ms tool gap and attached 0.75 * 1200 = 900ms prediction
        assert ws.expected_tool_ready_ts_ms is not None
        expected_rem = ws.expected_tool_ready_ts_ms - clock.now_ms()
        assert expected_rem >= 700.0

