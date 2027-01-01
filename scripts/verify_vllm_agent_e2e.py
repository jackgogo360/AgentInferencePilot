import argparse
import asyncio
import json
import time
from typing import Any

import httpx
import uvicorn

from aip.backends import HttpOpenAIBackend
from aip.config import AIPSettings, BackendKind, PolicyKind
from aip.main import create_app

REPO_CONTEXT_SNIPPET = (
    "You are an autonomous software engineering agent inspecting AgentInferencePilot.\n"
    "Below is the module architecture and scheduling logic you must analyze:\n"
    + "\n".join(
        f"# Section {i}: PagedAttention KV blocks, prefix cache affinity, "
        "Cardea-style admission watermark AIMD loops, multi-tenant DRR fairness, "
        "and closed-loop DAG trace replay validation."
        for i in range(18)
    )
)

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_metric_definition",
            "description": "Look up the definition of an inference scheduling metric.",
            "parameters": {
                "type": "object",
                "properties": {"metric_name": {"type": "string"}},
                "required": ["metric_name"],
            },
        },
    }
]


def _execute_local_tool(name: str, arguments_json: str) -> str:
    try:
        args = json.loads(arguments_json) if arguments_json else {}
    except json.JSONDecodeError:
        args = {}
    if name == "lookup_metric_definition":
        metric = str(args.get("metric_name", "ttft"))
        return json.dumps(
            {
                "metric": metric,
                "definition": "End-to-end latency from request arrival to first token, "
                "reduced by KV prefix cache hits.",
            }
        )
    return json.dumps({"error": f"Unknown tool: {name}"})


async def _run_streaming_turn(
    client: httpx.AsyncClient,
    model: str,
    messages: list[dict[str, Any]],
    agent_meta: dict[str, Any],
    max_tokens: int = 32,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    first_tok_s: float | None = None
    chunks_text: list[str] = []
    cached_tokens = 0
    prompt_tokens = 0
    completion_tokens = 0

    payload: dict[str, Any] = {
        "model": model,
        "stream": True,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": messages,
        "chat_template_kwargs": {"enable_thinking": False},
        "extra_body": {"agent_meta": agent_meta},
    }

    async with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
        resp.raise_for_status()
        backend_id = resp.headers.get("x-aip-backend-id", "")
        async for line in resp.aiter_lines():
            if not line or not line.startswith("data: "):
                continue
            raw = line[6:].strip()
            if raw == "[DONE]":
                break
            obj = json.loads(raw)
            usage = obj.get("usage")
            if isinstance(usage, dict):
                prompt_tokens = int(usage.get("prompt_tokens") or prompt_tokens)
                completion_tokens = int(usage.get("completion_tokens") or completion_tokens)
                details = usage.get("prompt_tokens_details")
                if isinstance(details, dict) and details.get("cached_tokens") is not None:
                    cached_tokens = int(details["cached_tokens"])
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if first_tok_s is None:
                        first_tok_s = time.perf_counter()
                    chunks_text.append(txt)

    end_s = time.perf_counter()
    ttft_ms = ((first_tok_s - t0) if first_tok_s is not None else (end_s - t0)) * 1000.0
    e2e_ms = (end_s - t0) * 1000.0
    return {
        "backend_id": backend_id,
        "ttft_ms": ttft_ms,
        "e2e_ms": e2e_ms,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "text": "".join(chunks_text).strip(),
    }


async def _run_tool_turn(
    client: httpx.AsyncClient,
    model: str,
    messages: list[dict[str, Any]],
    agent_meta: dict[str, Any],
    tool_choice: Any = "auto",
    max_tokens: int = 48,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    payload: dict[str, Any] = {
        "model": model,
        "stream": False,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": messages,
        "tools": TOOLS_SCHEMA,
        "tool_choice": tool_choice,
        "chat_template_kwargs": {"enable_thinking": False},
        "extra_body": {"agent_meta": agent_meta},
    }
    resp = await client.post("/v1/chat/completions", json=payload)
    resp.raise_for_status()
    e2e_ms = (time.perf_counter() - t0) * 1000.0
    data = resp.json()
    usage = data.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    return {
        "backend_id": resp.headers.get("x-aip-backend-id", ""),
        "e2e_ms": e2e_ms,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "cached_tokens": int(details.get("cached_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "message": msg,
        "content": msg.get("content") or "",
        "tool_calls": msg.get("tool_calls") or [],
    }


async def _run_agent_workflow(
    client: httpx.AsyncClient,
    model: str,
    task_suffix: str,
    extra_sys_note: str,
) -> tuple[str, float, float, int]:
    """Run a 4-step tool-calling agent workflow (Planner -> ToolCall -> ToolResult -> Summary)."""
    task_id = f"e2e-agent-{task_suffix}-{int(time.time())}"
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": f"{REPO_CONTEXT_SNIPPET}\n# Variant: {extra_sys_note}"},
        {
            "role": "user",
            "content": "Summarize why KV thrashing hurts multi-agent aggregators in 1 sentence.",
        },
    ]

    # Turn 1: Streaming planner (cold prefix on chosen replica)
    t1 = await _run_streaming_turn(
        client,
        model,
        msgs,
        agent_meta={
            "tenant_id": "tenant-e2e",
            "session_id": task_id,
            "task_id": task_id,
            "node_id": "n0",
            "node_role": "planner",
            "expected_fanout": 2,
        },
    )
    print(
        f"[{task_suffix} Turn 1 planner  ] backend={t1['backend_id']} ttft={t1['ttft_ms']:.1f}ms "
        f"prompt={t1['prompt_tokens']} out={t1['completion_tokens']}",
        flush=True,
    )

    # Turn 2: Tool-call worker (should hit warm prefix cache on the same replica)
    await asyncio.sleep(0.15)
    msgs.append({"role": "assistant", "content": t1["text"] or "KV cache gets evicted."})
    msgs.append(
        {
            "role": "user",
            "content": "Look up the definition of the 'ttft' metric using the tool.",
        }
    )
    t2 = await _run_tool_turn(
        client,
        model,
        msgs,
        tool_choice={"type": "function", "function": {"name": "lookup_metric_definition"}},
        agent_meta={
            "tenant_id": "tenant-e2e",
            "session_id": task_id,
            "task_id": task_id,
            "node_id": "n1",
            "parent_node_ids": ["n0"],
            "node_role": "worker",
        },
    )
    tool_calls = t2["tool_calls"]
    print(
        f"[{task_suffix} Turn 2 tool_call] backend={t2['backend_id']} e2e={t2['e2e_ms']:.1f}ms "
        f"prompt={t2['prompt_tokens']} tool_calls={len(tool_calls)}",
        flush=True,
    )
    assert len(tool_calls) >= 1, f"Expected real tool_calls from Qwen3-0.6B, got: {t2}"

    # Execute local tool and append tool result message
    tc = tool_calls[0]
    fn = tc.get("function") or {}
    tool_output = _execute_local_tool(fn.get("name", ""), fn.get("arguments", "{}"))
    msgs.append(t2["message"])
    msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": tool_output})

    # Turn 3: Streaming continuation after tool output (observe warm TTFT drop!)
    t3 = await _run_streaming_turn(
        client,
        model,
        msgs,
        agent_meta={
            "tenant_id": "tenant-e2e",
            "session_id": task_id,
            "task_id": task_id,
            "node_id": "agg",
            "parent_node_ids": ["n1"],
            "node_role": "aggregator",
            "is_final_node": True,
        },
    )
    print(
        f"[{task_suffix} Turn 3 final    ] backend={t3['backend_id']} ttft={t3['ttft_ms']:.1f}ms "
        f"prompt={t3['prompt_tokens']} out={t3['completion_tokens']}",
        flush=True,
    )

    assert t1["backend_id"] == t2["backend_id"] == t3["backend_id"], (
        f"Expected session affinity across turns, got {t1['backend_id']}, "
        f"{t2['backend_id']}, {t3['backend_id']}"
    )
    return t1["backend_id"], t1["ttft_ms"], t3["ttft_ms"], len(tool_calls)


async def run_verification(
    backend_urls: list[str],
    model: str,
    proxy_port: int,
) -> None:
    backends = {
        f"vllm-{idx}": HttpOpenAIBackend(
            backend_id=f"vllm-{idx}",
            base_url=url,
            default_total_kv_blocks=1024,
        )
        for idx, url in enumerate(backend_urls)
    }
    settings = AIPSettings(
        host="127.0.0.1",
        port=proxy_port,
        policy=PolicyKind.TASK_AWARE_FULL,
        backend_type=BackendKind.HTTP_OPENAI,
        backend_urls=backend_urls,
        served_model_name=model,
    )
    app = create_app(settings=settings, backends=backends)

    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=proxy_port, log_level="warning")
    )
    server_task = asyncio.create_task(server.serve())
    base_url = f"http://127.0.0.1:{proxy_port}"

    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=180.0) as client:
            for _ in range(60):
                try:
                    r = await client.get("/healthz")
                    if r.status_code == 200:
                        break
                except Exception:
                    pass
                await asyncio.sleep(0.2)

            # Warmup both backends once with an unrelated short prompt so one-time
            # Triton CPU JIT compilation does not skew Turn 1 TTFT measurements.
            for idx in range(len(backend_urls)):
                await _run_streaming_turn(
                    client,
                    model,
                    [{"role": "user", "content": f"Warmup ping {idx}. Reply OK."}],
                    agent_meta={
                        "tenant_id": "warmup",
                        "session_id": f"warmup-{idx}",
                        "task_id": f"warmup-{idx}",
                        "node_id": "w",
                    },
                    max_tokens=4,
                )

            before_status = (await client.get("/v1/aip/status")).json()
            print(
                "Initial backend status:",
                json.dumps(before_status["backends"], indent=2),
                flush=True,
            )

            # Run 2 concurrent agent workflows so both replicas are exercised with session affinity
            results = await asyncio.gather(
                _run_agent_workflow(client, model, "TaskA", "branch-alpha"),
                _run_agent_workflow(client, model, "TaskB", "branch-beta"),
            )

            after_status = (await client.get("/v1/aip/status")).json()
            print(
                "Final backend status:",
                json.dumps(after_status["backends"], indent=2),
                flush=True,
            )

            before_hits = sum(b["prefix_cache_hits_total"] for b in before_status["backends"])
            after_hits = sum(b["prefix_cache_hits_total"] for b in after_status["backends"])
            delta_hits = after_hits - before_hits

            assert delta_hits > 0, (
                f"Expected vllm:prefix_cache_hits to increase, delta={delta_hits}"
            )
            for idx, (bid, ttft1, ttft3, tc_cnt) in enumerate(results):
                print(
                    f"Workflow {idx} ({bid}): cold_ttft={ttft1:.1f}ms -> warm_ttft={ttft3:.1f}ms "
                    f"(tool_calls={tc_cnt})",
                    flush=True,
                )
                assert ttft3 < ttft1, f"Expected warm TTFT < cold TTFT, got {ttft3} >= {ttft1}"

            print(
                f"\nSUCCESS: 100% tool-calling multi-turn workflows completed; "
                f"vllm:prefix_cache_hits +{delta_hits} tokens.",
                flush=True,
            )
    finally:
        server.should_exit = True
        await server_task


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify real vLLM CPU E2E agent workflow.")
    parser.add_argument(
        "--backends",
        type=str,
        default="http://127.0.0.1:8101,http://127.0.0.1:8102",
        help="Comma-separated vLLM backend URLs.",
    )
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--port", type=int, default=8099)
    args = parser.parse_args()
    urls = [u.strip() for u in args.backends.split(",") if u.strip()]
    asyncio.run(run_verification(urls, args.model, args.port))


if __name__ == "__main__":
    main()
