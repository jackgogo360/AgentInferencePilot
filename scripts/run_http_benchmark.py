import argparse
import asyncio
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
import uvicorn

from aip.backends import HttpOpenAIBackend
from aip.config import AdmissionMode, AIPSettings, BackendKind, PolicyKind
from aip.main import create_app

SHARED_REPO_CONTEXT = (
    "You are a coding assistant in AgentInferencePilot analyzing distributed KV cache reuse.\n"
    + "\n".join(
        f"# Module {idx}: Prefix cache hashing, sibling barrier straggler scheduling, "
        "tool-wait continuous decay, and multi-tenant admission control."
        for idx in range(14)
    )
)

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "inspect_telemetry",
            "description": "Inspect KV pressure and queue depth on a backend.",
            "parameters": {
                "type": "object",
                "properties": {"metric": {"type": "string"}},
                "required": ["metric"],
            },
        },
    }
]


@dataclass(slots=True)
class RequestRunStat:
    task_id: str
    node_id: str
    ttft_ms: float
    e2e_ms: float
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    has_tool_call: bool
    ok: bool


@dataclass(slots=True)
class PolicyHttpSummary:
    policy: str
    tasks_completed: int
    tasks_total: int
    success_rate_pct: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    e2e_p95_ms: float
    task_jct_p95_ms: float
    kv_hit_rate_pct: float
    engine_delta_hits: int
    engine_delta_queries: int
    engine_delta_preemptions: int
    tool_calls_preserved: int
    calibrated_blocks: list[int]


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    ordered = sorted(vals)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


async def _send_chat_request(
    client: httpx.AsyncClient,
    model: str,
    messages: list[dict[str, Any]],
    task_id: str,
    node_id: str,
    max_tokens: int,
    stream: bool = True,
    headers: dict[str, str] | None = None,
    agent_meta: dict[str, Any] | None = None,
    with_tools: bool = False,
) -> tuple[RequestRunStat, dict[str, Any]]:
    payload: dict[str, Any] = {
        "model": model,
        "stream": stream,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": messages,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if with_tools:
        payload["tools"] = TOOLS_SCHEMA
        payload["tool_choice"] = (
            {"type": "function", "function": {"name": "inspect_telemetry"}}
            if not stream
            else "auto"
        )
    if agent_meta is not None:
        payload["extra_body"] = {"agent_meta": agent_meta}

    t0 = time.perf_counter()
    first_tok_s: float | None = None
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    content_parts: list[str] = []
    has_tool_call = False
    assistant_msg: dict[str, Any] = {"role": "assistant", "content": ""}

    if stream:
        async with client.stream(
            "POST", "/v1/chat/completions", json=payload, headers=headers or {}
        ) as resp:
            resp.raise_for_status()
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
                        content_parts.append(txt)
                    if delta.get("tool_calls"):
                        has_tool_call = True
            assistant_msg["content"] = "".join(content_parts).strip() or "ok"
    else:
        resp = await client.post("/v1/chat/completions", json=payload, headers=headers or {})
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        cached_tokens = int(details.get("cached_tokens") or 0)
        assistant_msg = (data.get("choices") or [{}])[0].get("message") or assistant_msg
        has_tool_call = bool(assistant_msg.get("tool_calls"))

    end_s = time.perf_counter()
    e2e_ms = (end_s - t0) * 1000.0
    ttft_ms = ((first_tok_s - t0) if first_tok_s is not None else (end_s - t0)) * 1000.0
    return (
        RequestRunStat(
            task_id=task_id,
            node_id=node_id,
            ttft_ms=ttft_ms,
            e2e_ms=e2e_ms,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            has_tool_call=has_tool_call,
            ok=True,
        ),
        assistant_msg,
    )


async def _run_dag_task(
    client: httpx.AsyncClient,
    model: str,
    task_idx: int,
    max_tokens: int,
    sem: asyncio.Semaphore,
) -> tuple[float, list[RequestRunStat], bool]:
    task_id = f"http-dag-{task_idx}"
    t_start = time.perf_counter()
    stats: list[RequestRunStat] = []
    base_msgs: list[dict[str, Any]] = [
        {"role": "system", "content": f"{SHARED_REPO_CONTEXT}\n# Task {task_idx}"},
        {"role": "user", "content": "Propose a 2-step KV check plan and call inspect_telemetry."},
    ]

    try:
        async with sem:
            st0, msg0 = await _send_chat_request(
                client,
                model,
                base_msgs,
                task_id=task_id,
                node_id="n0",
                max_tokens=max(48, max_tokens),
                stream=False,
                with_tools=True,
                agent_meta={
                    "tenant_id": "tenant-dag",
                    "session_id": task_id,
                    "task_id": task_id,
                    "node_id": "n0",
                    "node_role": "planner",
                    "expected_fanout": 2,
                    "expected_tool_wait_ms": 600.0,
                },
            )
            stats.append(st0)

        # Simulated external tool wait while short queries can backfill
        await asyncio.sleep(0.55)
        msgs_after_plan = list(base_msgs)
        if msg0.get("tool_calls"):
            tc = msg0["tool_calls"][0]
            msgs_after_plan.append(msg0)
            msgs_after_plan.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": json.dumps({"kv_usage": 0.42, "status": "ok"}),
                }
            )
        else:
            msgs_after_plan.append({"role": "assistant", "content": msg0.get("content", "ok")})

        async def run_worker(branch_idx: int) -> RequestRunStat:
            w_msgs = list(msgs_after_plan) + [
                {"role": "user", "content": f"Evaluate worker branch {branch_idx} concisely."}
            ]
            # Simulate staggered branch 1 becoming a straggler
            if branch_idx == 1:
                await asyncio.sleep(0.15)
            async with sem:
                st_w, _ = await _send_chat_request(
                    client,
                    model,
                    w_msgs,
                    task_id=task_id,
                    node_id=f"w{branch_idx}",
                    max_tokens=max_tokens,
                    stream=True,
                    agent_meta={
                        "tenant_id": "tenant-dag",
                        "session_id": task_id,
                        "task_id": task_id,
                        "node_id": f"w{branch_idx}",
                        "parent_node_ids": ["n0"],
                        "node_role": "worker",
                        "completed_siblings": 1 if branch_idx == 1 else 0,
                        "total_siblings": 2,
                        "barrier_wait_ms": 350.0 if branch_idx == 1 else 0.0,
                    },
                )
                return st_w

        worker_stats = await asyncio.gather(run_worker(0), run_worker(1))
        stats.extend(worker_stats)

        agg_msgs = list(msgs_after_plan) + [
            {"role": "user", "content": "Merge both worker findings into one summary sentence."}
        ]
        async with sem:
            st_agg, _ = await _send_chat_request(
                client,
                model,
                agg_msgs,
                task_id=task_id,
                node_id="agg",
                max_tokens=max_tokens,
                stream=True,
                agent_meta={
                    "tenant_id": "tenant-dag",
                    "session_id": task_id,
                    "task_id": task_id,
                    "node_id": "agg",
                    "parent_node_ids": ["w0", "w1"],
                    "node_role": "aggregator",
                    "is_final_node": True,
                },
            )
            stats.append(st_agg)
        return (time.perf_counter() - t_start) * 1000.0, stats, True
    except Exception:
        return (time.perf_counter() - t_start) * 1000.0, stats, False


async def _run_short_blackbox_task(
    client: httpx.AsyncClient,
    model: str,
    task_idx: int,
    max_tokens: int,
    sem: asyncio.Semaphore,
) -> tuple[float, list[RequestRunStat], bool]:
    """Black-box multi-turn client relying purely on proxy SessionInferrer."""
    task_id = f"http-short-{task_idx}"
    ua = f"blackbox-agent-{task_idx}"
    t_start = time.perf_counter()
    stats: list[RequestRunStat] = []
    prompt_prefix = (
        f"You are an interactive code helper session #{task_idx}. "
        + "Follow repository coding standards carefully. " * 6
    )
    msgs: list[dict[str, Any]] = [{"role": "user", "content": f"{prompt_prefix}First question."}]
    try:
        async with sem:
            st0, msg0 = await _send_chat_request(
                client,
                model,
                msgs,
                task_id=task_id,
                node_id="t0",
                max_tokens=max_tokens,
                stream=True,
                headers={"User-Agent": ua, "X-AIP-Tenant-Id": "tenant-interactive"},
            )
            stats.append(st0)

        await asyncio.sleep(0.45)
        msgs.append({"role": "assistant", "content": msg0.get("content", "ok")})
        msgs.append({"role": "user", "content": "Confirm in 5 words."})
        async with sem:
            st1, _ = await _send_chat_request(
                client,
                model,
                msgs,
                task_id=task_id,
                node_id="t1",
                max_tokens=min(16, max_tokens),
                stream=True,
                headers={"User-Agent": ua, "X-AIP-Tenant-Id": "tenant-interactive"},
            )
            stats.append(st1)
        return (time.perf_counter() - t_start) * 1000.0, stats, True
    except Exception:
        return (time.perf_counter() - t_start) * 1000.0, stats, False


async def benchmark_policy(
    policy: PolicyKind,
    backend_urls: list[str],
    model: str,
    proxy_port: int,
    block_size: int,
    admission_mode: AdmissionMode,
    num_dags: int,
    num_shorts: int,
    max_tokens: int,
    concurrency: int,
    tokenizer_model: str | None = None,
) -> PolicyHttpSummary:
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
        policy=policy,
        admission_mode=admission_mode,
        backend_type=BackendKind.HTTP_OPENAI,
        backend_urls=backend_urls,
        served_model_name=model,
        kv_block_size_tokens=block_size,
        tokenizer_model=tokenizer_model,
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

            # Warm up each replica
            for idx in range(len(backend_urls)):
                await _send_chat_request(
                    client,
                    model,
                    [{"role": "user", "content": f"Warmup #{idx}. Reply OK."}],
                    task_id=f"warmup-{idx}",
                    node_id="w",
                    max_tokens=4,
                    stream=True,
                    agent_meta={
                        "tenant_id": "warmup",
                        "session_id": f"warmup-{policy.value}-{idx}",
                        "task_id": f"warmup-{policy.value}-{idx}",
                        "node_id": "w",
                        "is_final_node": True,
                    },
                )

            before_status = (await client.get("/v1/aip/status")).json()
            before_hits = sum(b["prefix_cache_hits_total"] for b in before_status["backends"])
            before_queries = sum(
                b["prefix_cache_queries_total"] for b in before_status["backends"]
            )
            before_preempts = sum(
                b["preemption_count_total"] for b in before_status["backends"]
            )

            sem = asyncio.Semaphore(max(1, concurrency))
            coros = [
                _run_dag_task(client, model, i, max_tokens, sem) for i in range(num_dags)
            ] + [
                _run_short_blackbox_task(client, model, i, max_tokens, sem)
                for i in range(num_shorts)
            ]
            task_results = await asyncio.gather(*coros)

            after_status = (await client.get("/v1/aip/status")).json()
            after_hits = sum(b["prefix_cache_hits_total"] for b in after_status["backends"])
            after_queries = sum(
                b["prefix_cache_queries_total"] for b in after_status["backends"]
            )
            after_preempts = sum(b["preemption_count_total"] for b in after_status["backends"])

            jcts: list[float] = []
            req_stats: list[RequestRunStat] = []
            ok_tasks = 0
            for jct_ms, stats, ok in task_results:
                req_stats.extend(stats)
                if ok:
                    ok_tasks += 1
                    jcts.append(jct_ms)

            ttfts = [r.ttft_ms for r in req_stats if r.ok]
            e2es = [r.e2e_ms for r in req_stats if r.ok]
            total_prompt = sum(r.prompt_tokens for r in req_stats)
            total_cached = sum(r.cached_tokens for r in req_stats)
            delta_hits = max(0, after_hits - before_hits)
            delta_queries = max(0, after_queries - before_queries)
            if total_cached > 0 and total_prompt > 0:
                kv_hit_pct = 100.0 * total_cached / total_prompt
            elif delta_queries > 0:
                kv_hit_pct = 100.0 * delta_hits / delta_queries
            else:
                kv_hit_pct = 0.0
            total_tasks = num_dags + num_shorts
            cal_blocks = [
                int(getattr(b, "_default_total_kv_blocks", 0)) for b in backends.values()
            ]
            return PolicyHttpSummary(
                policy=policy.value,
                tasks_completed=ok_tasks,
                tasks_total=total_tasks,
                success_rate_pct=(100.0 * ok_tasks / total_tasks) if total_tasks else 0.0,
                ttft_p50_ms=_percentile(ttfts, 50.0),
                ttft_p95_ms=_percentile(ttfts, 95.0),
                e2e_p95_ms=_percentile(e2es, 95.0),
                task_jct_p95_ms=_percentile(jcts, 95.0),
                kv_hit_rate_pct=kv_hit_pct,
                engine_delta_hits=delta_hits,
                engine_delta_queries=delta_queries,
                engine_delta_preemptions=max(0, after_preempts - before_preempts),
                tool_calls_preserved=sum(1 for r in req_stats if r.has_tool_call),
                calibrated_blocks=cal_blocks,
            )
    finally:
        server.should_exit = True
        await server_task


def format_markdown(summaries: list[PolicyHttpSummary]) -> str:
    lines = [
        "# AgentInferencePilot Live HTTP/vLLM Benchmark Report\n",
        "| Policy | Tasks OK | KV Cache Hit (%) | Engine Hits (+toks) | "
        "Tool Calls | TTFT P50 (ms) | TTFT P95 (ms) | E2E P95 (ms) | Task JCT P95 (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        lines.append(
            f"| `{s.policy}` | {s.tasks_completed}/{s.tasks_total} ({s.success_rate_pct:.1f}%) "
            f"| {s.kv_hit_rate_pct:.1f}% | +{s.engine_delta_hits} "
            f"| {s.tool_calls_preserved} | {s.ttft_p50_ms:.1f} | {s.ttft_p95_ms:.1f} "
            f"| {s.e2e_p95_ms:.1f} | {s.task_jct_p95_ms:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


async def async_main(args: argparse.Namespace) -> list[PolicyHttpSummary]:
    urls = [u.strip() for u in args.backends.split(",") if u.strip()]
    policies = [PolicyKind(p.strip()) for p in args.policies.split(",") if p.strip()]
    admission_mode = AdmissionMode(args.admission_mode)
    summaries: list[PolicyHttpSummary] = []

    for offset, policy in enumerate(policies):
        print(f"Benchmarking policy={policy.value} on {urls} ...", flush=True)
        summary = await benchmark_policy(
            policy=policy,
            backend_urls=urls,
            model=args.model,
            proxy_port=args.port + offset,
            block_size=args.block_size,
            admission_mode=admission_mode,
            num_dags=args.num_dags,
            num_shorts=args.num_shorts,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
            tokenizer_model=args.tokenizer_model,
        )
        summaries.append(summary)
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run multi-policy live HTTP/vLLM concurrent agent benchmark."
    )
    parser.add_argument(
        "--backends",
        type=str,
        default="http://127.0.0.1:8101,http://127.0.0.1:8102",
        help="Comma-separated vLLM OpenAI backend URLs.",
    )
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--port", type=int, default=8098)
    parser.add_argument(
        "--policies",
        type=str,
        default="round_robin,thunder_agent_session,task_aware_full",
    )
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--admission-mode", type=str, default="best_effort")
    parser.add_argument("--num-dags", type=int, default=3)
    parser.add_argument("--num-shorts", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument(
        "--tokenizer-model",
        type=str,
        default=None,
        help="Optional HuggingFace tokenizer model or local path for block hashing.",
    )
    parser.add_argument("--output-md", type=str, default="outputs/http_vllm_report.md")
    parser.add_argument("--output-json", type=str, default="outputs/http_vllm_report.json")
    args = parser.parse_args()
    summaries = asyncio.run(async_main(args))

    md = format_markdown(summaries)
    print("\n" + md, flush=True)

    out_md = Path(args.output_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md, encoding="utf-8")

    out_json = Path(args.output_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps([asdict(s) for s in summaries], indent=2), encoding="utf-8"
    )
    print(f"Saved HTTP benchmark report to {out_md} and {out_json}", flush=True)


if __name__ == "__main__":
    main()
