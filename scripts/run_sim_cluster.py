"""Run local OpenAI/vLLM-compatible DES mock replicas or launch N-lane simulation benchmarks."""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from aip.backends import DesSimBackend, DesSimConfig
from aip.clock import RealClock
from aip.interfaces import BackendRequest


def build_sim_replica_app(backend: DesSimBackend, model_name: str) -> FastAPI:
    """Expose a DesSimBackend instance over OpenAI /v1/chat/completions + /metrics."""
    app = FastAPI(title=f"AIP Sim Replica {backend.backend_id}")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "backend_id": backend.backend_id}

    @app.get("/metrics")
    async def metrics() -> PlainTextResponse:
        snap = await backend.get_snapshot()
        kv_ratio = snap.used_kv_blocks / max(1, snap.total_kv_blocks)
        body = "\n".join(
            [
                f"vllm:kv_cache_usage_perc {kv_ratio:.6f}",
                f"vllm:num_requests_running {snap.running_requests}",
                f"vllm:num_requests_waiting {snap.waiting_requests}",
                f"vllm:num_preemptions_total {snap.preemption_count_total}",
                f"vllm:prefix_cache_hits_total {snap.prefix_cache_hits_total}",
                f"vllm:prefix_cache_queries_total {snap.prefix_cache_queries_total}",
            ]
        )
        return PlainTextResponse(body + "\n")

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(request: Request) -> StreamingResponse | JSONResponse:
        payload: dict[str, Any] = await request.json()
        raw_body = await request.body()
        messages = payload.get("messages", [])
        prompt_chars = sum(len(str(m.get("content", ""))) for m in messages if isinstance(m, dict))
        prompt_tokens = max(8, prompt_chars // 4)
        max_tokens = max(1, int(payload.get("max_tokens", 32)))
        stream = bool(payload.get("stream", False))
        req_id = f"http-{time.monotonic_ns()}"

        breq = BackendRequest(
            request_id=req_id,
            raw_body=raw_body,
            prompt_tokens=prompt_tokens,
            max_output_tokens=max_tokens,
            prefix_block_hashes=[],
            stream=stream,
        )
        if not stream:
            out_tok = 0
            cached_tok = 0
            async for chunk in backend.generate_stream(breq):
                out_tok = max(out_tok, chunk.generated_tokens)
                cached_tok = max(cached_tok, chunk.cached_prefix_tokens)
            return JSONResponse(
                {
                    "id": req_id,
                    "object": "chat.completion",
                    "model": str(payload.get("model") or model_name),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": out_tok,
                        "total_tokens": prompt_tokens + out_tok,
                        "cached_tokens": cached_tok,
                    },
                }
            )

        async def _sse() -> AsyncIterator[bytes]:
            model = str(payload.get("model") or model_name)
            async for chunk in backend.generate_stream(breq):
                ev = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": chunk.delta_text or "."},
                            "finish_reason": "stop" if chunk.is_finished else None,
                        }
                    ],
                }
                yield f"data: {json.dumps(ev)}\n\n".encode()
            yield b"data: [DONE]\n\n"

        return StreamingResponse(_sse(), media_type="text/event-stream")

    return app


async def _serve_local_replicas(
    num_replicas: int,
    base_port: int,
    model_name: str,
    kv_blocks: int,
    block_size: int,
) -> list[str]:
    clock = RealClock()
    urls: list[str] = []
    servers: list[uvicorn.Server] = []
    tasks: list[asyncio.Task[None]] = []

    for idx in range(num_replicas):
        port = base_port + idx
        bid = f"sim-http-{idx}"
        backend = DesSimBackend(
            DesSimConfig(
                backend_id=bid,
                total_kv_blocks=kv_blocks,
                block_size=block_size,
                max_num_seqs=24,
                prefill_tokens_per_sec=40000.0,
                decode_base_step_ms=2.0,
                decode_batch_coeff_ms=0.1,
                decode_kv_coeff_ms=0.001,
            ),
            clock=clock,
        )
        app = build_sim_replica_app(backend, model_name=model_name)
        srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        servers.append(srv)
        tasks.append(asyncio.create_task(srv.serve()))
        urls.append(f"http://127.0.0.1:{port}")

    await asyncio.sleep(0.5)
    print(f"Started {num_replicas} DES HTTP replicas at: {','.join(urls)}", flush=True)
    try:
        await asyncio.gather(*tasks)
    finally:
        for srv in servers:
            srv.should_exit = True
    return urls


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch local DES HTTP replicas or run benchmark suite via N-lane replay."
    )
    parser.add_argument("--replicas", type=int, default=4)
    parser.add_argument("--base-port", type=int, default=9101)
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--kv-blocks", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--serve-only", action="store_true")
    parser.add_argument(
        "--suite-config",
        type=Path,
        default=Path("configs/benchmarks/agentx_scale_suite.yaml"),
    )
    args = parser.parse_args()

    if args.serve_only:
        asyncio.run(
            _serve_local_replicas(
                num_replicas=args.replicas,
                base_port=args.base_port,
                model_name=args.model,
                kv_blocks=args.kv_blocks,
                block_size=args.block_size,
            )
        )
        return

    cmd = [sys.executable, "scripts/run_sim_suite.py", "--config", str(args.suite_config)]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
