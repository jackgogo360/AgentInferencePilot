import argparse
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
import yaml
from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from aip import __version__
from aip.backends import DesSimBackend, DesSimConfig, HttpOpenAIBackend
from aip.clock import Clock, RealClock
from aip.collector import InMemoryTraceCollector, SessionInferrer
from aip.config import AIPSettings, BackendKind
from aip.interfaces import InferenceBackend
from aip.proxy import build_openai_proxy_router
from aip.scheduler import PilotSchedulerService, build_scheduler_for_policy


def _build_backends(cfg: AIPSettings, clock: Clock) -> dict[str, InferenceBackend]:
    if cfg.backend_type == BackendKind.HTTP_OPENAI:
        return {
            f"vllm-{idx}": HttpOpenAIBackend(
                backend_id=f"vllm-{idx}",
                base_url=url,
                default_total_kv_blocks=cfg.default_backend_kv_blocks,
            )
            for idx, url in enumerate(cfg.backend_urls)
        }
    return {
        "sim-0": DesSimBackend(
            DesSimConfig(backend_id="sim-0", block_size=cfg.kv_block_size_tokens),
            clock=clock,
        ),
        "sim-1": DesSimBackend(
            DesSimConfig(backend_id="sim-1", block_size=cfg.kv_block_size_tokens),
            clock=clock,
        ),
    }


def create_app(
    settings: AIPSettings | None = None,
    backends: Mapping[str, InferenceBackend] | None = None,
    clock: Clock | None = None,
    tokenizer_fn: Any = None,
) -> FastAPI:
    """Create the AgentInferencePilot FastAPI application."""
    cfg = settings or AIPSettings()
    clk: Clock = clock or RealClock()
    backend_map: dict[str, InferenceBackend] = (
        dict(backends) if backends is not None else _build_backends(cfg, clk)
    )

    trace_collector = InMemoryTraceCollector()
    inferrer = SessionInferrer(
        clock=clk,
        block_size=cfg.kv_block_size_tokens,
        tokenizer_fn=tokenizer_fn,
    )
    scheduler: PilotSchedulerService = build_scheduler_for_policy(
        policy_kind=cfg.policy,
        backends=backend_map,
        settings=cfg,
        clock=clk,
        trace_sink=trace_collector,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await scheduler.start()
        try:
            yield
        finally:
            await scheduler.stop()
            for backend in backend_map.values():
                close_fn = getattr(backend, "close", None)
                if callable(close_fn):
                    res = close_fn()
                    if hasattr(res, "__await__"):
                        await res

    app = FastAPI(
        title="AgentInferencePilot",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.scheduler = scheduler
    app.state.trace_collector = trace_collector

    app.include_router(
        build_openai_proxy_router(scheduler, clk, inferrer, tokenizer_fn=tokenizer_fn)
    )

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "policy": cfg.policy.value,
            "admission_mode": cfg.admission_mode.value,
            "backend_type": cfg.backend_type.value,
            "backends": list(backend_map.keys()),
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": cfg.served_model_name,
                    "object": "model",
                    "owned_by": "agent-inference-pilot",
                }
            ],
        }

    @app.get("/v1/aip/status")
    async def aip_status() -> dict[str, Any]:
        snaps = await scheduler.refresh_snapshots()
        watermark = getattr(scheduler.admission, "watermark_alpha", 1.0)
        pending = getattr(scheduler.admission, "pending_count", 0)
        return {
            "policy": cfg.policy.value,
            "admission_mode": cfg.admission_mode.value,
            "watermark_alpha": watermark,
            "admission_pending": pending,
            "inflight_tasks": scheduler.dag_tracker.get_inflight_task_count(),
            "inflight_predicted_blocks": scheduler.dag_tracker.get_inflight_predicted_blocks(),
            "backends": [
                {
                    "backend_id": s.backend_id,
                    "health": s.health.value,
                    "kv_usage_ratio": round(s.kv_usage_ratio, 4),
                    "running_requests": s.running_requests,
                    "waiting_requests": s.waiting_requests,
                    "preemption_count_total": s.preemption_count_total,
                    "prefix_cache_hits_total": s.prefix_cache_hits_total,
                    "prefix_cache_queries_total": s.prefix_cache_queries_total,
                    "engine_prefix_hit_rate": round(s.engine_prefix_hit_rate, 4),
                }
                for s in snaps
            ],
        }

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()


def load_settings_from_yaml(config_path: Path) -> AIPSettings:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid YAML config in {config_path}")
    return AIPSettings(**raw)


def run() -> None:
    """CLI entrypoint for launching the AgentInferencePilot proxy server."""
    parser = argparse.ArgumentParser(description="Run AgentInferencePilot server.")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML settings file.")
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()

    cfg = load_settings_from_yaml(args.config) if args.config is not None else AIPSettings()
    if args.host is not None:
        cfg.host = args.host
    if args.port is not None:
        cfg.port = args.port

    configured_app = create_app(cfg)
    uvicorn.run(configured_app, host=cfg.host, port=cfg.port, reload=False)
