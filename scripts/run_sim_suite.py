import argparse
import asyncio
from pathlib import Path
from typing import Any

import yaml

from aip.backends import DesSimBackend, DesSimConfig
from aip.benchmark import (
    RunSummary,
    TraceReplayer,
    generate_workload_by_name,
    save_report,
    summarize_replay,
)
from aip.chaos import ChaosSchedule, FaultInjectingBackend
from aip.clock import VirtualClock
from aip.config import AdmissionMode, AIPSettings, PolicyKind
from aip.interfaces import InferenceBackend
from aip.scheduler import build_scheduler_for_policy


async def run_single_experiment(
    workload: str,
    policy: PolicyKind,
    seed: int,
    cfg_dict: dict[str, Any],
) -> RunSummary:
    clock = VirtualClock()
    cluster = cfg_dict["cluster"]
    block_size = int(cluster.get("block_size", 16))
    num_backends = int(cluster.get("num_backends", 2))
    chaos_cfg: dict[str, Any] = cfg_dict.get("chaos", {}) or {}

    backends: dict[str, InferenceBackend] = {}
    for idx in range(num_backends):
        bid = f"sim-{idx}"
        inner: InferenceBackend = DesSimBackend(
            DesSimConfig(
                backend_id=bid,
                total_kv_blocks=int(cluster.get("total_kv_blocks_per_backend", 640)),
                block_size=block_size,
                max_num_seqs=int(cluster.get("max_num_seqs", 24)),
                prefill_tokens_per_sec=float(cluster.get("prefill_tokens_per_sec", 10000.0)),
                decode_base_step_ms=float(cluster.get("decode_base_step_ms", 8.0)),
                decode_batch_coeff_ms=float(cluster.get("decode_batch_coeff_ms", 0.45)),
                decode_kv_coeff_ms=float(cluster.get("decode_kv_coeff_ms", 0.004)),
            ),
            clock=clock,
        )
        if bid in chaos_cfg:
            entry = chaos_cfg[bid] or {}
            schedule = ChaosSchedule(
                down_windows_ms=[
                    (float(w[0]), float(w[1])) for w in entry.get("down_windows_ms", [])
                ],
                extra_ttft_ms=float(entry.get("extra_ttft_ms", 0.0)),
                chunk_jitter_ms=float(entry.get("chunk_jitter_ms", 0.0)),
                extra_kv_blocks=int(entry.get("extra_kv_blocks", 0)),
                extra_preemptions_per_poll=int(entry.get("extra_preemptions_per_poll", 0)),
                fail_mid_stream=bool(entry.get("fail_mid_stream", False)),
            )
            backends[bid] = FaultInjectingBackend(inner, schedule=schedule, clock=clock)
        else:
            backends[bid] = inner

    settings = AIPSettings(
        policy=policy,
        admission_mode=AdmissionMode(cfg_dict.get("admission_mode", "strict_slo")),
        kv_block_size_tokens=block_size,
        max_backend_inflight=int(cfg_dict.get("max_backend_inflight", 6)),
        enable_tool_wait_backfill=bool(cfg_dict.get("enable_tool_wait_backfill", True)),
    )
    tenant_weights = {
        str(k): float(v) for k, v in cfg_dict.get("tenant_weights", {}).items()
    }
    scheduler = build_scheduler_for_policy(
        policy_kind=policy,
        backends=backends,
        settings=settings,
        clock=clock,
        tenant_weights=tenant_weights,
        fanout_cap_per_backend=int(cfg_dict.get("fanout_cap_per_backend", 2)),
    )
    traces = generate_workload_by_name(workload, seed=seed)
    replayer = TraceReplayer(scheduler=scheduler, clock=clock, block_size=block_size)
    replay = await clock.run(replayer.run(traces))
    return summarize_replay(workload=workload, policy=policy, seed=seed, replay=replay)


async def run_suite(cfg_dict: dict[str, Any]) -> None:
    seeds: list[int] = [int(s) for s in cfg_dict["seeds"]]
    workloads: list[str] = [str(w) for w in cfg_dict["workloads"]]
    policies: list[PolicyKind] = [PolicyKind(str(p)) for p in cfg_dict["policies"]]

    summaries: list[RunSummary] = []
    for workload in workloads:
        for policy in policies:
            for seed in seeds:
                summary = await run_single_experiment(workload, policy, seed, cfg_dict)
                summaries.append(summary)

    output_cfg = cfg_dict.get("output", {})
    md_path = Path(output_cfg.get("markdown_path", "outputs/v01_sim_report.md"))
    json_path = Path(output_cfg.get("json_path", "outputs/v01_sim_report.json"))
    report_md = save_report(summaries, md_path, json_path)
    print(report_md)
    print(f"\nSaved reports to: {md_path} and {json_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AgentInferencePilot DES benchmark suite.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/benchmarks/v01_sim_suite.yaml"),
        help="Path to benchmark YAML configuration.",
    )
    args = parser.parse_args()
    cfg_dict: dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    asyncio.run(run_suite(cfg_dict))


if __name__ == "__main__":
    main()
