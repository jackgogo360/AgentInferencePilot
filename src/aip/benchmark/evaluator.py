from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev

import orjson

from aip.benchmark.replayer import ReplayResult
from aip.config import PolicyKind


@dataclass(slots=True)
class RunSummary:
    """Single-seed aggregated metrics for a policy on a workload."""

    workload: str
    policy: str
    seed: int
    total_tasks: int
    completed_tasks: int
    slo_met_tasks: int
    rejected_tasks: int
    failed_tasks: int
    slo_goodput_pct: float
    goodput_tasks_per_min: float
    rejection_rate_pct: float
    failure_rate_pct: float
    task_jct_p50_ms: float
    task_jct_p95_ms: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    tpot_p50_ms: float
    tpot_p95_ms: float
    kv_cache_hit_rate_pct: float
    preemptions_total: int
    recomputed_tokens_total: int
    token_cost_units: float
    scheduler_overhead_p50_ms: float
    scheduler_overhead_p99_ms: float
    jains_fairness_index: float
    output_tokens_per_sec: float = 0.0
    prompt_tokens_per_sec: float = 0.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(ordered) - 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _jains_index(per_tenant_values: list[float]) -> float:
    if not per_tenant_values:
        return 1.0
    n = len(per_tenant_values)
    denom = n * sum(v * v for v in per_tenant_values)
    if denom <= 0.0:
        return 1.0
    num = sum(per_tenant_values) ** 2
    return num / denom


def summarize_replay(
    workload: str,
    policy: PolicyKind,
    seed: int,
    replay: ReplayResult,
) -> RunSummary:
    """Compute all evaluation metrics excluding warmup tasks/requests."""
    tasks = [t for t in replay.tasks if not t.is_warmup]
    reqs = [r for r in replay.requests if not r.is_warmup]
    ok_reqs = [r for r in reqs if r.admitted and r.success]
    completed_tasks = [t for t in tasks if t.completed]

    total_tasks = len(tasks)
    slo_met_count = sum(1 for t in tasks if t.slo_met)
    rejected_count = sum(1 for t in tasks if t.rejected)
    failed_count = sum(1 for t in tasks if t.failed)

    slo_goodput_pct = (100.0 * slo_met_count / total_tasks) if total_tasks else 0.0
    rejection_rate_pct = (100.0 * rejected_count / total_tasks) if total_tasks else 0.0
    failure_rate_pct = (100.0 * failed_count / total_tasks) if total_tasks else 0.0
    goodput_per_min = (
        slo_met_count / (replay.elapsed_ms / 60_000.0) if replay.elapsed_ms > 0 else 0.0
    )

    jct_vals = [t.e2e_ms for t in completed_tasks]
    ttft_vals = [r.ttft_ms for r in ok_reqs]
    tpot_vals = [r.tpot_ms for r in ok_reqs if r.tpot_ms > 0.0]
    overhead_vals = [r.scheduler_overhead_ms for r in reqs]

    total_prompt = sum(r.prompt_tokens for r in ok_reqs)
    total_cached = sum(r.cached_prefix_tokens for r in ok_reqs)
    total_output = sum(r.output_tokens for r in ok_reqs)
    total_recomputed = sum(r.recomputed_tokens for r in reqs)
    total_preemptions = sum(r.preempted_count for r in reqs)

    kv_hit_pct = (100.0 * total_cached / total_prompt) if total_prompt > 0 else 0.0

    # Weighted token compute cost model:
    # cached input = 0.1x, uncached/recomputed = 1.0x, output = 4.0x
    uncached_prompt = max(0, total_prompt - total_cached) + total_recomputed
    token_cost = (0.1 * total_cached + 1.0 * uncached_prompt + 4.0 * total_output) / 1000.0

    # Per-tenant SLO completion rate for Jain's fairness index
    tenant_totals: dict[str, int] = defaultdict(int)
    tenant_slo_ok: dict[str, int] = defaultdict(int)
    for t in tasks:
        tenant_totals[t.tenant_id] += 1
        if t.slo_met:
            tenant_slo_ok[t.tenant_id] += 1
    tenant_rates = [
        tenant_slo_ok[tid] / cnt for tid, cnt in tenant_totals.items() if cnt > 0
    ]
    fairness = _jains_index(tenant_rates)
    elapsed_sec = replay.elapsed_ms / 1000.0
    out_toks_per_sec = (total_output / elapsed_sec) if elapsed_sec > 0.0 else 0.0
    prompt_toks_per_sec = (total_prompt / elapsed_sec) if elapsed_sec > 0.0 else 0.0

    return RunSummary(
        workload=workload,
        policy=policy.value,
        seed=seed,
        total_tasks=total_tasks,
        completed_tasks=len(completed_tasks),
        slo_met_tasks=slo_met_count,
        rejected_tasks=rejected_count,
        failed_tasks=failed_count,
        slo_goodput_pct=slo_goodput_pct,
        goodput_tasks_per_min=goodput_per_min,
        rejection_rate_pct=rejection_rate_pct,
        failure_rate_pct=failure_rate_pct,
        task_jct_p50_ms=_percentile(jct_vals, 50.0),
        task_jct_p95_ms=_percentile(jct_vals, 95.0),
        ttft_p50_ms=_percentile(ttft_vals, 50.0),
        ttft_p95_ms=_percentile(ttft_vals, 95.0),
        ttft_p99_ms=_percentile(ttft_vals, 99.0),
        tpot_p50_ms=_percentile(tpot_vals, 50.0),
        tpot_p95_ms=_percentile(tpot_vals, 95.0),
        kv_cache_hit_rate_pct=kv_hit_pct,
        preemptions_total=max(total_preemptions, replay.total_backend_preemptions),
        recomputed_tokens_total=max(total_recomputed, replay.total_backend_recomputed_tokens),
        token_cost_units=token_cost,
        scheduler_overhead_p50_ms=_percentile(overhead_vals, 50.0),
        scheduler_overhead_p99_ms=_percentile(overhead_vals, 99.0),
        jains_fairness_index=fairness,
        output_tokens_per_sec=out_toks_per_sec,
        prompt_tokens_per_sec=prompt_toks_per_sec,
    )


def _fmt_ms(vals: list[float]) -> str:
    m = mean(vals)
    s = stdev(vals) if len(vals) > 1 else 0.0
    return f"{m:.1f}±{s:.1f}"


def _fmt_pct(vals: list[float]) -> str:
    m = mean(vals)
    s = stdev(vals) if len(vals) > 1 else 0.0
    return f"{m:.1f}%±{s:.1f}%"


def build_markdown_report(summaries: list[RunSummary]) -> str:
    """Render a multi-seed comparison report in Markdown format."""
    grouped: dict[str, dict[str, list[RunSummary]]] = defaultdict(lambda: defaultdict(list))
    for s in summaries:
        grouped[s.workload][s.policy].append(s)

    lines: list[str] = [
        "# AgentInferencePilot Benchmark Report",
        "",
    ]
    for workload, policy_map in grouped.items():
        lines.extend(
            [
                f"## Workload: `{workload}`",
                "",
                "| Policy | SLO Goodput | Reject Rate | KV Hit Rate | Preemptions | "
                "TTFT P95 (ms) | Task JCT P95 (ms) | Jain Fairness | Out Tok/s | "
                "Sched Overhead P99 (ms) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for policy, runs in policy_map.items():
            preempt_mean = mean(float(r.preemptions_total) for r in runs)
            fair_mean = mean(r.jains_fairness_index for r in runs)
            out_tps_mean = mean(r.output_tokens_per_sec for r in runs)
            oh_mean = mean(r.scheduler_overhead_p99_ms for r in runs)
            lines.append(
                f"| `{policy}` | "
                f"{_fmt_pct([r.slo_goodput_pct for r in runs])} | "
                f"{_fmt_pct([r.rejection_rate_pct for r in runs])} | "
                f"{_fmt_pct([r.kv_cache_hit_rate_pct for r in runs])} | "
                f"{preempt_mean:.1f} | "
                f"{_fmt_ms([r.ttft_p95_ms for r in runs])} | "
                f"{_fmt_ms([r.task_jct_p95_ms for r in runs])} | "
                f"{fair_mean:.3f} | "
                f"{out_tps_mean:.1f} | "
                f"{oh_mean:.3f} |"
            )
        lines.append("")
    return "\n".join(lines)


def save_report(
    summaries: list[RunSummary],
    markdown_path: Path,
    json_path: Path,
) -> str:
    md = build_markdown_report(summaries)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(md, encoding="utf-8")

    payload = [
        {
            "workload": s.workload,
            "policy": s.policy,
            "seed": s.seed,
            "total_tasks": s.total_tasks,
            "completed_tasks": s.completed_tasks,
            "slo_met_tasks": s.slo_met_tasks,
            "rejected_tasks": s.rejected_tasks,
            "failed_tasks": s.failed_tasks,
            "slo_goodput_pct": round(s.slo_goodput_pct, 3),
            "goodput_tasks_per_min": round(s.goodput_tasks_per_min, 3),
            "rejection_rate_pct": round(s.rejection_rate_pct, 3),
            "failure_rate_pct": round(s.failure_rate_pct, 3),
            "task_jct_p50_ms": round(s.task_jct_p50_ms, 3),
            "task_jct_p95_ms": round(s.task_jct_p95_ms, 3),
            "ttft_p50_ms": round(s.ttft_p50_ms, 3),
            "ttft_p95_ms": round(s.ttft_p95_ms, 3),
            "ttft_p99_ms": round(s.ttft_p99_ms, 3),
            "tpot_p50_ms": round(s.tpot_p50_ms, 3),
            "tpot_p95_ms": round(s.tpot_p95_ms, 3),
            "kv_cache_hit_rate_pct": round(s.kv_cache_hit_rate_pct, 3),
            "preemptions_total": s.preemptions_total,
            "recomputed_tokens_total": s.recomputed_tokens_total,
            "token_cost_units": round(s.token_cost_units, 3),
            "scheduler_overhead_p50_ms": round(s.scheduler_overhead_p50_ms, 4),
            "scheduler_overhead_p99_ms": round(s.scheduler_overhead_p99_ms, 4),
            "jains_fairness_index": round(s.jains_fairness_index, 4),
            "output_tokens_per_sec": round(s.output_tokens_per_sec, 3),
            "prompt_tokens_per_sec": round(s.prompt_tokens_per_sec, 3),
        }
        for s in summaries
    ]
    json_path.write_bytes(orjson.dumps(payload, option=orjson.OPT_INDENT_2))
    return md
