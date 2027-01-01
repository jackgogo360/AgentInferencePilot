from aip.backends import DesSimBackend, DesSimConfig
from aip.benchmark import TraceReplayer, generate_workload_by_name, summarize_replay
from aip.clock import VirtualClock
from aip.config import AdmissionMode, AIPSettings, PolicyKind
from aip.scheduler import build_scheduler_for_policy


async def _run_policy(policy: PolicyKind, workload: str, seed: int) -> tuple[float, int, float]:
    clock = VirtualClock()
    backends = {
        f"sim-{i}": DesSimBackend(
            DesSimConfig(
                backend_id=f"sim-{i}",
                total_kv_blocks=512,
                block_size=16,
                max_num_seqs=24,
            ),
            clock=clock,
        )
        for i in range(2)
    }
    settings = AIPSettings(
        policy=policy,
        admission_mode=AdmissionMode.STRICT_SLO,
        kv_block_size_tokens=16,
    )
    scheduler = build_scheduler_for_policy(
        policy_kind=policy,
        backends=backends,
        settings=settings,
        clock=clock,
    )
    traces = generate_workload_by_name(workload, seed=seed)
    replayer = TraceReplayer(scheduler=scheduler, clock=clock, block_size=16)
    replay = await clock.run(replayer.run(traces))
    summary = summarize_replay(workload=workload, policy=policy, seed=seed, replay=replay)
    return summary.kv_cache_hit_rate_pct, summary.preemptions_total, summary.slo_goodput_pct


async def test_task_aware_outperforms_round_robin_on_fanout_workload() -> None:
    rr_hit, rr_preempt, _ = await _run_policy(PolicyKind.ROUND_ROBIN, "multi_agent_fanout", 42)
    ta_hit, ta_preempt, ta_goodput = await _run_policy(
        PolicyKind.TASK_AWARE_FULL, "multi_agent_fanout", 42
    )

    assert ta_hit > rr_hit
    assert ta_preempt <= rr_preempt
    assert ta_goodput > 0.0


async def test_task_aware_outperforms_thunder_agent_on_asymmetric_dag_workload() -> None:
    th_hit, th_preempt, th_goodput = await _run_policy(
        PolicyKind.THUNDER_AGENT_SESSION, "asymmetric_dag_toolwait", 42
    )
    ta_hit, ta_preempt, ta_goodput = await _run_policy(
        PolicyKind.TASK_AWARE_FULL, "asymmetric_dag_toolwait", 42
    )

    assert ta_goodput >= th_goodput
    assert ta_preempt <= th_preempt
    assert ta_hit > 0.0
    assert th_hit > 0.0
