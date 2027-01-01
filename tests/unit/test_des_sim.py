import asyncio

from aip.backends import DesSimBackend, DesSimConfig
from aip.clock import VirtualClock
from aip.graph import compute_chained_token_block_hashes
from aip.interfaces import BackendRequest


async def test_des_sim_prefix_cache_reuse() -> None:
    clock = VirtualClock()
    backend = DesSimBackend(
        DesSimConfig(backend_id="sim-0", total_kv_blocks=128, block_size=16),
        clock=clock,
    )

    async def scenario() -> tuple[int, int]:
        prefix_tokens = list(range(64))
        hashes_1 = compute_chained_token_block_hashes(prefix_tokens + list(range(100, 116)))
        hashes_2 = compute_chained_token_block_hashes(prefix_tokens + list(range(200, 216)))

        cached_1 = 0
        async for chunk in backend.generate_stream(
            BackendRequest(
                request_id="r1",
                raw_body=b"{}",
                prompt_tokens=80,
                max_output_tokens=16,
                prefix_block_hashes=hashes_1,
            )
        ):
            cached_1 = max(cached_1, chunk.cached_prefix_tokens)

        cached_2 = 0
        async for chunk in backend.generate_stream(
            BackendRequest(
                request_id="r2",
                raw_body=b"{}",
                prompt_tokens=80,
                max_output_tokens=16,
                prefix_block_hashes=hashes_2,
            )
        ):
            cached_2 = max(cached_2, chunk.cached_prefix_tokens)
        return cached_1, cached_2

    cached_1, cached_2 = await clock.run(scenario())
    assert cached_1 == 0
    assert cached_2 == 64


async def test_des_sim_triggers_preemption_under_kv_pressure() -> None:
    clock = VirtualClock()
    # Tight KV pool: 24 blocks total. Three concurrent requests each using 10+ blocks
    # will exceed 24 blocks during decode and trigger preemption + recomputation.
    backend = DesSimBackend(
        DesSimConfig(
            backend_id="sim-tight",
            total_kv_blocks=24,
            block_size=16,
            decode_base_step_ms=10.0,
            step_interval_ms=10.0,
        ),
        clock=clock,
    )

    async def run_req(idx: int) -> tuple[int, int]:
        hashes = compute_chained_token_block_hashes(
            list(range(idx * 1000, idx * 1000 + 128)), block_size=16
        )
        preempts = 0
        tokens = 0
        async for chunk in backend.generate_stream(
            BackendRequest(
                request_id=f"req-{idx}",
                raw_body=b"{}",
                prompt_tokens=128,
                max_output_tokens=64,
                prefix_block_hashes=hashes,
            )
        ):
            preempts = max(preempts, chunk.preempted_count)
            tokens = max(tokens, chunk.generated_tokens)
        return preempts, tokens

    async def scenario() -> list[tuple[int, int]]:
        return await asyncio.gather(run_req(1), run_req(2), run_req(3))

    results = await clock.run(scenario())
    assert all(tokens == 64 for _, tokens in results)
    assert backend.preemption_count_total >= 1
    assert backend.recomputed_tokens_total > 0
