import pytest

from aip.graph import (
    compute_chained_text_block_hashes,
    compute_chained_token_block_hashes,
    compute_synthetic_prefix_hashes,
)


def test_token_block_hashes_share_exact_prefix() -> None:
    base = list(range(32))
    turn1 = base + list(range(100, 116))
    turn2 = base + list(range(200, 216))

    h1 = compute_chained_token_block_hashes(turn1, block_size=16)
    h2 = compute_chained_token_block_hashes(turn2, block_size=16)

    assert len(h1) == 3
    assert len(h2) == 3
    assert h1[:2] == h2[:2]
    assert h1[2] != h2[2]


def test_token_block_hashes_omit_trailing_partial_block() -> None:
    tokens = list(range(35))
    hashes = compute_chained_token_block_hashes(tokens, block_size=16)
    assert len(hashes) == 2


def test_text_block_hashes_prefix_matching() -> None:
    prefix = "A" * 128
    h1 = compute_chained_text_block_hashes(prefix + "B" * 64, approx_chars_per_block=64)
    h2 = compute_chained_text_block_hashes(prefix + "C" * 64, approx_chars_per_block=64)
    assert len(h1) == 3
    assert h1[:2] == h2[:2]
    assert h1[2] != h2[2]


def test_synthetic_prefix_hashes_reuse_alignment() -> None:
    h_worker_1 = compute_synthetic_prefix_hashes(
        shared_prefix_id="sys:plan-1",
        prompt_tokens=64,
        reuse_tokens=32,
        unique_suffix_seed="worker-1",
        block_size=16,
    )
    h_worker_2 = compute_synthetic_prefix_hashes(
        shared_prefix_id="sys:plan-1",
        prompt_tokens=80,
        reuse_tokens=32,
        unique_suffix_seed="worker-2",
        block_size=16,
    )
    assert len(h_worker_1) == 4
    assert len(h_worker_2) == 5
    assert h_worker_1[:2] == h_worker_2[:2]
    assert h_worker_1[2] != h_worker_2[2]


def test_invalid_block_size_raises() -> None:
    with pytest.raises(ValueError):
        compute_chained_token_block_hashes([1, 2, 3], block_size=0)
