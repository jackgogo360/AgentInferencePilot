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


def test_compute_prefix_hashes_for_text_and_hf_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    from aip.graph.prefix_hasher import build_hf_tokenizer_fn, compute_prefix_hashes_for_text

    shared = "You are an autonomous agent. " * 8
    h_a = compute_prefix_hashes_for_text(shared + "Task A", block_size=16)
    h_b = compute_prefix_hashes_for_text(shared + "Task B", block_size=16)
    assert len(h_a) >= 2
    assert h_a[:-1] == h_b[:-1]

    class _FakeTokenizer:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            assert add_special_tokens is False
            return [ord(ch) for ch in text]

    class _FakeAutoTokenizer:
        @classmethod
        def from_pretrained(cls, model: str, local_files_only: bool = True) -> _FakeTokenizer:
            assert model == "Qwen/Qwen3-0.6B"
            assert local_files_only is True
            return _FakeTokenizer()

    fake_mod = types.ModuleType("transformers")
    fake_mod.AutoTokenizer = _FakeAutoTokenizer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_mod)

    tok_fn = build_hf_tokenizer_fn("Qwen/Qwen3-0.6B", local_files_only=True)
    hf_hashes = compute_prefix_hashes_for_text("hello world", block_size=4, tokenizer_fn=tok_fn)
    assert hf_hashes == compute_chained_token_block_hashes(
        [ord(ch) for ch in "hello world"], block_size=4
    )

    monkeypatch.setitem(sys.modules, "transformers", None)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="transformers"):
        build_hf_tokenizer_fn("Qwen/Qwen3-0.6B")

