import importlib
import struct
from collections.abc import Callable, Sequence
from typing import Any, cast

import xxhash

_INIT_HASH: bytes = b"\x00" * 8
_PACK_U64 = struct.Struct("<Q").pack
_PACK_I64 = struct.Struct("<q").pack
TokenizeFn = Callable[[str], Sequence[int]]


def compute_chained_token_block_hashes(
    token_ids: Sequence[int],
    block_size: int = 16,
) -> list[int]:
    """Compute chained 64-bit xxhash values over full token blocks.

    Every block hash incorporates the previous block hash and the current block's
    token IDs, guaranteeing prefix collision resistance and positional alignment
    with paged KV cache blocks. Trailing partial blocks (< block_size) are omitted.
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    num_full_blocks = len(token_ids) // block_size
    if num_full_blocks == 0:
        return []

    hashes: list[int] = []
    prev_digest = _INIT_HASH
    for block_idx in range(num_full_blocks):
        start = block_idx * block_size
        hasher = xxhash.xxh64()
        hasher.update(prev_digest)
        for tok in token_ids[start : start + block_size]:
            hasher.update(_PACK_I64(tok))
        val = hasher.intdigest()
        hashes.append(val)
        prev_digest = _PACK_U64(val)
    return hashes


def compute_chained_text_block_hashes(
    text: str,
    approx_chars_per_block: int = 64,
) -> list[int]:
    """Fast tokenizer-free chained block hashing for proxy-side fallback matching."""
    if approx_chars_per_block <= 0:
        raise ValueError("approx_chars_per_block must be positive")

    encoded = text.encode("utf-8", errors="ignore")
    num_full_blocks = len(encoded) // approx_chars_per_block
    if num_full_blocks == 0:
        return []

    hashes: list[int] = []
    prev_digest = _INIT_HASH
    view = memoryview(encoded)
    for block_idx in range(num_full_blocks):
        start = block_idx * approx_chars_per_block
        hasher = xxhash.xxh64()
        hasher.update(prev_digest)
        hasher.update(view[start : start + approx_chars_per_block])
        val = hasher.intdigest()
        hashes.append(val)
        prev_digest = _PACK_U64(val)
    return hashes


def compute_prefix_hashes_for_text(
    text: str,
    block_size: int = 16,
    approx_chars_per_block: int | None = None,
    tokenizer_fn: TokenizeFn | None = None,
) -> list[int]:
    """Compute prefix block hashes via exact tokenizer IDs or byte-block fallback."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if tokenizer_fn is not None:
        token_ids = tokenizer_fn(text)
        return compute_chained_token_block_hashes(token_ids, block_size=block_size)
    chars_per_block = (
        approx_chars_per_block if approx_chars_per_block is not None else max(1, 4 * block_size)
    )
    return compute_chained_text_block_hashes(text, approx_chars_per_block=chars_per_block)


def build_hf_tokenizer_fn(
    model_name_or_path: str,
    local_files_only: bool = True,
) -> TokenizeFn:
    """Lazily load a HuggingFace AutoTokenizer returning exact input token IDs."""
    try:
        transformers_mod = importlib.import_module("transformers")
    except ImportError as exc:
        raise RuntimeError(
            "Optional package 'transformers' is required when tokenizer_model is configured"
        ) from exc

    auto_cls = transformers_mod.AutoTokenizer
    tok: Any = auto_cls.from_pretrained(model_name_or_path, local_files_only=local_files_only)

    def _encode(text: str) -> Sequence[int]:
        ids = tok.encode(text, add_special_tokens=False)
        return cast(Sequence[int], ids)

    return _encode


def compute_synthetic_prefix_hashes(
    shared_prefix_id: str,
    prompt_tokens: int,
    reuse_tokens: int,
    unique_suffix_seed: str,
    block_size: int = 16,
) -> list[int]:
    """Generate deterministic chained block hashes for Trace Replay & DES simulation.

    The first `min(reuse_tokens, prompt_tokens) // block_size` blocks depend strictly
    on `shared_prefix_id` and block index; remaining blocks depend on `unique_suffix_seed`.
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if prompt_tokens < 0 or reuse_tokens < 0:
        raise ValueError("token counts must be non-negative")

    total_blocks = prompt_tokens // block_size
    if total_blocks == 0:
        return []

    shared_blocks = min(reuse_tokens, prompt_tokens) // block_size
    prefix_bytes = shared_prefix_id.encode("utf-8")
    suffix_bytes = unique_suffix_seed.encode("utf-8")

    hashes: list[int] = []
    prev_digest = _INIT_HASH
    for block_idx in range(total_blocks):
        hasher = xxhash.xxh64()
        hasher.update(prev_digest)
        hasher.update(_PACK_I64(block_idx))
        if block_idx < shared_blocks:
            hasher.update(b"S")
            hasher.update(prefix_bytes)
        else:
            hasher.update(b"U")
            hasher.update(suffix_bytes)
        val = hasher.intdigest()
        hashes.append(val)
        prev_digest = _PACK_U64(val)
    return hashes
