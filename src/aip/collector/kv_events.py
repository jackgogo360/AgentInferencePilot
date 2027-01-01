"""Exact KV-cache block event models and parser matching vLLM ZMQ/HTTP events."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class KVEventKind(StrEnum):
    """Supported prefix-cache lifecycle events emitted by inference engines."""

    BLOCK_STORED = "BlockStored"
    BLOCK_EVICTED = "BlockEvicted"
    ALL_CLEARED = "AllBlocksCleared"


class KVBlockEvent(BaseModel):
    """Normalized KV block lifecycle event consumed by CacheAwareRouter."""

    backend_id: str
    event_kind: KVEventKind
    block_hashes: list[int] = Field(default_factory=list)
    timestamp_ms: float = Field(default=0.0, ge=0.0)
    parent_block_hash: int | None = None


def _coerce_hash_list(raw: Any) -> list[int]:
    if not isinstance(raw, list):
        return []
    out: list[int] = []
    for item in raw:
        if isinstance(item, bool):
            continue
        if isinstance(item, int):
            out.append(item & 0xFFFFFFFFFFFFFFFF)
        elif isinstance(item, str):
            val = item.strip()
            if not val:
                continue
            try:
                out.append(int(val, 16) & 0xFFFFFFFFFFFFFFFF)
            except ValueError:
                continue
    return out


def parse_kv_event_payload(
    backend_id: str,
    payload: dict[str, Any] | list[dict[str, Any]],
    timestamp_ms: float = 0.0,
) -> list[KVBlockEvent]:
    """Parse webhook or bridged ZMQ JSON event batches into KVBlockEvent objects."""
    items = payload if isinstance(payload, list) else payload.get("events", [payload])
    events: list[KVBlockEvent] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_kind = str(
            item.get("event_kind") or item.get("type") or item.get("event") or ""
        ).strip()
        if raw_kind in ("BlockStored", "block_stored", "stored"):
            kind = KVEventKind.BLOCK_STORED
        elif raw_kind in ("BlockEvicted", "block_evicted", "evicted"):
            kind = KVEventKind.BLOCK_EVICTED
        elif raw_kind in ("AllBlocksCleared", "all_blocks_cleared", "cleared"):
            kind = KVEventKind.ALL_CLEARED
        else:
            continue
        bid = str(item.get("backend_id") or backend_id)
        ts = float(item.get("timestamp_ms") or timestamp_ms or 0.0)
        parent_raw = item.get("parent_block_hash")
        parent_hash = int(parent_raw) if isinstance(parent_raw, int) else None
        hashes = _coerce_hash_list(item.get("block_hashes"))
        events.append(
            KVBlockEvent(
                backend_id=bid,
                event_kind=kind,
                block_hashes=hashes,
                timestamp_ms=ts,
                parent_block_hash=parent_hash,
            )
        )
    return events
