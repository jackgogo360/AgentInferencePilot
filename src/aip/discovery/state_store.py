from __future__ import annotations

import asyncio
import contextlib
from collections import deque
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import unquote, urlparse

import orjson

from aip.clock import Clock, RealClock
from aip.collector.kv_events import KVBlockEvent, KVEventKind


class SharedStateStore(Protocol):
    """Cross-proxy shared state protocol for KV reservations, pins, and block events."""

    async def ping(self) -> bool: ...

    async def allocate_kv_reservation(
        self,
        lease_id: str,
        control_plane_id: str,
        backend_id: str,
        blocks: int,
        *,
        ttl_ms: float = 30_000.0,
    ) -> None: ...

    async def release_kv_reservation(self, lease_id: str) -> None: ...

    async def get_backend_reserved_blocks(
        self,
        backend_id: str,
        *,
        exclude_control_plane_id: str | None = None,
    ) -> int: ...

    async def get_all_reserved_blocks(
        self,
        *,
        exclude_control_plane_id: str | None = None,
    ) -> dict[str, int]: ...

    async def set_session_pin(
        self,
        session_key: str,
        backend_id: str,
        *,
        ttl_ms: float = 300_000.0,
    ) -> None: ...

    async def get_session_pin(self, session_key: str) -> str | None: ...

    async def publish_kv_events(
        self,
        emitter_id: str,
        events: list[KVBlockEvent],
    ) -> int: ...

    async def pull_kv_events(
        self,
        after_seq: int = 0,
        *,
        exclude_emitter_id: str | None = None,
    ) -> tuple[int, list[KVBlockEvent]]: ...

    async def close(self) -> None: ...


@dataclass(slots=True)
class _LeaseEntry:
    lease_id: str
    control_plane_id: str
    backend_id: str
    blocks: int
    expires_at_ms: float


@dataclass(slots=True)
class _PinEntry:
    backend_id: str
    expires_at_ms: float


@dataclass(slots=True)
class _StoredEvent:
    seq: int
    emitter_id: str
    event: KVBlockEvent


class InMemorySharedStateStore:
    """Thread-safe/async-safe in-memory SharedStateStore for tests and multi-proxy simulation."""

    def __init__(
        self,
        clock: Clock | None = None,
        max_event_history: int = 4096,
    ) -> None:
        self._clock = clock or RealClock()
        self._lock = asyncio.Lock()
        self._leases: dict[str, _LeaseEntry] = {}
        self._pins: dict[str, _PinEntry] = {}
        self._events: deque[_StoredEvent] = deque(maxlen=max_event_history)
        self._seq = 0

    def _prune_expired(self, now_ms: float) -> None:
        expired_leases = [k for k, v in self._leases.items() if v.expires_at_ms <= now_ms]
        for k in expired_leases:
            del self._leases[k]
        expired_pins = [k for k, v in self._pins.items() if v.expires_at_ms <= now_ms]
        for k in expired_pins:
            del self._pins[k]

    async def ping(self) -> bool:
        return True

    async def allocate_kv_reservation(
        self,
        lease_id: str,
        control_plane_id: str,
        backend_id: str,
        blocks: int,
        *,
        ttl_ms: float = 30_000.0,
    ) -> None:
        if blocks <= 0:
            return
        async with self._lock:
            now_ms = self._clock.now_ms()
            self._prune_expired(now_ms)
            self._leases[lease_id] = _LeaseEntry(
                lease_id=lease_id,
                control_plane_id=control_plane_id,
                backend_id=backend_id,
                blocks=blocks,
                expires_at_ms=now_ms + max(100.0, ttl_ms),
            )

    async def release_kv_reservation(self, lease_id: str) -> None:
        async with self._lock:
            self._leases.pop(lease_id, None)

    async def get_backend_reserved_blocks(
        self,
        backend_id: str,
        *,
        exclude_control_plane_id: str | None = None,
    ) -> int:
        async with self._lock:
            now_ms = self._clock.now_ms()
            self._prune_expired(now_ms)
            total = 0
            for entry in self._leases.values():
                if entry.backend_id != backend_id:
                    continue
                if exclude_control_plane_id and entry.control_plane_id == exclude_control_plane_id:
                    continue
                total += entry.blocks
            return total

    async def get_all_reserved_blocks(
        self,
        *,
        exclude_control_plane_id: str | None = None,
    ) -> dict[str, int]:
        async with self._lock:
            now_ms = self._clock.now_ms()
            self._prune_expired(now_ms)
            totals: dict[str, int] = {}
            for entry in self._leases.values():
                if exclude_control_plane_id and entry.control_plane_id == exclude_control_plane_id:
                    continue
                totals[entry.backend_id] = totals.get(entry.backend_id, 0) + entry.blocks
            return totals

    async def set_session_pin(
        self,
        session_key: str,
        backend_id: str,
        *,
        ttl_ms: float = 300_000.0,
    ) -> None:
        async with self._lock:
            now_ms = self._clock.now_ms()
            self._prune_expired(now_ms)
            self._pins[session_key] = _PinEntry(
                backend_id=backend_id,
                expires_at_ms=now_ms + max(100.0, ttl_ms),
            )

    async def get_session_pin(self, session_key: str) -> str | None:
        async with self._lock:
            now_ms = self._clock.now_ms()
            self._prune_expired(now_ms)
            entry = self._pins.get(session_key)
            return entry.backend_id if entry is not None else None

    async def publish_kv_events(
        self,
        emitter_id: str,
        events: list[KVBlockEvent],
    ) -> int:
        async with self._lock:
            for ev in events:
                self._seq += 1
                self._events.append(
                    _StoredEvent(
                        seq=self._seq,
                        emitter_id=emitter_id,
                        event=ev,
                    )
                )
            return self._seq

    async def pull_kv_events(
        self,
        after_seq: int = 0,
        *,
        exclude_emitter_id: str | None = None,
    ) -> tuple[int, list[KVBlockEvent]]:
        async with self._lock:
            latest_seq = self._seq
            collected: list[KVBlockEvent] = []
            for item in self._events:
                if item.seq <= after_seq:
                    continue
                if exclude_emitter_id and item.emitter_id == exclude_emitter_id:
                    continue
                collected.append(item.event)
            return latest_seq, collected

    async def close(self) -> None:
        return None


class RedisProtocolError(RuntimeError):
    """Raised when a Redis server returns a RESP error or malformed frame."""


type RespValue = str | int | bytes | None | list["RespValue"]


def _encode_resp_command(*parts: str | int | bytes) -> bytes:
    chunks: list[bytes] = [f"*{len(parts)}\r\n".encode("ascii")]
    for part in parts:
        raw = part if isinstance(part, bytes) else str(part).encode("utf-8")
        chunks.append(f"${len(raw)}\r\n".encode("ascii"))
        chunks.append(raw)
        chunks.append(b"\r\n")
    return b"".join(chunks)


async def _read_resp_value(reader: asyncio.StreamReader) -> RespValue:
    line = await reader.readline()
    if not line:
        raise EOFError("Redis connection closed while reading RESP frame")
    prefix = chr(line[0])
    payload = line[1:].rstrip(b"\r\n")

    if prefix == "+":
        return payload.decode("utf-8", errors="replace")
    if prefix == "-":
        raise RedisProtocolError(payload.decode("utf-8", errors="replace"))
    if prefix == ":":
        return int(payload)
    if prefix == "$":
        length = int(payload)
        if length == -1:
            return None
        data = await reader.readexactly(length + 2)
        return data[:-2]
    if prefix == "*":
        count = int(payload)
        if count == -1:
            return None
        items: list[RespValue] = []
        for _ in range(count):
            items.append(await _read_resp_value(reader))
        return items
    raise RedisProtocolError(f"Unsupported RESP prefix: {prefix!r}")


class RedisSharedStateStore:
    """Zero-dependency asyncio RESP2 SharedStateStore compatible with Redis 6/7+."""

    def __init__(
        self,
        redis_url: str = "redis://127.0.0.1:6379/0",
        *,
        key_prefix: str = "aip:",
        connect_timeout_s: float = 3.0,
        max_event_history: int = 1024,
    ) -> None:
        parsed = urlparse(redis_url)
        self._host = parsed.hostname or "127.0.0.1"
        self._port = parsed.port or 6379
        self._password = unquote(parsed.password) if parsed.password else None
        self._username = unquote(parsed.username) if parsed.username else None
        raw_db = parsed.path.lstrip("/")
        self._db = int(raw_db) if raw_db.isdigit() else 0
        self._prefix = key_prefix
        self._connect_timeout_s = connect_timeout_s
        self._max_event_history = max_event_history

        self._lock = asyncio.Lock()
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None

    async def _disconnect_unlocked(self) -> None:
        writer = self._writer
        self._reader = None
        self._writer = None
        if writer is not None:
            writer.close()
            with contextlib.suppress(OSError):
                await writer.wait_closed()

    async def _ensure_connected_unlocked(self) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        if self._reader is not None and self._writer is not None and not self._writer.is_closing():
            return self._reader, self._writer

        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(self._host, self._port),
            timeout=self._connect_timeout_s,
        )
        self._reader = reader
        self._writer = writer
        try:
            if self._password is not None:
                if self._username:
                    await self._send_raw_unlocked("AUTH", self._username, self._password)
                else:
                    await self._send_raw_unlocked("AUTH", self._password)
            if self._db > 0:
                await self._send_raw_unlocked("SELECT", str(self._db))
        except Exception:
            await self._disconnect_unlocked()
            raise
        return reader, writer

    async def _send_raw_unlocked(self, *parts: str | int | bytes) -> RespValue:
        assert self._reader is not None and self._writer is not None
        self._writer.write(_encode_resp_command(*parts))
        await self._writer.drain()
        return await _read_resp_value(self._reader)

    async def _execute(self, *parts: str | int | bytes) -> RespValue:
        async with self._lock:
            for attempt in range(2):
                try:
                    await self._ensure_connected_unlocked()
                    return await self._send_raw_unlocked(*parts)
                except (TimeoutError, EOFError, OSError):
                    await self._disconnect_unlocked()
                    if attempt == 1:
                        raise
            raise RuntimeError("Unreachable Redis execution retry exit")

    async def ping(self) -> bool:
        try:
            reply = await self._execute("PING")
        except (TimeoutError, OSError, RedisProtocolError):
            return False
        if isinstance(reply, bytes):
            return reply.upper() == b"PONG"
        return str(reply).upper() == "PONG"

    def _lease_key(self, lease_id: str) -> str:
        return f"{self._prefix}lease:{lease_id}"

    def _backend_leases_key(self, backend_id: str) -> str:
        return f"{self._prefix}backend_leases:{backend_id}"

    def _backends_set_key(self) -> str:
        return f"{self._prefix}backends"

    async def allocate_kv_reservation(
        self,
        lease_id: str,
        control_plane_id: str,
        backend_id: str,
        blocks: int,
        *,
        ttl_ms: float = 30_000.0,
    ) -> None:
        if blocks <= 0:
            return
        ttl_int = max(100, int(ttl_ms))
        payload = orjson.dumps(
            {
                "lease_id": lease_id,
                "control_plane_id": control_plane_id,
                "backend_id": backend_id,
                "blocks": blocks,
            }
        )
        await self._execute("SET", self._lease_key(lease_id), payload, "PX", ttl_int)
        await self._execute("SADD", self._backend_leases_key(backend_id), lease_id)
        await self._execute("SADD", self._backends_set_key(), backend_id)

    async def release_kv_reservation(self, lease_id: str) -> None:
        raw = await self._execute("GET", self._lease_key(lease_id))
        if isinstance(raw, bytes):
            try:
                data = orjson.loads(raw)
                backend_id = str(data.get("backend_id", ""))
                if backend_id:
                    await self._execute("SREM", self._backend_leases_key(backend_id), lease_id)
            except orjson.JSONDecodeError:
                pass
        await self._execute("DEL", self._lease_key(lease_id))

    async def get_backend_reserved_blocks(
        self,
        backend_id: str,
        *,
        exclude_control_plane_id: str | None = None,
    ) -> int:
        members = await self._execute("SMEMBERS", self._backend_leases_key(backend_id))
        if not isinstance(members, list) or not members:
            return 0
        lease_ids = [
            m.decode("utf-8", errors="replace") if isinstance(m, bytes) else str(m)
            for m in members
        ]
        keys = [self._lease_key(lid) for lid in lease_ids]
        values = await self._execute("MGET", *keys)
        if not isinstance(values, list):
            return 0

        total = 0
        stale_ids: list[str] = []
        for lid, raw in zip(lease_ids, values, strict=False):
            if raw is None:
                stale_ids.append(lid)
                continue
            if not isinstance(raw, bytes):
                continue
            try:
                entry = orjson.loads(raw)
            except orjson.JSONDecodeError:
                stale_ids.append(lid)
                continue
            cp_id = str(entry.get("control_plane_id", ""))
            if exclude_control_plane_id and cp_id == exclude_control_plane_id:
                continue
            total += max(0, int(entry.get("blocks", 0)))

        if stale_ids:
            await self._execute("SREM", self._backend_leases_key(backend_id), *stale_ids)
        return total

    async def get_all_reserved_blocks(
        self,
        *,
        exclude_control_plane_id: str | None = None,
    ) -> dict[str, int]:
        raw_backends = await self._execute("SMEMBERS", self._backends_set_key())
        if not isinstance(raw_backends, list):
            return {}
        totals: dict[str, int] = {}
        for item in raw_backends:
            backend_id = (
                item.decode("utf-8", errors="replace") if isinstance(item, bytes) else str(item)
            )
            reserved = await self.get_backend_reserved_blocks(
                backend_id,
                exclude_control_plane_id=exclude_control_plane_id,
            )
            if reserved > 0:
                totals[backend_id] = reserved
        return totals

    async def set_session_pin(
        self,
        session_key: str,
        backend_id: str,
        *,
        ttl_ms: float = 300_000.0,
    ) -> None:
        ttl_int = max(100, int(ttl_ms))
        await self._execute(
            "SET",
            f"{self._prefix}pin:{session_key}",
            backend_id,
            "PX",
            ttl_int,
        )

    async def get_session_pin(self, session_key: str) -> str | None:
        raw = await self._execute("GET", f"{self._prefix}pin:{session_key}")
        if raw is None:
            return None
        if isinstance(raw, bytes):
            return raw.decode("utf-8", errors="replace")
        return str(raw)

    async def publish_kv_events(
        self,
        emitter_id: str,
        events: list[KVBlockEvent],
    ) -> int:
        seq = 0
        seq_key = f"{self._prefix}kv_seq"
        list_key = f"{self._prefix}kv_events"
        for ev in events:
            raw_seq = await self._execute("INCR", seq_key)
            seq = int(raw_seq) if isinstance(raw_seq, (int, bytes, str)) else seq + 1
            payload = orjson.dumps(
                {
                    "seq": seq,
                    "emitter_id": emitter_id,
                    "event_kind": ev.event_kind.value,
                    "backend_id": ev.backend_id,
                    "block_hashes": list(ev.block_hashes),
                    "parent_block_hash": ev.parent_block_hash,
                    "timestamp_ms": ev.timestamp_ms,
                }
            )
            await self._execute("RPUSH", list_key, payload)
        if events:
            await self._execute("LTRIM", list_key, -self._max_event_history, -1)
        else:
            raw_existing = await self._execute("GET", seq_key)
            if isinstance(raw_existing, (bytes, int, str)):
                seq = int(raw_existing)
        return seq

    async def pull_kv_events(
        self,
        after_seq: int = 0,
        *,
        exclude_emitter_id: str | None = None,
    ) -> tuple[int, list[KVBlockEvent]]:
        raw_items = await self._execute("LRANGE", f"{self._prefix}kv_events", 0, -1)
        if not isinstance(raw_items, list):
            return after_seq, []

        latest_seq = after_seq
        collected: list[KVBlockEvent] = []
        for raw in raw_items:
            if not isinstance(raw, bytes):
                continue
            try:
                data = orjson.loads(raw)
            except orjson.JSONDecodeError:
                continue
            seq = int(data.get("seq", 0))
            if seq > latest_seq:
                latest_seq = seq
            if seq <= after_seq:
                continue
            emitter = str(data.get("emitter_id", ""))
            if exclude_emitter_id and emitter == exclude_emitter_id:
                continue
            try:
                kind = KVEventKind(str(data["event_kind"]))
            except (KeyError, ValueError):
                continue
            parent_raw = data.get("parent_block_hash")
            collected.append(
                KVBlockEvent(
                    backend_id=str(data["backend_id"]),
                    event_kind=kind,
                    block_hashes=[int(h) for h in (data.get("block_hashes") or [])],
                    timestamp_ms=float(data.get("timestamp_ms", 0.0)),
                    parent_block_hash=int(parent_raw) if parent_raw is not None else None,
                )
            )
        return latest_seq, collected

    async def close(self) -> None:
        async with self._lock:
            await self._disconnect_unlocked()
