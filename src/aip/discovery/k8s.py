from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

import httpx

from aip.models import BackendHealth, BackendPoolRole


class EndpointChangeKind(StrEnum):
    """Lifecycle classification for discovered inference backend endpoints."""

    ADDED = "added"
    UPDATED = "updated"
    DRAINING = "draining"
    REMOVED = "removed"


@dataclass(slots=True, frozen=True)
class BackendEndpoint:
    """Normalized endpoint metadata produced by cluster service discovery."""

    backend_id: str
    base_url: str
    ready: bool = True
    serving: bool = True
    terminating: bool = False
    pool_role: BackendPoolRole = BackendPoolRole.COLOCATED
    compute_scale: float = 1.0
    total_kv_blocks: int | None = None
    zone: str | None = None
    annotations: dict[str, str] = field(default_factory=dict)

    @property
    def target_health(self) -> BackendHealth:
        """Map Kubernetes readiness and terminating flags onto BackendHealth."""
        if self.terminating:
            return BackendHealth.DRAINING
        if self.ready and self.serving:
            return BackendHealth.HEALTHY
        return BackendHealth.UNHEALTHY


@dataclass(slots=True, frozen=True)
class EndpointDiff:
    """Delta between previously reconciled endpoints and a fresh discovery snapshot."""

    added: list[BackendEndpoint] = field(default_factory=list)
    updated: list[BackendEndpoint] = field(default_factory=list)
    draining: list[BackendEndpoint] = field(default_factory=list)
    removed_ids: list[str] = field(default_factory=list)


def _format_host(address: str) -> str:
    stripped = address.strip()
    if ":" in stripped and not stripped.startswith("["):
        return f"[{stripped}]"
    return stripped


def _extract_port(
    ports: list[dict[str, Any]],
    *,
    target_port_name: str | None,
    default_port: int,
) -> int:
    if target_port_name:
        for port_entry in ports:
            if port_entry.get("name") == target_port_name and isinstance(
                port_entry.get("port"), int
            ):
                return int(port_entry["port"])
    for preferred in ("http", "vllm", "inference", "api"):
        for port_entry in ports:
            if port_entry.get("name") == preferred and isinstance(port_entry.get("port"), int):
                return int(port_entry["port"])
    for port_entry in ports:
        raw_port = port_entry.get("port")
        if isinstance(raw_port, int) and raw_port > 0:
            return raw_port
    return default_port


def _parse_pool_role(raw_role: str | None, fallback: BackendPoolRole) -> BackendPoolRole:
    if not raw_role:
        return fallback
    try:
        return BackendPoolRole(raw_role.strip().lower())
    except ValueError:
        return fallback


def _parse_positive_float(raw_value: Any, fallback: float) -> float:
    if raw_value is None:
        return fallback
    try:
        parsed = float(raw_value)
    except (TypeError, ValueError):
        return fallback
    return max(0.25, parsed)


def _parse_positive_int(raw_value: Any) -> int | None:
    if raw_value is None:
        return None
    try:
        parsed = int(raw_value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def parse_endpoint_slices(
    payload: dict[str, Any],
    *,
    target_port_name: str | None = None,
    default_scheme: str = "http",
    default_port: int = 8000,
    default_role: BackendPoolRole = BackendPoolRole.COLOCATED,
    default_compute_scale: float = 1.0,
    extra_roles: dict[str, str] | None = None,
    extra_scales: dict[str, float] | None = None,
) -> list[BackendEndpoint]:
    """Parse Kubernetes discovery.k8s.io/v1 EndpointSlice or EndpointSliceList JSON."""
    kind = str(payload.get("kind", ""))
    raw_items = payload.get("items")
    if isinstance(raw_items, list):
        slices = [item for item in raw_items if isinstance(item, dict)]
    elif kind == "EndpointSlice" or "endpoints" in payload:
        slices = [payload]
    else:
        slices = []

    role_overrides = extra_roles or {}
    scale_overrides = extra_scales or {}
    discovered: dict[str, BackendEndpoint] = {}

    for slice_obj in slices:
        metadata = slice_obj.get("metadata") or {}
        slice_annotations = dict(metadata.get("annotations") or {})
        slice_labels = dict(metadata.get("labels") or {})
        ports = [p for p in (slice_obj.get("ports") or []) if isinstance(p, dict)]
        port = _extract_port(ports, target_port_name=target_port_name, default_port=default_port)

        slice_role = _parse_pool_role(
            slice_annotations.get("aip.io/pool-role") or slice_labels.get("aip.io/pool-role"),
            default_role,
        )
        slice_scale = _parse_positive_float(
            slice_annotations.get("aip.io/compute-scale")
            or slice_labels.get("aip.io/compute-scale"),
            default_compute_scale,
        )
        slice_blocks = _parse_positive_int(
            slice_annotations.get("aip.io/total-kv-blocks")
            or slice_labels.get("aip.io/total-kv-blocks")
        )

        for ep in slice_obj.get("endpoints") or []:
            if not isinstance(ep, dict):
                continue
            addresses = [str(a) for a in (ep.get("addresses") or []) if a]
            if not addresses:
                continue
            address = addresses[0]

            target_ref = ep.get("targetRef") or {}
            node_name = ep.get("nodeName")
            hostname = ep.get("hostname")
            if isinstance(target_ref.get("name"), str) and target_ref["name"]:
                backend_id = target_ref["name"]
            elif isinstance(hostname, str) and hostname:
                backend_id = hostname
            elif isinstance(node_name, str) and node_name:
                backend_id = f"{node_name}-{address}"
            else:
                backend_id = f"{address}:{port}"

            conditions = ep.get("conditions") or {}
            raw_ready = conditions.get("ready")
            ready = True if raw_ready is None else bool(raw_ready)
            raw_serving = conditions.get("serving")
            serving = ready if raw_serving is None else bool(raw_serving)
            terminating = bool(conditions.get("terminating", False))

            ep_annotations = dict(slice_annotations)
            if isinstance(ep.get("annotations"), dict):
                ep_annotations.update(
                    {str(k): str(v) for k, v in ep["annotations"].items()}
                )

            role = _parse_pool_role(
                role_overrides.get(backend_id)
                or ep_annotations.get("aip.io/pool-role"),
                slice_role,
            )
            scale = _parse_positive_float(
                scale_overrides.get(backend_id)
                if backend_id in scale_overrides
                else ep_annotations.get("aip.io/compute-scale"),
                slice_scale,
            )
            total_blocks = (
                _parse_positive_int(ep_annotations.get("aip.io/total-kv-blocks"))
                or slice_blocks
            )

            discovered[backend_id] = BackendEndpoint(
                backend_id=backend_id,
                base_url=f"{default_scheme}://{_format_host(address)}:{port}",
                ready=ready,
                serving=serving,
                terminating=terminating,
                pool_role=role,
                compute_scale=scale,
                total_kv_blocks=total_blocks,
                zone=str(ep["zone"]) if ep.get("zone") else None,
                annotations=ep_annotations,
            )

    return sorted(discovered.values(), key=lambda ep: ep.backend_id)


def diff_endpoints(
    previous: dict[str, BackendEndpoint],
    current: list[BackendEndpoint],
) -> EndpointDiff:
    """Compute incremental add, update, drain, and removal sets across snapshots."""
    current_map = {ep.backend_id: ep for ep in current}
    added: list[BackendEndpoint] = []
    updated: list[BackendEndpoint] = []
    draining: list[BackendEndpoint] = []

    for backend_id, ep in sorted(current_map.items()):
        prev = previous.get(backend_id)
        if prev is None:
            if ep.terminating:
                draining.append(ep)
            else:
                added.append(ep)
            continue

        if ep.terminating and not prev.terminating:
            draining.append(ep)
        elif ep != prev:
            updated.append(ep)

    removed_ids = sorted(bid for bid in previous if bid not in current_map)
    return EndpointDiff(
        added=added,
        updated=updated,
        draining=draining,
        removed_ids=removed_ids,
    )


class StaticConfigDiscovery:
    """In-memory service discovery provider backed by configured or test endpoints."""

    def __init__(self, endpoints: list[BackendEndpoint] | None = None) -> None:
        self._endpoints: list[BackendEndpoint] = list(endpoints or [])
        self._previous: dict[str, BackendEndpoint] = {}

    def set_endpoints(self, endpoints: list[BackendEndpoint]) -> None:
        self._endpoints = list(endpoints)

    async def discover_once(self) -> list[BackendEndpoint]:
        return list(self._endpoints)

    async def sync_diff(self) -> EndpointDiff:
        current = await self.discover_once()
        diff = diff_endpoints(self._previous, current)
        self._previous = {ep.backend_id: ep for ep in current}
        return diff

    async def close(self) -> None:
        return None


class K8sEndpointSliceDiscovery:
    """Kubernetes EndpointSlice poller translating pod readiness and draining state."""

    def __init__(
        self,
        namespace: str = "default",
        service_name: str = "",
        label_selector: str = "",
        api_server: str = "",
        *,
        default_scheme: str = "http",
        default_port: int = 8000,
        target_port_name: str | None = None,
        default_role: BackendPoolRole = BackendPoolRole.COLOCATED,
        default_compute_scale: float = 1.0,
        extra_roles: dict[str, str] | None = None,
        extra_scales: dict[str, float] | None = None,
        token_path: str = "/var/run/secrets/kubernetes.io/serviceaccount/token",
        ca_path: str = "/var/run/secrets/kubernetes.io/serviceaccount/ca.crt",
        client: httpx.AsyncClient | None = None,
        fetcher: Callable[[], Awaitable[dict[str, Any]]] | None = None,
    ) -> None:
        self.namespace = namespace or "default"
        self.service_name = service_name
        if label_selector:
            self.label_selector = label_selector
        elif service_name:
            self.label_selector = f"kubernetes.io/service-name={service_name}"
        else:
            self.label_selector = ""

        if api_server:
            self.api_server = api_server.rstrip("/")
        else:
            self.api_server = "https://kubernetes.default.svc"

        self._default_scheme = default_scheme
        self._default_port = default_port
        self._target_port_name = target_port_name
        self._default_role = default_role
        self._default_compute_scale = default_compute_scale
        self._extra_roles = dict(extra_roles or {})
        self._extra_scales = dict(extra_scales or {})
        self._token_path = Path(token_path)
        self._ca_path = Path(ca_path)
        self._fetcher = fetcher
        self._owns_client = client is None and fetcher is None
        self._client = client
        self._previous: dict[str, BackendEndpoint] = {}

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is not None:
            return self._client
        verify: str | bool = True
        if self._api_server_is_tls() and self._ca_path.is_file():
            verify = str(self._ca_path)
        headers: dict[str, str] = {"Accept": "application/json"}
        if self._token_path.is_file():
            token = self._token_path.read_text(encoding="utf-8").strip()
            if token:
                headers["Authorization"] = f"Bearer {token}"
        self._client = httpx.AsyncClient(
            base_url=self.api_server,
            headers=headers,
            verify=verify,
            timeout=httpx.Timeout(10.0, connect=3.0),
        )
        return self._client

    def _api_server_is_tls(self) -> bool:
        return self.api_server.startswith("https://")

    async def fetch_raw(self) -> dict[str, Any]:
        """Fetch raw EndpointSliceList JSON from Kubernetes API server or injected fetcher."""
        if self._fetcher is not None:
            return await self._fetcher()
        client = self._ensure_client()
        path = f"/apis/discovery.k8s.io/v1/namespaces/{self.namespace}/endpointslices"
        params = {"labelSelector": self.label_selector} if self.label_selector else None
        resp = await client.get(path, params=params)
        resp.raise_for_status()
        payload = resp.json()
        return payload if isinstance(payload, dict) else {}

    async def discover_once(self) -> list[BackendEndpoint]:
        payload = await self.fetch_raw()
        return parse_endpoint_slices(
            payload,
            target_port_name=self._target_port_name,
            default_scheme=self._default_scheme,
            default_port=self._default_port,
            default_role=self._default_role,
            default_compute_scale=self._default_compute_scale,
            extra_roles=self._extra_roles,
            extra_scales=self._extra_scales,
        )

    async def sync_diff(self) -> EndpointDiff:
        current = await self.discover_once()
        diff = diff_endpoints(self._previous, current)
        self._previous = {ep.backend_id: ep for ep in current}
        return diff

    async def close(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None
