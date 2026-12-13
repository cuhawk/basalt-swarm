"""Backend feature detection (StockBasalt vs TieredBasalt) and live telemetry polling."""
from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import httpx
import orjson

from basalt_swarm.tiers import ContextTier, parse_context_tier, tier_for_capacity


class BackendMode(StrEnum):
    """Detected Basalt backend capabilities."""

    STOCK_STREAMED = "stock_streamed"
    STOCK_ELASTIC = "stock_elastic"
    TIERED_FORK = "tiered_fork"


@dataclass(frozen=True, slots=True)
class SlotSnapshot:
    """Live telemetry for one engine batch slot."""

    id: int
    n_ctx: int
    tier: ContextTier
    state: str
    is_processing: bool
    ctx_used: int
    reservation_class: str = "standard"
    tok_s: float = 0.0
    reused: int | None = None


@dataclass(frozen=True, slots=True)
class BackendSnapshot:
    """Normalized state polled from Basalt /v1/status, /slots, and /metrics."""

    healthy: bool
    loaded: bool
    mode: BackendMode
    model_id: str
    max_context: int
    elastic_kv_ceiling: int | None
    serving_slots: int
    running_slots: int
    queued_slots: int
    slots: tuple[SlotSnapshot, ...] = ()
    experts_spilled_bytes: int = 0
    ram_avail_gib: float | None = None
    vram_used_mib: float | None = None
    vram_total_mib: float | None = None
    decode_tok_s: float = 0.0
    prefill_tok_s: float = 0.0
    conversation_restores: int = 0
    host_committed_gib: float | None = None
    host_budget_gib: float | None = None
    captured_at: float = field(default_factory=time.monotonic)


def _as_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return None


def _as_int(val: Any, default: int = 0) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    if isinstance(val, float):
        return int(val)
    return default


def parse_backend_snapshot(
    status_data: dict[str, Any],
    slots_data: list[dict[str, Any]] | None,
    metrics_data: dict[str, Any] | None = None,
) -> BackendSnapshot:
    """Build a normalized BackendSnapshot and auto-detect Stock vs Tiered backend mode."""
    ctx_obj = status_data.get("context") or {}
    conc_obj = status_data.get("concurrency") or {}
    vram_obj = status_data.get("vram") or {}
    machine_obj = status_data.get("machine") or {}
    gpu_obj = machine_obj.get("gpu") or {}
    ram_obj = machine_obj.get("ram") or {}

    model_id = str(status_data.get("model") or "qwen4")
    loaded = bool(status_data.get("loaded"))
    max_context = _as_int(ctx_obj.get("max_positions") or ctx_obj.get("native"), 1_048_576)
    ceiling_raw = ctx_obj.get("elastic_kv_ceiling")
    elastic_ceiling = _as_int(ceiling_raw) if ceiling_raw is not None else None
    serving_slots = _as_int(conc_obj.get("serving"), len(slots_data or ()))
    running_slots = _as_int(conc_obj.get("running"), 0)
    queued_slots = _as_int(conc_obj.get("queued"), 0)

    raw_slots = slots_data or []
    explicit_tiered = any(
        ("tier" in s or "cap" in s or "reservation_class" in s)
        for s in raw_slots
        if isinstance(s, dict)
    )
    distinct_caps = {
        _as_int(s.get("cap") or s.get("n_ctx"), max_context)
        for s in raw_slots
        if isinstance(s, dict)
    }
    is_tiered_fork = explicit_tiered or len(distinct_caps) > 1 or (
        len(distinct_caps) == 1 and next(iter(distinct_caps)) != max_context
    )

    if is_tiered_fork:
        mode = BackendMode.TIERED_FORK
    elif elastic_ceiling is not None or bool(vram_obj.get("elastic")):
        mode = BackendMode.STOCK_ELASTIC
    else:
        mode = BackendMode.STOCK_STREAMED

    parsed_slots: list[SlotSnapshot] = []
    for idx, row in enumerate(raw_slots):
        if not isinstance(row, dict):
            continue
        cap = _as_int(row.get("cap") or row.get("n_ctx"), max_context)
        tier_val = row.get("tier")
        tier = parse_context_tier(str(tier_val)) if isinstance(tier_val, str) and tier_val else None
        if tier is None:
            tier = tier_for_capacity(cap)
        res_class = str(
            row.get("reservation_class")
            or (("guaranteed" if tier is ContextTier.T1M else "best_effort") if is_tiered_fork else "standard")
        )
        parsed_slots.append(
            SlotSnapshot(
                id=_as_int(row.get("id"), idx),
                n_ctx=cap,
                tier=tier,
                state=str(row.get("state") or "idle"),
                is_processing=bool(row.get("is_processing")),
                ctx_used=_as_int(row.get("ctx_used"), 0),
                reservation_class=res_class,
                tok_s=_as_float(row.get("tok_s")) or 0.0,
                reused=_as_int(row.get("reused")) if row.get("reused") is not None else None,
            )
        )

    spilled_bytes = 0
    ram_avail_gib: float | None = None
    decode_tok_s = 0.0
    prefill_tok_s = 0.0
    conv_restores = 0
    host_committed_gib: float | None = None
    host_budget_gib: float | None = None

    if isinstance(metrics_data, dict):
        engine_m = metrics_data.get("engine") or {}
        live_m = metrics_data.get("live") or {}
        hw_m = metrics_data.get("hardware") or {}
        conv_m = metrics_data.get("conversation") or {}

        spill = engine_m.get("spill") or {}
        if isinstance(spill, dict):
            spilled_bytes = _as_int(spill.get("bytes"), 0)
        decode_tok_s = _as_float(live_m.get("tok_s")) or 0.0
        prefill_tok_s = _as_float(live_m.get("prefill_tok_s_mean")) or 0.0
        conv_restores = _as_int(conv_m.get("restored"), 0)

        ram_total = _as_float(hw_m.get("ram_total"))
        ram_used = _as_float(hw_m.get("ram_used"))
        if ram_total and ram_used is not None:
            # Basalt's ram_used already reflects MemTotal - MemAvailable (pinned CUDA/shmem KV is non-reclaimable).
            ram_avail_gib = round(max(0.0, (ram_total - ram_used) / (1024**3)), 2)

        host_committed_gib = _as_float(engine_m.get("host_committed_gib"))
        host_budget_gib = _as_float(engine_m.get("host_budget_gib"))

    if ram_avail_gib is None:
        used_g = _as_float(ram_obj.get("used_gib"))
        tot_g = _as_float(ram_obj.get("total_gib"))
        if used_g is not None and tot_g is not None:
            ram_avail_gib = round(max(0.0, tot_g - used_g), 2)

    host_kv = status_data.get("host_kv") or {}
    if isinstance(host_kv, dict):
        if host_committed_gib is None:
            host_committed_gib = _as_float(host_kv.get("committed_gib"))
        if host_budget_gib is None:
            host_budget_gib = _as_float(host_kv.get("budget_gib"))

    return BackendSnapshot(
        healthy=True,
        loaded=loaded,
        mode=mode,
        model_id=model_id,
        max_context=max_context,
        elastic_kv_ceiling=elastic_ceiling,
        serving_slots=max(serving_slots, len(parsed_slots)),
        running_slots=running_slots,
        queued_slots=queued_slots,
        slots=tuple(parsed_slots),
        experts_spilled_bytes=spilled_bytes,
        ram_avail_gib=ram_avail_gib,
        vram_used_mib=_as_float(gpu_obj.get("used_mib")),
        vram_total_mib=_as_float(gpu_obj.get("total_mib")),
        decode_tok_s=decode_tok_s,
        prefill_tok_s=prefill_tok_s,
        conversation_restores=conv_restores,
        host_committed_gib=host_committed_gib,
        host_budget_gib=host_budget_gib,
    )


def offline_snapshot(model_id: str = "qwen4") -> BackendSnapshot:
    return BackendSnapshot(
        healthy=False,
        loaded=False,
        mode=BackendMode.STOCK_STREAMED,
        model_id=model_id,
        max_context=1_048_576,
        elastic_kv_ceiling=None,
        serving_slots=0,
        running_slots=0,
        queued_slots=0,
    )


class BasaltAdapter:
    """Periodic telemetry poller and feature detector for an upstream Basalt server."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        upstream_url: str,
        *,
        api_key: str | None = None,
        poll_interval_s: float = 0.25,
        default_model: str = "qwen4",
        on_snapshot: Callable[[BackendSnapshot], None] | None = None,
    ) -> None:
        self._client = client
        self._base = upstream_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._poll_interval_s = poll_interval_s
        self._default_model = default_model
        self._on_snapshot = on_snapshot
        self.snapshot: BackendSnapshot = offline_snapshot(default_model)
        self.last_error: str | None = None
        self._last_metrics: dict[str, Any] | None = None
        self._tick = 0
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()

    async def _get_json(self, path: str) -> Any:
        resp = await self._client.get(self._base + path, headers=self._headers, timeout=3.0)
        resp.raise_for_status()
        return orjson.loads(resp.content)

    async def refresh(self, *, fetch_metrics: bool | None = None) -> BackendSnapshot:
        want_metrics = (self._tick % 4 == 0) if fetch_metrics is None else fetch_metrics
        self._tick += 1
        try:
            coros = [self._get_json("/v1/status"), self._get_json("/slots")]
            if want_metrics:
                coros.append(self._get_json("/metrics"))
            results = await asyncio.gather(*coros)
            status_data = results[0] if isinstance(results[0], dict) else {}
            slots_data = results[1] if isinstance(results[1], list) else []
            if want_metrics and len(results) == 3 and isinstance(results[2], dict):
                self._last_metrics = results[2]
            snap = parse_backend_snapshot(status_data, slots_data, self._last_metrics)
            self.snapshot = snap
            self.last_error = None
        except (httpx.HTTPError, ValueError) as exc:
            self.last_error = str(exc)
            self.snapshot = offline_snapshot(self._default_model)
        if self._on_snapshot is not None:
            self._on_snapshot(self.snapshot)
        return self.snapshot

    def start(self) -> None:
        if self._task is None:
            self._stop.clear()
            self._task = asyncio.create_task(self._run_loop(), name="basalt-poller")

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def _run_loop(self) -> None:
        while not self._stop.is_set():
            await self.refresh()
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self._poll_interval_s)
            except TimeoutError:
                continue
