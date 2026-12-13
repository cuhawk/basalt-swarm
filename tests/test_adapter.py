from __future__ import annotations

import json
from pathlib import Path

from basalt_swarm.adapter import (
    BackendMode,
    BasaltAdapter,
    parse_backend_snapshot,
)
from basalt_swarm.tiers import ContextTier

FIXTURES = Path(__file__).parent / "fixtures" / "stock_v073"


def _load(name: str) -> dict | list:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def test_parse_stock_v073_streamed_fixtures() -> None:
    status = _load("status.json")
    slots = _load("slots.json")
    metrics = _load("metrics.json")

    snap = parse_backend_snapshot(status, slots, metrics)
    assert snap.healthy is True
    assert snap.loaded is True
    assert snap.mode is BackendMode.STOCK_STREAMED
    assert snap.model_id == "qwen4"
    assert snap.max_context == 1_048_576
    assert snap.elastic_kv_ceiling is None
    assert snap.serving_slots == 6
    assert len(snap.slots) == 6
    assert all(s.tier is ContextTier.T1M for s in snap.slots)
    assert snap.experts_spilled_bytes == 8_511_237_280
    assert snap.vram_used_mib == 14784.0
    assert snap.ram_avail_gib is not None and 4.0 < snap.ram_avail_gib < 6.5


def test_parse_stock_elastic_mode_detects_ceiling() -> None:
    status = _load("status.json")
    slots = _load("slots.json") * 2
    for idx, row in enumerate(slots):
        slots[idx] = {**row, "id": idx}
    status["context"]["elastic_kv_ceiling"] = 1_490_944
    status["concurrency"]["serving"] = 12
    status["vram"]["elastic"] = True

    snap = parse_backend_snapshot(status, slots, _load("metrics.json"))
    assert snap.mode is BackendMode.STOCK_ELASTIC
    assert snap.elastic_kv_ceiling == 1_490_944
    assert snap.serving_slots == 12


def test_parse_tiered_fork_detects_heterogeneous_slots_and_host_slabs() -> None:
    status = _load("status.json")
    status["host_kv"] = {"committed_gib": 3.25, "budget_gib": 30.0}
    slots = [
        {
            "id": 0,
            "n_ctx": 1_048_576,
            "cap": 1_048_576,
            "tier": "1m",
            "reservation_class": "guaranteed",
            "state": "idle",
            "is_processing": False,
            "ctx_used": 0,
        },
        {
            "id": 1,
            "n_ctx": 524_288,
            "cap": 524_288,
            "tier": "512k",
            "reservation_class": "best_effort",
            "state": "decoding",
            "is_processing": True,
            "ctx_used": 120_000,
            "tok_s": 28.4,
        },
        {
            "id": 2,
            "n_ctx": 262_144,
            "cap": 262_144,
            "tier": "256k",
            "reservation_class": "best_effort",
            "state": "idle",
            "is_processing": False,
            "ctx_used": 0,
        },
    ]
    snap = parse_backend_snapshot(status, slots, None)
    assert snap.mode is BackendMode.TIERED_FORK
    assert len(snap.slots) == 3
    assert snap.slots[0].tier is ContextTier.T1M
    assert snap.slots[0].reservation_class == "guaranteed"
    assert snap.slots[1].tier is ContextTier.T512K
    assert snap.slots[1].reservation_class == "best_effort"
    assert snap.slots[1].ctx_used == 120_000
    assert snap.slots[2].tier is ContextTier.T256K
    assert snap.host_committed_gib == 3.25
    assert snap.host_budget_gib == 30.0


async def test_adapter_refresh_handles_unreachable_backend_gracefully() -> None:
    import httpx

    transport = httpx.MockTransport(lambda req: (_ for _ in ()).throw(httpx.ConnectError("refused")))
    async with httpx.AsyncClient(transport=transport) as client:
        adapter = BasaltAdapter(client, "http://127.0.0.1:19999")
        snap = await adapter.refresh()
        assert snap.healthy is False
        assert snap.loaded is False
        assert adapter.last_error is not None
