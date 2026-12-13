from __future__ import annotations

import json
from pathlib import Path

import httpx
import orjson
from rich.console import Console

from basalt_swarm.bench import generate_mixed_swarm_trace, replay_trace
from basalt_swarm.cli import build_parser, settings_from_args
from basalt_swarm.config import RouterSettings
from basalt_swarm.proxy import create_app
from basalt_swarm.tui import render_dashboard
from tests.test_proxy import FakeBasaltTransport

FIXTURES = Path(__file__).parent / "fixtures" / "stock_v073"


def test_cli_defaults_bind_all_interfaces_on_8081() -> None:
    parser = build_parser()
    args = parser.parse_args(["serve", "--upstream", "http://127.0.0.1:18081"])
    cfg = settings_from_args(args)
    assert cfg.host == "0.0.0.0"
    assert cfg.port == 8081
    assert cfg.upstream_url == "http://127.0.0.1:18081"

    args2 = parser.parse_args(
        [
            "serve",
            "--port",
            "8085",
            "--guaranteed-1m-slots",
            "3",
            "--elastic-headroom",
            "0.85",
            "--no-stock-pin-lanes",
        ]
    )
    cfg2 = settings_from_args(args2)
    assert cfg2.port == 8085
    assert cfg2.guaranteed_1m_slots == 3
    assert cfg2.elastic_headroom_ratio == 0.85
    assert cfg2.stock_pin_lanes is False


def test_render_dashboard_displays_mode_spill_slots_and_queues() -> None:
    slots = json.loads((FIXTURES / "slots.json").read_text(encoding="utf-8"))
    swarm_status = {
        "service": "basalt-swarm",
        "upstream_url": "http://127.0.0.1:18081",
        "process": {"rss_mib": 44.2},
        "adapter": {
            "healthy": True,
            "loaded": True,
            "mode": "stock_streamed",
            "model": "qwen4",
            "max_context": 1_048_576,
            "elastic_kv_ceiling": None,
            "serving_slots": 6,
            "running_slots": 1,
            "experts_spilled_bytes": 8_511_237_280,
            "ram_avail_gib": 5.1,
            "vram_used_mib": 14784.0,
            "vram_total_mib": 16303.0,
            "decode_tok_s": 193.6,
            "prefill_tok_s": 9840.0,
            "conversation_restores": 2,
            "host_committed_gib": None,
            "host_budget_gib": None,
        },
        "scheduler": {
            "active_leases": 1,
            "reserved_tokens": 262_144,
            "queue_total": 0,
            "queue_by_tier": {"256k": 0, "512k": 0, "1m": 0},
            "tracked_sessions": 3,
            "active_lanes": ["swarm-lane-fast-0"],
            "active_slots": [],
        },
        "recent_events": [
            {
                "path": "/v1/chat/completions",
                "tier": "256k",
                "lane": "swarm-lane-fast-0",
                "prompt_tokens": 1200,
                "matched_prefix": 900,
                "e2e_s": 0.42,
                "status": 200,
            }
        ],
    }

    console = Console(record=True, width=120)
    console.print(render_dashboard(swarm_status, slots))
    out = console.export_text()
    assert "stock_streamed" in out
    assert "44.2" in out
    assert "7.93" in out or "8.5" in out or "SSD" in out
    assert "swarm-lane-fast-0" in out


def test_generate_mixed_swarm_trace_is_deterministic() -> None:
    t1 = generate_mixed_swarm_trace(seed=42, num_1m=6, num_512k=4, num_256k=10, prompt_salt="run-a")
    t2 = generate_mixed_swarm_trace(seed=42, num_1m=6, num_512k=4, num_256k=10, prompt_salt="run-a")
    t3 = generate_mixed_swarm_trace(seed=42, num_1m=6, num_512k=4, num_256k=10, prompt_salt="run-b")
    assert len(t1) == 20
    assert orjson.dumps(t1) == orjson.dumps(t2)
    assert orjson.dumps(t1) != orjson.dumps(t3)
    tiers = {ev["tier"] for ev in t1}
    endpoints = {ev["endpoint"] for ev in t1}
    assert tiers == {"1m", "512k", "256k"}
    assert {"/v1/chat/completions", "/v1/messages"} <= endpoints


async def test_replay_trace_measures_ttft_throughput_and_tool_call_parity() -> None:
    transport = FakeBasaltTransport(mode="stock_streamed", serving=5)
    app = create_app(RouterSettings(backend_model="qwen4"), transport=transport, auto_poll=False)
    await app.state.router.adapter.refresh()

    trace = generate_mixed_swarm_trace(seed=7, num_1m=2, num_512k=2, num_256k=4, prompt_kb=1)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        summary = await replay_trace(client, trace, target_model="qwen4", use_tier_aliases=True)

    assert summary["total_requests"] == 8
    assert summary["errors"] == 0
    assert summary["tool_calls_total"] > 0
    assert summary["tool_calls_valid"] == summary["tool_calls_total"]
    assert summary["invalid_tool_calls"] == []
    assert summary["tiers"]["256k"]["count"] == 4
    assert summary["tiers"]["256k"]["p95_ttft_s"] >= 0.0
