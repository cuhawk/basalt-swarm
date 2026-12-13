"""Live terminal dashboard for basalt-swarm."""
from __future__ import annotations

import time
from typing import Any

import httpx
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


def render_dashboard(swarm_status: dict[str, Any], slots: list[dict[str, Any]] | None = None) -> Group:
    """Build a Rich renderable snapshot of router health, slots, queues, and recent events."""
    adapter = swarm_status.get("adapter") or {}
    sched = swarm_status.get("scheduler") or {}
    proc = swarm_status.get("process") or {}

    mode = str(adapter.get("mode") or "unknown")
    model = str(adapter.get("model") or "qwen4")
    loaded = bool(adapter.get("loaded"))
    vram_used = adapter.get("vram_used_mib")
    vram_total = adapter.get("vram_total_mib")
    ram_avail = adapter.get("ram_avail_gib")
    spilled = int(adapter.get("experts_spilled_bytes") or 0)
    spilled_gib = spilled / (1024**3)
    decode_tps = float(adapter.get("decode_tok_s") or 0.0)
    prefill_tps = float(adapter.get("prefill_tok_s") or 0.0)
    restores = int(adapter.get("conversation_restores") or 0)
    rss_mib = float(proc.get("rss_mib") or 0.0)
    host_committed = adapter.get("host_committed_gib")
    host_budget = adapter.get("host_budget_gib")

    header = Text()
    header.append("basalt-swarm ", style="bold cyan")
    header.append(f"[{mode}] ", style="bold magenta")
    header.append("READY " if loaded else "OFFLINE ", style="bold green" if loaded else "bold red")
    header.append(f"model={model}  ")
    header.append(f"decode={decode_tps:.1f} t/s  prefill={prefill_tps:.0f} t/s  ")
    if vram_used is not None and vram_total is not None:
        header.append(f"VRAM={vram_used:.0f}/{vram_total:.0f} MiB  ")
    if ram_avail is not None:
        header.append(f"RAM_avail={ram_avail:.2f} GiB  ")
    spill_style = "bold green" if spilled == 0 else "bold yellow"
    header.append(f"SSD_spill={spilled_gib:.2f} GiB  ", style=spill_style)
    header.append(f"restores={restores}  router_RSS={rss_mib:.1f} MiB", style="cyan")
    if host_committed is not None and host_budget is not None:
        header.append(f"  host_kv={host_committed:.2f}/{host_budget:.2f} GiB")

    q_by_tier = sched.get("queue_by_tier") or {}
    q_line = (
        f"Active leases: {sched.get('active_leases', 0)} | "
        f"Reserved tokens: {sched.get('reserved_tokens', 0):,} | "
        f"Queues [256k={q_by_tier.get('256k', 0)}, 512k={q_by_tier.get('512k', 0)}, 1m={q_by_tier.get('1m', 0)}] | "
        f"Sessions: {sched.get('tracked_sessions', 0)} | "
        f"Active lanes: {', '.join(sched.get('active_lanes') or []) or '-'}"
    )

    slot_tbl = Table(title="Backend Slots", expand=True)
    slot_tbl.add_column("ID", justify="right", style="cyan")
    slot_tbl.add_column("Tier/Cap", style="magenta")
    slot_tbl.add_column("Class")
    slot_tbl.add_column("State")
    slot_tbl.add_column("Ctx Used", justify="right")
    slot_tbl.add_column("tok/s", justify="right")
    slot_tbl.add_column("Reused", justify="right")

    for row in slots or []:
        n_ctx = int(row.get("cap") or row.get("n_ctx") or 0)
        tier_label = row.get("tier") or (
            "1m" if n_ctx >= 1_048_576 else ("512k" if n_ctx >= 524_288 else "256k")
        )
        state = str(row.get("state") or "idle")
        state_style = "green" if state == "decoding" else ("yellow" if state == "prefill" else "dim")
        slot_tbl.add_row(
            str(row.get("id", "-")),
            f"{tier_label} ({n_ctx:,})",
            str(row.get("reservation_class") or "standard"),
            Text(state, style=state_style),
            f"{int(row.get('ctx_used') or 0):,}",
            f"{float(row.get('tok_s') or 0.0):.1f}",
            str(row.get("reused") if row.get("reused") is not None else "-"),
        )

    ev_tbl = Table(title="Recent Routed Requests", expand=True)
    ev_tbl.add_column("Endpoint")
    ev_tbl.add_column("Tier", style="magenta")
    ev_tbl.add_column("Lane / Session", style="cyan")
    ev_tbl.add_column("Prompt", justify="right")
    ev_tbl.add_column("Prefix Hit", justify="right")
    ev_tbl.add_column("E2E (s)", justify="right")
    ev_tbl.add_column("Status", justify="right")

    for ev in reversed((swarm_status.get("recent_events") or [])[-10:]):
        ev_tbl.add_row(
            str(ev.get("path") or ""),
            str(ev.get("tier") or ""),
            str(ev.get("lane") or ""),
            f"{int(ev.get('prompt_tokens') or 0):,}",
            f"{int(ev.get('matched_prefix') or 0):,}",
            f"{float(ev.get('e2e_s') or 0.0):.3f}",
            str(ev.get("status") or ""),
        )

    return Group(
        Panel(Group(header, Text(q_line, style="white")), title="Router Telemetry"),
        slot_tbl,
        ev_tbl,
    )


def run_top(url: str, interval_s: float = 0.5) -> None:
    """Poll /swarm/status and /slots and render live terminal dashboard."""
    base = url.rstrip("/")
    console = Console()
    with httpx.Client(timeout=3.0) as client, Live(console=console, refresh_per_second=4) as live:
        while True:
            try:
                st = client.get(f"{base}/swarm/status").json()
                sl = client.get(f"{base}/slots").json()
                live.update(render_dashboard(st, sl if isinstance(sl, list) else []))
            except KeyboardInterrupt:
                break
            except Exception as exc:
                live.update(Panel(f"[red]Waiting for {base}: {exc}[/red]", title="basalt-swarm top"))
            time.sleep(interval_s)
