"""Prometheus telemetry registry and runtime RSS/scheduler metrics for basalt-swarm."""
from __future__ import annotations

import psutil
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from basalt_swarm.adapter import BackendSnapshot
from basalt_swarm.tiers import ContextTier

_PROCESS = psutil.Process()


class SwarmMetrics:
    """Isolated Prometheus registry tracking scheduler, stream, and process health."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests_total = Counter(
            "basalt_swarm_requests_total",
            "Total requests handled by endpoint, resolved tier, and HTTP status.",
            ["endpoint", "tier", "status"],
            registry=self.registry,
        )
        self.tier_promotions_total = Counter(
            "basalt_swarm_tier_promotions_total",
            "Total automatic session tier promotions.",
            ["from_tier", "to_tier"],
            registry=self.registry,
        )
        self.tier_demotions_total = Counter(
            "basalt_swarm_tier_demotions_total",
            "Total post-compaction session tier demotions.",
            ["from_tier", "to_tier"],
            registry=self.registry,
        )
        self.cancellations_total = Counter(
            "basalt_swarm_cancellations_total",
            "Total client disconnects/cancellations propagated by phase.",
            ["phase"],
            registry=self.registry,
        )
        self.prefix_matched_tokens_total = Counter(
            "basalt_swarm_prefix_matched_tokens_total",
            "Total prompt tokens matched via router prefix signature.",
            registry=self.registry,
        )
        self.ttft_seconds = Histogram(
            "basalt_swarm_ttft_seconds",
            "Time to first non-keepalive SSE event or response by tier.",
            ["tier"],
            buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0, 60.0),
            registry=self.registry,
        )
        self.queue_wait_seconds = Histogram(
            "basalt_swarm_queue_wait_seconds",
            "Scheduler admission queue wait time in seconds.",
            ["tier"],
            buckets=(0.001, 0.005, 0.025, 0.1, 0.5, 1.0, 2.5, 5.0, 15.0, 30.0, 60.0),
            registry=self.registry,
        )
        self.e2e_seconds = Histogram(
            "basalt_swarm_e2e_seconds",
            "End-to-end request duration in seconds.",
            ["tier"],
            buckets=(0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 180.0, 600.0),
            registry=self.registry,
        )
        self.queue_depth = Gauge(
            "basalt_swarm_queue_depth",
            "Current queued requests by tier.",
            ["tier"],
            registry=self.registry,
        )
        self.active_leases = Gauge(
            "basalt_swarm_active_leases",
            "Current active requests holding a scheduler lease.",
            registry=self.registry,
        )
        self.reserved_tokens = Gauge(
            "basalt_swarm_reserved_tokens",
            "Total KV tokens reserved across active leases.",
            registry=self.registry,
        )
        self.rss_bytes = Gauge(
            "basalt_swarm_rss_bytes",
            "Resident Set Size (RSS) of the basalt-swarm router process in bytes.",
            registry=self.registry,
        )
        self.backend_spilled_bytes = Gauge(
            "basalt_swarm_backend_experts_spilled_bytes",
            "Backend MoE expert bytes spilled to SSD.",
            registry=self.registry,
        )
        self.backend_decode_tok_s = Gauge(
            "basalt_swarm_backend_decode_tok_s",
            "Backend live decode tokens per second.",
            registry=self.registry,
        )
        self.backend_vram_used_mib = Gauge(
            "basalt_swarm_backend_vram_used_mib",
            "Backend GPU VRAM used in MiB.",
            registry=self.registry,
        )
        self.backend_ram_avail_gib = Gauge(
            "basalt_swarm_backend_ram_avail_gib",
            "Backend available host RAM in GiB.",
            registry=self.registry,
        )

    def sync_gauges(
        self,
        *,
        queue_by_tier: dict[ContextTier, int],
        active_leases: int,
        reserved_tokens: int,
        snap: BackendSnapshot | None,
    ) -> float:
        rss = float(_PROCESS.memory_info().rss)
        self.rss_bytes.set(rss)
        self.active_leases.set(active_leases)
        self.reserved_tokens.set(reserved_tokens)
        for tier, depth in queue_by_tier.items():
            self.queue_depth.labels(tier=tier.value).set(depth)
        if snap is not None:
            self.backend_spilled_bytes.set(snap.experts_spilled_bytes)
            self.backend_decode_tok_s.set(snap.decode_tok_s)
            if snap.vram_used_mib is not None:
                self.backend_vram_used_mib.set(snap.vram_used_mib)
            if snap.ram_avail_gib is not None:
                self.backend_ram_avail_gib.set(snap.ram_avail_gib)
        return rss / (1024 * 1024)

    def render_prometheus(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST
