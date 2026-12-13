"""Configuration dataclasses for basalt-swarm."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RouterSettings:
    """Runtime settings for the Basalt context-tiered swarm router."""

    host: str = "0.0.0.0"
    port: int = 8081
    upstream_url: str = "http://127.0.0.1:18081"
    backend_model: str = "qwen4"
    api_key: str | None = None
    poll_interval_s: float = 0.25
    guaranteed_1m_slots: int = 4
    elastic_headroom_ratio: float = 0.88
    default_output_reserve: int = 4096
    promotion_threshold: float = 0.85
    demotion_threshold: float = 0.50
    aging_512k_s: float = 45.0
    aging_1m_s: float = 90.0
    large_prefill_tokens: int = 4096
    max_concurrent_large_prefills: int = 1
    large_prefill_yield_wait_s: float = 20.0
    elastic_fast_reserve_slots: int = 2
    elastic_max_large_prefills: int = 1
    stock_pin_lanes: bool = True
    allow_spill_up: bool = True
    request_timeout_s: float = 1800.0
    max_body_bytes: int = 64 << 20
    token_cache_entries: int = 8192
    session_ttl_s: float = 3600.0
