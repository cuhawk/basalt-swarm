"""Context tier definitions, model aliases, session extraction, and tier resolution."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

CTX_SLACK = 8  # Basalt requires prompt_tokens + max_new + 8 <= context_cap.

# Exact precedence order from Basalt serve/handler.py (never includes x-client-request-id).
SESSION_HEADERS: tuple[str, ...] = (
    "x-opencode-session-id",
    "x-opencode-session",
    "x-llm-flow-id",
    "x-claude-code-session-id",
    "x-session-id",
    "x-session-affinity",
    "x-grok-conv-id",
    "x-grok-session-id",
)


class InvalidTierError(ValueError):
    """Raised when an explicit X-Context-Tier value is unrecognized."""


class ContextOverflowError(ValueError):
    """Raised when prompt + output budget + CTX_SLACK exceeds the allowed context tier."""


class ContextTier(StrEnum):
    """Supported context slot tiers ordered from smallest to largest."""

    T256K = "256k"
    T512K = "512k"
    T1M = "1m"

    @property
    def capacity(self) -> int:
        return _TIER_CAPACITY[self]

    @property
    def priority(self) -> int:
        """Higher priority runs first by default (short tool runners beat 1M prefills)."""
        return _TIER_PRIORITY[self]

    def next_larger(self) -> ContextTier | None:
        if self is ContextTier.T256K:
            return ContextTier.T512K
        if self is ContextTier.T512K:
            return ContextTier.T1M
        return None

    def next_smaller(self) -> ContextTier | None:
        if self is ContextTier.T1M:
            return ContextTier.T512K
        if self is ContextTier.T512K:
            return ContextTier.T256K
        return None


_TIER_CAPACITY: dict[ContextTier, int] = {
    ContextTier.T256K: 262_144,
    ContextTier.T512K: 524_288,
    ContextTier.T1M: 1_048_576,
}

_TIER_PRIORITY: dict[ContextTier, int] = {
    ContextTier.T256K: 300,
    ContextTier.T512K: 200,
    ContextTier.T1M: 100,
}

ORDERED_TIERS: tuple[ContextTier, ...] = (
    ContextTier.T256K,
    ContextTier.T512K,
    ContextTier.T1M,
)

_TIER_ALIASES: dict[str, ContextTier] = {
    "256k": ContextTier.T256K,
    "512k": ContextTier.T512K,
    "1m": ContextTier.T1M,
}


@dataclass(frozen=True, slots=True)
class TierDecision:
    """Resolved context tier along with provenance and session transition flags."""

    tier: ContextTier
    source: str
    required_tokens: int
    promoted: bool = False
    demoted: bool = False


def parse_context_tier(raw: str | None) -> ContextTier | None:
    """Parse X-Context-Tier header; returns None for unset/'auto', raises InvalidTierError."""
    if raw is None:
        return None
    norm = raw.strip().lower()
    if not norm or norm == "auto":
        return None
    tier = _TIER_ALIASES.get(norm)
    if tier is None:
        raise InvalidTierError(
            f"unknown X-Context-Tier {raw!r}: expected 256k, 512k, 1m, or auto"
        )
    return tier


def parse_model_alias(
    raw_model: str | None,
    default_backend: str = "qwen4",
) -> tuple[str, ContextTier | None]:
    """Split `<model>:<tier>` into (backend_model, ContextTier | None)."""
    if not raw_model or not isinstance(raw_model, str):
        return default_backend, None
    name, sep, suffix = raw_model.rpartition(":")
    if not sep or not name:
        return raw_model, None
    low = suffix.strip().lower()
    if low == "auto":
        return name, None
    tier = _TIER_ALIASES.get(low)
    if tier is not None:
        return name, tier
    return raw_model, None


def extract_session_id(
    headers: Mapping[str, str],
    payload: Mapping[str, Any] | None = None,
) -> str | None:
    """Extract session ID following Basalt's exact header priority and body fallback."""
    lowered = {k.lower(): v for k, v in headers.items()}
    for name in SESSION_HEADERS:
        val = (lowered.get(name) or "").strip()
        if val:
            return val
    if payload:
        body_sid = payload.get("session_id")
        if isinstance(body_sid, str) and body_sid.strip():
            return body_sid.strip()
    return None


def tier_for_capacity(n_ctx: int) -> ContextTier:
    """Map a physical slot capacity to its canonical ContextTier."""
    if n_ctx <= ContextTier.T256K.capacity:
        return ContextTier.T256K
    if n_ctx <= ContextTier.T512K.capacity:
        return ContextTier.T512K
    return ContextTier.T1M


def _smallest_fitting_tier(required_tokens: int, min_required_tokens: int) -> ContextTier:
    for tier in ORDERED_TIERS:
        if required_tokens <= tier.capacity:
            return tier
    if min_required_tokens <= ContextTier.T1M.capacity:
        return ContextTier.T1M
    raise ContextOverflowError(
        f"request requires at least {min_required_tokens} tokens (including {CTX_SLACK}-token margin), "
        f"which exceeds maximum 1m context ({ContextTier.T1M.capacity})"
    )


def resolve_tier(
    *,
    header_tier: str | None,
    alias_tier: ContextTier | None,
    session_tier: ContextTier | None,
    prompt_tokens: int,
    requested_max_tokens: int | None,
    default_output_reserve: int = 4096,
    promotion_threshold: float = 0.85,
    demotion_threshold: float = 0.50,
) -> TierDecision:
    """Resolve effective context tier using strict priority order:
    1. X-Context-Tier header (unless 'auto')
    2. Model alias suffix (:256k / :512k / :1m)
    3. Session history (with threshold promotion & post-compaction demotion)
    4. Exact prompt_tokens + output budget + CTX_SLACK
    """
    explicit_header = parse_context_tier(header_tier)
    has_explicit_budget = requested_max_tokens is not None and requested_max_tokens > 0
    budget_val = int(requested_max_tokens) if requested_max_tokens is not None and requested_max_tokens > 0 else 0
    output_budget = budget_val if has_explicit_budget else default_output_reserve
    required = prompt_tokens + output_budget + CTX_SLACK
    min_required = prompt_tokens + (budget_val if has_explicit_budget else 1) + CTX_SLACK

    if explicit_header is not None:
        if min_required > explicit_header.capacity:
            raise ContextOverflowError(
                f"prompt ({prompt_tokens}) + output ({output_budget}) + {CTX_SLACK} exceeds "
                f"explicit X-Context-Tier {explicit_header.value} ({explicit_header.capacity})"
            )
        return TierDecision(
            tier=explicit_header,
            source="header",
            required_tokens=min(required, explicit_header.capacity),
        )

    if alias_tier is not None:
        if min_required > alias_tier.capacity:
            raise ContextOverflowError(
                f"prompt ({prompt_tokens}) + output ({output_budget}) + {CTX_SLACK} exceeds "
                f"model tier {alias_tier.value} ({alias_tier.capacity})"
            )
        return TierDecision(
            tier=alias_tier,
            source="alias",
            required_tokens=min(required, alias_tier.capacity),
        )

    fit_tier = _smallest_fitting_tier(required, min_required)
    effective_required = min(required, fit_tier.capacity)

    if session_tier is not None:
        if min_required > session_tier.capacity or required > session_tier.capacity or prompt_tokens >= int(
            session_tier.capacity * promotion_threshold
        ):
            target = session_tier.next_larger()
            promoted_tier = fit_tier if target is None or fit_tier.capacity > target.capacity else target
            if min_required > promoted_tier.capacity:
                raise ContextOverflowError(
                    f"prompt ({prompt_tokens}) + {CTX_SLACK} exceeds max tier 1m"
                )
            if promoted_tier is not session_tier:
                return TierDecision(
                    tier=promoted_tier,
                    source="session_promote",
                    required_tokens=min(required, promoted_tier.capacity),
                    promoted=True,
                )
        smaller = session_tier.next_smaller()
        if (
            smaller is not None
            and required <= smaller.capacity
            and prompt_tokens < int(smaller.capacity * demotion_threshold)
        ):
            target_small = fit_tier if fit_tier.capacity <= smaller.capacity else smaller
            return TierDecision(
                tier=target_small,
                source="session_demote",
                required_tokens=min(required, target_small.capacity),
                demoted=True,
            )
        return TierDecision(
            tier=session_tier,
            source="session",
            required_tokens=min(required, session_tier.capacity),
        )

    return TierDecision(tier=fit_tier, source="auto", required_tokens=effective_required)
