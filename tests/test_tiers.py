from __future__ import annotations

import pytest

from basalt_swarm.config import RouterSettings
from basalt_swarm.tiers import (
    CTX_SLACK,
    ContextOverflowError,
    ContextTier,
    InvalidTierError,
    extract_session_id,
    parse_model_alias,
    resolve_tier,
)


def test_default_router_settings_bind_all_interfaces() -> None:
    cfg = RouterSettings()
    assert cfg.host == "0.0.0.0"
    assert cfg.port == 8081
    assert cfg.elastic_headroom_ratio == pytest.approx(0.88)


@pytest.mark.parametrize(
    ("raw_model", "want_backend", "want_tier"),
    [
        ("qwen4:1m", "qwen4", ContextTier.T1M),
        ("qwen4:512k", "qwen4", ContextTier.T512K),
        ("qwen4:256k", "qwen4", ContextTier.T256K),
        ("qwen4:AUTO", "qwen4", None),
        ("qwen4", "qwen4", None),
        ("custom-model:512k", "custom-model", ContextTier.T512K),
        ("org/model:latest", "org/model:latest", None),
        (None, "qwen4", None),
    ],
)
def test_parse_model_alias_extracts_backend_and_tier(
    raw_model: str | None,
    want_backend: str,
    want_tier: ContextTier | None,
) -> None:
    backend, tier = parse_model_alias(raw_model, default_backend="qwen4")
    assert backend == want_backend
    assert tier is want_tier


def test_extract_session_id_matches_basalt_header_priority() -> None:
    headers = {
        "x-client-request-id": "req-only-ignored",
        "x-session-id": "sess-generic",
        "x-claude-code-session-id": "sess-cc",
        "x-opencode-session-id": "sess-oc",
    }
    assert extract_session_id(headers, {"session_id": "sess-body"}) == "sess-oc"

    headers2 = {"x-client-request-id": "req-only-ignored", "x-session-affinity": "sess-aff"}
    assert extract_session_id(headers2, {"session_id": "sess-body"}) == "sess-aff"

    assert extract_session_id({"x-client-request-id": "req-only"}, {"session_id": "sess-body"}) == "sess-body"
    assert extract_session_id({"x-client-request-id": "req-only"}, {}) is None


def test_resolve_tier_priority_header_beats_alias_beats_session_beats_tokens() -> None:
    # Header wins over alias and session history
    d = resolve_tier(
        header_tier="256k",
        alias_tier=ContextTier.T1M,
        session_tier=ContextTier.T512K,
        prompt_tokens=10_000,
        requested_max_tokens=1024,
    )
    assert d.tier is ContextTier.T256K
    assert d.source == "header"

    # Alias wins over session history and auto-fit
    d2 = resolve_tier(
        header_tier=None,
        alias_tier=ContextTier.T512K,
        session_tier=ContextTier.T256K,
        prompt_tokens=10_000,
        requested_max_tokens=1024,
    )
    assert d2.tier is ContextTier.T512K
    assert d2.source == "alias"

    # Header "auto" delegates to session / token sizing rather than failing
    d3 = resolve_tier(
        header_tier="auto",
        alias_tier=ContextTier.T1M,
        session_tier=None,
        prompt_tokens=10_000,
        requested_max_tokens=1024,
    )
    assert d3.tier is ContextTier.T1M
    assert d3.source == "alias"


def test_resolve_tier_invalid_header_raises_invalid_tier_error() -> None:
    with pytest.raises(InvalidTierError, match="128k"):
        resolve_tier(
            header_tier="128k",
            alias_tier=None,
            session_tier=None,
            prompt_tokens=100,
            requested_max_tokens=128,
        )


def test_resolve_tier_accounts_for_output_budget_and_ctx_slack() -> None:
    # Exact boundary: 262144 - 8 - 1024 = 261112 fits 256k; +1 token overflows into 512k.
    fits = resolve_tier(
        header_tier=None,
        alias_tier=None,
        session_tier=None,
        prompt_tokens=262_144 - CTX_SLACK - 1024,
        requested_max_tokens=1024,
    )
    assert fits.tier is ContextTier.T256K

    spills = resolve_tier(
        header_tier=None,
        alias_tier=None,
        session_tier=None,
        prompt_tokens=262_144 - CTX_SLACK - 1024 + 1,
        requested_max_tokens=1024,
    )
    assert spills.tier is ContextTier.T512K
    assert spills.source == "auto"

    # When max_tokens is omitted (0/-1/None), default_output_reserve still guards boundary
    boundary = resolve_tier(
        header_tier=None,
        alias_tier=None,
        session_tier=None,
        prompt_tokens=260_000,
        requested_max_tokens=None,
        default_output_reserve=4096,
    )
    assert boundary.tier is ContextTier.T512K


def test_resolve_tier_session_promotes_at_threshold_and_demotes_only_after_compaction() -> None:
    # At 85% of 256k (222,823 tokens), promote preemptively to 512k
    promoted = resolve_tier(
        header_tier=None,
        alias_tier=None,
        session_tier=ContextTier.T256K,
        prompt_tokens=223_000,
        requested_max_tokens=512,
        promotion_threshold=0.85,
    )
    assert promoted.tier is ContextTier.T512K
    assert promoted.promoted is True

    # Slight shrinkage after 512k session (e.g. 200k tokens) stays in 512k (no thrashing)
    sticky = resolve_tier(
        header_tier=None,
        alias_tier=None,
        session_tier=ContextTier.T512K,
        prompt_tokens=200_000,
        requested_max_tokens=1024,
        demotion_threshold=0.50,
    )
    assert sticky.tier is ContextTier.T512K
    assert sticky.demoted is False

    # True compaction (< 50% of 256k = <131,072 tokens) allows clean demotion to 256k
    demoted = resolve_tier(
        header_tier=None,
        alias_tier=None,
        session_tier=ContextTier.T512K,
        prompt_tokens=80_000,
        requested_max_tokens=1024,
        demotion_threshold=0.50,
    )
    assert demoted.tier is ContextTier.T256K
    assert demoted.demoted is True


def test_resolve_tier_overflow_beyond_1m_raises_context_overflow() -> None:
    # Unset max_tokens on 1,045,000 tokens still leaves 3,568 tokens in 1m: must fit 1m, not overflow.
    fits_1m = resolve_tier(
        header_tier=None,
        alias_tier=None,
        session_tier=None,
        prompt_tokens=1_045_000,
        requested_max_tokens=None,
        default_output_reserve=4096,
    )
    assert fits_1m.tier is ContextTier.T1M

    # Unset max_tokens with zero output room left (1,048,570 + 1 + 8 > 1,048,576) must overflow.
    with pytest.raises(ContextOverflowError):
        resolve_tier(
            header_tier=None,
            alias_tier=None,
            session_tier=None,
            prompt_tokens=1_048_570,
            requested_max_tokens=None,
        )

    with pytest.raises(ContextOverflowError):
        resolve_tier(
            header_tier=None,
            alias_tier=None,
            session_tier=None,
            prompt_tokens=1_048_570,
            requested_max_tokens=100,
        )

    # Explicit smaller tier + prompt overflowing it must reject cleanly.
    with pytest.raises(ContextOverflowError):
        resolve_tier(
            header_tier="256k",
            alias_tier=None,
            session_tier=None,
            prompt_tokens=300_000,
            requested_max_tokens=1024,
        )
