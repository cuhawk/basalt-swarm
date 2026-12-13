from __future__ import annotations

from basalt_swarm.tokenizer import (
    PrefixSignature,
    PromptAnalysis,
    SegmentTokenCounter,
    TokenizeUnavailableError,
    analyze_request,
    longest_shared_prefix_tokens,
)


class FakeTokenBackend:
    """Deterministic whitespace/char tokenizer double that records every uncached call."""

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple[str, bool]] = []

    async def count_segments(self, segments: list[tuple[str, bool]]) -> list[int]:
        if self.fail:
            raise TokenizeUnavailableError("backend offline")
        out: list[int] = []
        for text, parse_special in segments:
            self.calls.append((text, parse_special))
            # Non-trivial deterministic count distinguishable from len(text)//4
            words = text.split()
            out.append(max(1, len(words) + (1 if parse_special else 0)) if text else 0)
        return out


async def test_analyze_openai_caches_segments_across_turns_without_mutation() -> None:
    backend = FakeTokenBackend()
    counter = SegmentTokenCounter(backend, cache_entries=1024)

    req1 = {
        "model": "qwen4:auto",
        "max_tokens": 512,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read file lines",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            }
        ],
        "messages": [
            {"role": "system", "content": "You are an engineer."},
            {"role": "user", "content": "Inspect auth.py"},
        ],
    }
    res1 = await analyze_request("/v1/chat/completions", req1, counter)
    assert isinstance(res1, PromptAnalysis)
    assert res1.estimated is False
    assert res1.prompt_tokens > 0
    assert res1.requested_max_tokens == 512
    # Input object must never be mutated
    assert req1["messages"][0]["role"] == "system"
    calls_turn1 = len(backend.calls)
    assert calls_turn1 > 0

    # Turn 2 appends assistant + user turn: shared system, tools, and turn 1 must hit cache
    backend.calls.clear()
    req2 = {
        "model": "qwen4:auto",
        "max_tokens": 512,
        "tools": req1["tools"],
        "messages": [
            *req1["messages"],
            {"role": "assistant", "content": "Reading auth.py now."},
            {"role": "user", "content": "Now fix line 42."},
        ],
    }
    res2 = await analyze_request("/v1/chat/completions", req2, counter)
    assert res2.prompt_tokens > res1.prompt_tokens
    # Only new assistant/user segments should hit the backend, NOT the system/tools/user-1 segments
    called_texts = "\n".join(t for t, _ in backend.calls)
    assert "You are an engineer." not in called_texts
    assert "Inspect auth.py" not in called_texts
    assert "Now fix line 42." in called_texts


async def test_analyze_anthropic_and_responses_extract_tools_and_max_tokens() -> None:
    backend = FakeTokenBackend()
    counter = SegmentTokenCounter(backend)

    anth_req = {
        "model": "qwen4:256k",
        "max_tokens": 1024,
        "system": "Be concise.",
        "tools": [{"name": "grep", "description": "Search files", "input_schema": {"type": "object"}}],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Find bug"}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Check auth"},
                    {"type": "tool_use", "id": "tu_1", "name": "grep", "input": {"q": "jwt"}},
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "tu_1", "content": "hit at line 9"}],
            },
        ],
    }
    anth_res = await analyze_request("/v1/messages", anth_req, counter)
    assert anth_res.requested_max_tokens == 1024
    assert anth_res.prompt_tokens > 0
    assert len(anth_res.prefix.turn_hashes) >= 4

    resp_req = {
        "model": "qwen4:512k",
        "max_output_tokens": 2048,
        "instructions": "Verify invariants.",
        "tools": [{"type": "function", "name": "run_test", "parameters": {"type": "object"}}],
        "input": [
            {"type": "message", "role": "user", "content": "Run unit tests"},
            {"type": "function_call", "call_id": "c1", "name": "run_test", "arguments": '{"path":"tests"}'},
            {"type": "function_call_output", "call_id": "c1", "output": "12 passed"},
        ],
    }
    resp_res = await analyze_request("/v1/responses", resp_req, counter)
    assert resp_res.requested_max_tokens == 2048
    assert resp_res.prompt_tokens > 0
    assert len(resp_res.prefix.turn_hashes) >= 4


async def test_longest_shared_prefix_tokens_tracks_common_turns_and_invalidates_on_tool_change() -> None:
    backend = FakeTokenBackend()
    counter = SegmentTokenCounter(backend)

    base = {
        "model": "qwen4",
        "tools": [{"type": "function", "function": {"name": "t1", "parameters": {"type": "object"}}}],
        "messages": [
            {"role": "system", "content": "System prompt shared by swarm."},
            {"role": "user", "content": "Shared context chunk."},
            {"role": "assistant", "content": "Acknowledged."},
        ],
    }
    a = await analyze_request(
        "/v1/chat/completions",
        {**base, "messages": [*base["messages"], {"role": "user", "content": "Branch A task"}]},
        counter,
    )
    b = await analyze_request(
        "/v1/chat/completions",
        {**base, "messages": [*base["messages"], {"role": "user", "content": "Branch B task"}]},
        counter,
    )
    shared = longest_shared_prefix_tokens(a.prefix, b.prefix)
    base_res = await analyze_request("/v1/chat/completions", base, counter)
    # Prefix matches up through the shared assistant turn (excluding trailing generation prompt)
    assert shared > 0
    assert shared <= base_res.prompt_tokens
    assert shared < a.prompt_tokens

    # Changing a tool definition alters the system+tools turn at index 0 -> 0 shared prefix tokens
    changed_tools = {
        **base,
        "tools": [{"type": "function", "function": {"name": "t2", "parameters": {"type": "object"}}}],
    }
    c = await analyze_request("/v1/chat/completions", changed_tools, counter)
    assert longest_shared_prefix_tokens(a.prefix, c.prefix) == 0


async def test_fallback_estimation_marks_estimated_true_when_backend_unavailable() -> None:
    counter = SegmentTokenCounter(FakeTokenBackend(fail=True))
    res = await analyze_request(
        "/v1/chat/completions",
        {"model": "qwen4", "messages": [{"role": "user", "content": "A" * 320}]},
        counter,
    )
    assert res.estimated is True
    # Safety bound (~bytes/3.2 + framing) must be conservative (higher than len//4 = 80)
    assert res.prompt_tokens >= 100
    assert isinstance(res.prefix, PrefixSignature)


def test_streaming_tokens_counter_handles_chunk_boundaries_and_empty_arrays() -> None:
    from basalt_swarm.tokenizer import _StreamingTokensCounter

    def count_chunked(raw: bytes, step: int) -> int | None:
        c = _StreamingTokensCounter()
        for i in range(0, len(raw), step):
            c.feed(raw[i : i + step])
        return c.result()

    assert count_chunked(b'{"tokens":[]}', 3) == 0
    assert count_chunked(b'{"tokens":[   ]}', 4) == 0
    assert count_chunked(b'{"tokens":[42]}', 5) == 1
    big = b'{"meta":"ok","tokens":[' + b",".join(str(i).encode() for i in range(10_000)) + b"]}"
    assert count_chunked(big, 7) == 10_000
    assert count_chunked(big, 1024) == 10_000
    assert count_chunked(b'{"error":"bad"}', 5) is None
