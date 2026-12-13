"""Reproducible swarm trace generator and direct-vs-proxied replay benchmark."""
from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import orjson

OPENAI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a slice of lines from a source file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search regex pattern across files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["pattern"],
            },
        },
    },
]

ANTHROPIC_TOOLS: list[dict[str, Any]] = [
    {
        "name": "read_file",
        "description": "Read a slice of lines from a source file.",
        "input_schema": OPENAI_TOOLS[0]["function"]["parameters"],
    },
    {
        "name": "grep_search",
        "description": "Search regex pattern across files.",
        "input_schema": OPENAI_TOOLS[1]["function"]["parameters"],
    },
]

ALLOWED_TOOL_NAMES = {"read_file", "grep_search"}


def _padding_block(kb: int, tag: str) -> str:
    if kb <= 0:
        return ""
    unit = f"[{tag}] def check_invariant(x, y): return (x + y) & 0xff\n"
    target = kb * 1024
    reps = max(1, target // len(unit))
    return (unit * reps)[:target]


def generate_mixed_swarm_trace(
    *,
    seed: int = 42,
    num_1m: int = 6,
    num_512k: int = 4,
    num_256k: int = 12,
    prompt_kb: int = 24,
    tool_burst_delay_s: float = 0.08,
    tool_interval_s: float = 0.025,
    prompt_salt: str = "",
) -> list[dict[str, Any]]:
    """Generate a deterministic multi-agent trace mixing 1M architects and bursty 256K/512K agents."""
    rng = random.Random(seed)
    events: list[dict[str, Any]] = []
    salt_tag = f"{prompt_salt}-" if prompt_salt else ""

    # Launch heavy 1M architect wave first (overlapping arrival at t=0.0..0.05s)
    for i in range(num_1m):
        pad = _padding_block(prompt_kb, f"{salt_tag}arch_{i}")
        events.append(
            {
                "id": f"arch-1m-{i}",
                "delay_s": round(i * 0.008, 4),
                "tier": "1m",
                "session_id": f"{salt_tag}sess-1m-{i}",
                "endpoint": "/v1/chat/completions",
                "payload": {
                    "model": "qwen4:1m",
                    "stream": True,
                    "temperature": 0.0,
                    "reasoning_effort": "none",
                    "max_tokens": 128,
                    "messages": [
                        {"role": "system", "content": f"You are a principal systems architect ({salt_tag or 'std'})."},
                        {
                            "role": "user",
                            "content": (
                                f"{pad}\nAnalyze the memory hierarchy and PCIe bottlenecks "
                                f"for {salt_tag}task #{i} in 90 words."
                            ),
                        },
                    ],
                },
            }
        )

    # Inject 512k reviewers and bursty 256k OpenAI + Anthropic tool-calling subagents right behind them
    for j in range(num_512k):
        delay = tool_burst_delay_s + j * 0.03
        pad = _padding_block(max(2, prompt_kb // 2), f"{salt_tag}rev_{j}")
        events.append(
            {
                "id": f"rev-512k-{j}",
                "delay_s": round(delay, 4),
                "tier": "512k",
                "session_id": f"{salt_tag}sess-512k-{j}",
                "endpoint": "/v1/chat/completions",
                "payload": {
                    "model": "qwen4:512k",
                    "stream": True,
                    "temperature": 0.0,
                    "reasoning_effort": "none",
                    "max_tokens": 96,
                    "messages": [
                        {"role": "system", "content": f"You are a careful code reviewer ({salt_tag or 'std'})."},
                        {"role": "user", "content": f"{pad}\nReview {salt_tag}diff #{j} and summarize edge cases."},
                    ],
                },
            }
        )

    for k in range(num_256k):
        delay = tool_burst_delay_s + 0.02 + k * tool_interval_s + rng.uniform(0.0, 0.01)
        use_anth = k % 2 == 1
        mod = ("auth", "scheduler", "kv_pool", "router", "metrics", "proxy")[k % 6]
        user_msg = (
            f"Subagent {salt_tag}{k}: Read `src/{mod}/core_{k}.py` lines 1-80 "
            f"and search for `handle_{mod}` in `src/{mod}`."
        )
        if use_anth:
            payload: dict[str, Any] = {
                "model": "qwen4:256k",
                "stream": True,
                "temperature": 0.0,
                "thinking": {"type": "disabled"},
                "max_tokens": 256,
                "system": f"Invoke tools directly with valid JSON arguments ({salt_tag or 'std'}).",
                "tools": ANTHROPIC_TOOLS,
                "messages": [{"role": "user", "content": user_msg}],
            }
            endpoint = "/v1/messages"
        else:
            payload = {
                "model": "qwen4:256k",
                "stream": True,
                "temperature": 0.0,
                "reasoning_effort": "none",
                "max_tokens": 256,
                "tools": OPENAI_TOOLS,
                "tool_choice": "auto",
                "messages": [
                    {
                        "role": "system",
                        "content": f"Invoke tools directly with valid JSON arguments ({salt_tag or 'std'}).",
                    },
                    {"role": "user", "content": user_msg},
                ],
            }
            endpoint = "/v1/chat/completions"
        events.append(
            {
                "id": f"tool-256k-{k}",
                "delay_s": round(delay, 4),
                "tier": "256k",
                "session_id": f"{salt_tag}sess-256k-{k}",
                "endpoint": endpoint,
                "payload": payload,
            }
        )

    events.sort(key=lambda e: e["delay_s"])
    return events


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 4)


@dataclass(slots=True)
class _EventResult:
    event_id: str
    tier: str
    endpoint: str
    status: int
    ttft_s: float
    e2e_s: float
    completion_tokens: int
    tool_calls_total: int
    tool_calls_valid: int
    invalid_details: list[dict[str, str]]
    error: str | None = None


async def _run_single_event(
    client: httpx.AsyncClient,
    ev: dict[str, Any],
    *,
    t_origin: float,
    target_model: str,
    use_tier_aliases: bool,
) -> _EventResult:
    wait = ev["delay_s"] - (time.monotonic() - t_origin)
    if wait > 0:
        await asyncio.sleep(wait)

    payload = dict(ev["payload"])
    if not use_tier_aliases:
        payload["model"] = target_model

    endpoint = ev["endpoint"]
    headers = {
        "Content-Type": "application/json",
        "x-session-id": ev["session_id"],
    }

    t0 = time.monotonic()
    first_tok_at: float | None = None
    comp_tokens = 0
    oai_calls: dict[int, dict[str, str]] = {}
    anth_calls: dict[int, dict[str, str]] = {}
    current_ev = ""
    buf = b""

    try:
        async with client.stream("POST", endpoint, content=orjson.dumps(payload), headers=headers) as resp:
            if resp.status_code != 200:
                raw_err = await resp.aread()
                return _EventResult(
                    event_id=ev["id"],
                    tier=ev["tier"],
                    endpoint=endpoint,
                    status=resp.status_code,
                    ttft_s=0.0,
                    e2e_s=round(time.monotonic() - t0, 4),
                    completion_tokens=0,
                    tool_calls_total=0,
                    tool_calls_valid=0,
                    invalid_details=[],
                    error=raw_err.decode("utf-8", errors="replace")[:200],
                )

            async for chunk in resp.aiter_bytes():
                buf += chunk
                while b"\n" in buf:
                    line_b, buf = buf.split(b"\n", 1)
                    line = line_b.rstrip(b"\r").decode("utf-8", errors="replace")
                    if not line or line.startswith(":"):
                        continue
                    if line.startswith("event:"):
                        current_ev = line[6:].strip()
                        continue
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        continue
                    try:
                        obj = orjson.loads(data_str)
                    except orjson.JSONDecodeError:
                        continue

                    if endpoint == "/v1/chat/completions":
                        choices = obj.get("choices") or []
                        if choices:
                            delta = choices[0].get("delta") or {}
                            has_tok = bool(
                                delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls")
                            )
                            if has_tok and first_tok_at is None:
                                first_tok_at = time.monotonic()
                            if delta.get("content") or delta.get("reasoning_content"):
                                comp_tokens += 1
                            for tc in delta.get("tool_calls") or ():
                                idx = int(tc.get("index", 0))
                                entry = oai_calls.setdefault(idx, {"id": "", "name": "", "args": ""})
                                if tc.get("id"):
                                    entry["id"] = str(tc["id"])
                                fn = tc.get("function") or {}
                                if fn.get("name"):
                                    entry["name"] += str(fn["name"])
                                if fn.get("arguments"):
                                    entry["args"] += str(fn["arguments"])
                        usage = obj.get("usage")
                        if isinstance(usage, dict) and usage.get("completion_tokens"):
                            comp_tokens = int(usage["completion_tokens"])

                    elif endpoint == "/v1/messages":
                        if current_ev == "content_block_start":
                            cb = obj.get("content_block") or {}
                            if cb.get("type") == "tool_use":
                                if first_tok_at is None:
                                    first_tok_at = time.monotonic()
                                idx = int(obj.get("index", 0))
                                anth_calls[idx] = {
                                    "id": str(cb.get("id") or ""),
                                    "name": str(cb.get("name") or ""),
                                    "args": "",
                                }
                        elif current_ev == "content_block_delta":
                            if first_tok_at is None:
                                first_tok_at = time.monotonic()
                            d = obj.get("delta") or {}
                            if d.get("type") in ("text_delta", "thinking_delta"):
                                comp_tokens += 1
                            elif d.get("type") == "input_json_delta":
                                idx = int(obj.get("index", 0))
                                if idx in anth_calls:
                                    anth_calls[idx]["args"] += str(d.get("partial_json") or "")
                        elif current_ev == "message_delta":
                            usage = obj.get("usage") or {}
                            if usage.get("output_tokens"):
                                comp_tokens = int(usage["output_tokens"])
    except Exception as exc:
        return _EventResult(
            event_id=ev["id"],
            tier=ev["tier"],
            endpoint=endpoint,
            status=599,
            ttft_s=0.0,
            e2e_s=round(time.monotonic() - t0, 4),
            completion_tokens=0,
            tool_calls_total=0,
            tool_calls_valid=0,
            invalid_details=[],
            error=str(exc),
        )

    t_end = time.monotonic()
    ttft = round((first_tok_at - t0) if first_tok_at is not None else (t_end - t0), 4)
    e2e = round(t_end - t0, 4)

    calls = list(oai_calls.values()) + list(anth_calls.values())
    declared_names = {
        str(t["function"]["name"] if isinstance(t.get("function"), dict) else t.get("name") or "")
        for t in (ev["payload"].get("tools") or ())
        if isinstance(t, dict)
    } or ALLOWED_TOOL_NAMES
    valid_calls = 0
    invalid_details: list[dict[str, str]] = []
    for c in calls:
        is_ok = False
        if c["name"] in declared_names and c["id"]:
            try:
                parsed_args = json.loads(c["args"] or "{}")
                if isinstance(parsed_args, dict):
                    is_ok = True
            except ValueError:
                pass
        if is_ok:
            valid_calls += 1
        else:
            invalid_details.append(
                {
                    "event_id": ev["id"],
                    "name": c["name"],
                    "id": c["id"],
                    "args": c["args"][:200],
                }
            )

    return _EventResult(
        event_id=ev["id"],
        tier=ev["tier"],
        endpoint=endpoint,
        status=200,
        ttft_s=ttft,
        e2e_s=e2e,
        completion_tokens=comp_tokens,
        tool_calls_total=len(calls),
        tool_calls_valid=valid_calls,
        invalid_details=invalid_details,
    )


async def replay_trace(
    client: httpx.AsyncClient,
    trace: list[dict[str, Any]],
    *,
    target_model: str = "qwen4",
    use_tier_aliases: bool = True,
) -> dict[str, Any]:
    """Replay a deterministic swarm trace and aggregate latency, throughput, and tool fidelity."""
    t_origin = time.monotonic()
    results = await asyncio.gather(
        *(
            _run_single_event(
                client,
                ev,
                t_origin=t_origin,
                target_model=target_model,
                use_tier_aliases=use_tier_aliases,
            )
            for ev in trace
        )
    )
    wall_s = max(0.001, time.monotonic() - t_origin)
    total_tok = sum(r.completion_tokens for r in results)
    errors = [r for r in results if r.status != 200 or r.error]

    tiers_out: dict[str, dict[str, Any]] = {}
    for tier_name in ("256k", "512k", "1m"):
        sub = [r for r in results if r.tier == tier_name]
        ttfts = [r.ttft_s for r in sub if r.status == 200]
        e2es = [r.e2e_s for r in sub if r.status == 200]
        tiers_out[tier_name] = {
            "count": len(sub),
            "ok": sum(1 for r in sub if r.status == 200),
            "p50_ttft_s": _percentile(ttfts, 50),
            "p95_ttft_s": _percentile(ttfts, 95),
            "max_ttft_s": round(max(ttfts), 4) if ttfts else 0.0,
            "p95_e2e_s": _percentile(e2es, 95),
            "tokens": sum(r.completion_tokens for r in sub),
        }

    invalid_samples = [d for r in results for d in r.invalid_details][:10]
    return {
        "total_requests": len(results),
        "errors": len(errors),
        "error_samples": [r.error for r in errors[:5]],
        "wall_s": round(wall_s, 3),
        "total_completion_tokens": total_tok,
        "aggregate_tok_s": round(total_tok / wall_s, 2),
        "tool_calls_total": sum(r.tool_calls_total for r in results),
        "tool_calls_valid": sum(r.tool_calls_valid for r in results),
        "invalid_tool_calls": invalid_samples,
        "tiers": tiers_out,
    }


async def measure_decode_overhead(
    direct_url: str,
    proxy_url: str,
    *,
    model: str = "qwen4",
    max_tokens: int = 128,
    runs: int = 4,
) -> dict[str, Any]:
    """Measure single-stream decode tok/s overhead through basalt-swarm vs direct."""
    async def _run_side(url: str, salt: str, use_alias: bool) -> dict[str, Any]:
        tot_tok = 0
        decode_times: list[float] = []
        timeout = httpx.Timeout(120.0, connect=10.0)
        async with httpx.AsyncClient(base_url=url.rstrip("/"), timeout=timeout) as client:
            for r_idx in range(runs):
                ev = {
                    "id": f"decode-{salt}-{r_idx}",
                    "delay_s": 0.0,
                    "tier": "256k",
                    "session_id": f"decode-sess-{salt}-{r_idx}",
                    "endpoint": "/v1/chat/completions",
                    "payload": {
                        "model": f"{model}:256k" if use_alias else model,
                        "stream": True,
                        "temperature": 0.0,
                        "reasoning_effort": "none",
                        "max_tokens": max_tokens,
                        "messages": [
                            {
                                "role": "user",
                                "content": (
                                    f"[{salt}-{r_idx}] Write a numbered 15-point checklist "
                                    "explaining Linux page cache behavior."
                                ),
                            }
                        ],
                    },
                }
                res = await _run_single_event(
                    client,
                    ev,
                    t_origin=time.monotonic(),
                    target_model=model,
                    use_tier_aliases=use_alias,
                )
                gen_s = max(0.01, res.e2e_s - res.ttft_s)
                tot_tok += res.completion_tokens
                decode_times.append(gen_s)
        tok_s = tot_tok / max(0.01, sum(decode_times))
        return {"tokens": tot_tok, "decode_s": round(sum(decode_times), 4), "decode_tok_s": round(tok_s, 2)}

    direct_res = await _run_side(direct_url, "direct", False)
    proxied_res = await _run_side(proxy_url, "proxied", True)
    d_rate = float(direct_res["decode_tok_s"])
    p_rate = float(proxied_res["decode_tok_s"])
    overhead_pct = ((d_rate - p_rate) / d_rate * 100.0) if d_rate > 0 else 0.0
    return {
        "direct": direct_res,
        "proxied": proxied_res,
        "decode_overhead_pct": round(overhead_pct, 2),
    }


async def run_comparison(
    *,
    direct_url: str | None,
    proxy_url: str | None,
    trace_path: Path | None,
    out_path: Path | None,
    seed: int = 42,
    num_1m: int = 6,
    num_512k: int = 4,
    num_256k: int = 12,
    prompt_kb: int = 24,
) -> dict[str, Any]:
    if trace_path and trace_path.exists():
        trace = [orjson.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        trace = generate_mixed_swarm_trace(
            seed=seed,
            num_1m=num_1m,
            num_512k=num_512k,
            num_256k=num_256k,
            prompt_kb=prompt_kb,
        )
        if trace_path:
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            trace_path.write_bytes(b"\n".join(orjson.dumps(ev) for ev in trace) + b"\n")

    report: dict[str, Any] = {
        "trace_events": len(trace),
        "seed": seed,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    timeout = httpx.Timeout(600.0, connect=10.0)
    if direct_url:
        async with httpx.AsyncClient(base_url=direct_url.rstrip("/"), timeout=timeout) as client:
            report["direct"] = await replay_trace(client, trace, use_tier_aliases=False)
    if proxy_url:
        async with httpx.AsyncClient(base_url=proxy_url.rstrip("/"), timeout=timeout) as client:
            report["proxied"] = await replay_trace(client, trace, use_tier_aliases=True)
            with_status = await client.get("/swarm/status")
            if with_status.status_code == 200:
                report["swarm_status"] = with_status.json()

    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
