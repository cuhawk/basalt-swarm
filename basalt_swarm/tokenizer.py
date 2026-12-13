"""Zero-copy Qwen4 turn normalization, segment-cached BPE counting, and prefix hash chaining."""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
import orjson

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
TOOL_CALL_O, TOOL_CALL_C = "<tool_call>", "</tool_call>"
THINK_O, THINK_C = "<think>", "</think>"
VISION_IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"
VISION_VIDEO = "<|vision_start|><|video_pad|><|vision_end|>"
AUDIO_PAD = "<|audio_start|><|audio_pad|><|audio_end|>"

EFFORT_ALIASES: dict[str, str] = {
    "none": "off",
    "off": "off",
    "disabled": "off",
    "false": "off",
    "no_think": "off",
    "minimal": "off",
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
    "maximum": "xhigh",
}
REASONING_INSTRUCTIONS: dict[str, str] = {
    level: f"Reasoning effort is set to {level}." for level in ("xhigh", "high", "low", "off")
}
BILLING_HEADER = "x-anthropic-billing-header:"
IMAGE_TOKEN_ESTIMATE = 1024
VIDEO_TOKEN_ESTIMATE = 12288


class TokenizeUnavailableError(RuntimeError):
    """Raised when the remote tokenizer endpoint cannot be reached."""


class TokenCountBackend(Protocol):
    """Async backend capable of counting exact tokens for `(text, parse_special)` segments."""

    async def count_segments(self, segments: list[tuple[str, bool]]) -> list[int]: ...


class _StreamingTokensCounter:
    """Counts integer elements inside JSON `"tokens":[...]` without materializing a million-int list."""

    __slots__ = ("_buf", "_state", "_commas", "_has_digit")

    def __init__(self) -> None:
        self._buf = bytearray()
        self._state = 0  # 0=seeking key, 1=seeking '[', 2=inside '[...]', 3=done
        self._commas = 0
        self._has_digit = False

    def feed(self, chunk: bytes) -> None:
        if self._state == 3 or not chunk:
            return
        if self._state < 2:
            self._buf.extend(chunk)
            if self._state == 0:
                idx = self._buf.find(b'"tokens"')
                if idx < 0:
                    # Keep tail in case key straddles chunk boundary.
                    if len(self._buf) > 16:
                        del self._buf[:-16]
                    return
                del self._buf[: idx + 8]
                self._state = 1
            if self._state == 1:
                lb = self._buf.find(b"[")
                if lb < 0:
                    return
                tail = bytes(self._buf[lb + 1 :])
                self._buf.clear()
                self._state = 2
                if tail:
                    self._consume_array(tail)
            return
        self._consume_array(chunk)

    def _consume_array(self, data: bytes) -> None:
        rb = data.find(b"]")
        seg = data[:rb] if rb >= 0 else data
        self._commas += seg.count(b",")
        if not self._has_digit and seg.strip():
            self._has_digit = True
        if rb >= 0:
            self._state = 3

    def result(self) -> int | None:
        if self._state != 3:
            return None
        return (self._commas + 1) if self._has_digit else 0


class HttpTokenizeBackend:
    """Counts exact BPE tokens using Basalt's non-blocking POST /tokenize endpoint."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        upstream_url: str,
        api_key: str | None = None,
        max_concurrency: int = 8,
    ) -> None:
        self._client = client
        self._url = upstream_url.rstrip("/") + "/tokenize"
        self._headers = {"Content-Type": "application/json"}
        if api_key:
            self._headers["Authorization"] = f"Bearer {api_key}"
        self._sem = asyncio.Semaphore(max_concurrency)

    async def _count_one(self, text: str, parse_special: bool) -> int:
        if not text:
            return 0
        payload = orjson.dumps({"content": text, "parse_special": parse_special})
        counter = _StreamingTokensCounter()
        async with self._sem:
            try:
                async with self._client.stream(
                    "POST",
                    self._url,
                    content=payload,
                    headers=self._headers,
                    timeout=30.0,
                ) as resp:
                    if resp.status_code != 200:
                        raise TokenizeUnavailableError(f"/tokenize returned HTTP {resp.status_code}")
                    async for chunk in resp.aiter_bytes(chunk_size=65536):
                        counter.feed(chunk)
            except httpx.HTTPError as exc:
                raise TokenizeUnavailableError(str(exc)) from exc
        count = counter.result()
        if count is None:
            raise TokenizeUnavailableError("malformed /tokenize response")
        return count

    async def count_segments(self, segments: list[tuple[str, bool]]) -> list[int]:
        if not segments:
            return []
        if len(segments) == 1:
            return [await self._count_one(segments[0][0], segments[0][1])]
        return list(await asyncio.gather(*(self._count_one(t, ps) for t, ps in segments)))


@dataclass(frozen=True, slots=True)
class PrefixSignature:
    """Turn-level cumulative prefix hash chain and cumulative exact token offsets."""

    turn_hashes: tuple[bytes, ...]
    cumulative_tokens: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class PromptAnalysis:
    """Exact token budget and prefix metadata extracted from an incoming request."""

    prompt_tokens: int
    requested_max_tokens: int | None
    estimated: bool
    prefix: PrefixSignature
    session_pin_hint: bool = False


def longest_shared_prefix_tokens(
    a: PrefixSignature,
    b: PrefixSignature,
    *,
    min_tokens: int = 16,
) -> int:
    """Return exact token count of the longest common turn-hash prefix, ignoring trivial effort preambles."""
    shared = 0
    for h_a, h_b, tok_a in zip(a.turn_hashes, b.turn_hashes, a.cumulative_tokens, strict=False):
        if h_a != h_b:
            break
        shared = tok_a
    return shared if shared >= min_tokens else 0


def _segment_digest(text: str, parse_special: bool) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    h.update(b"\x01" if parse_special else b"\x00")
    h.update(text.encode("utf-8", errors="surrogatepass"))
    return h.digest()


def _fallback_token_estimate(text: str) -> int:
    if not text:
        return 0
    # Conservative byte-calibrated fallback (3.2 UTF-8 bytes/token) when backend /tokenize is unavailable.
    return max(1, math.ceil(len(text.encode("utf-8", errors="surrogatepass")) / 3.2))


class SegmentTokenCounter:
    """Bounded LRU cache over exact per-segment BPE token counts."""

    def __init__(self, backend: TokenCountBackend, cache_entries: int = 8192) -> None:
        self._backend = backend
        self._cache_entries = max(64, cache_entries)
        self._cache: OrderedDict[bytes, int] = OrderedDict()

    def _get(self, key: bytes) -> int | None:
        val = self._cache.get(key)
        if val is not None:
            self._cache.move_to_end(key)
        return val

    def _put(self, key: bytes, count: int) -> None:
        if key in self._cache:
            self._cache.move_to_end(key)
        self._cache[key] = count
        while len(self._cache) > self._cache_entries:
            self._cache.popitem(last=False)

    async def count_turns(
        self,
        turns: Sequence[Sequence[tuple[str, bool, int]]],
        tail_segments: Sequence[tuple[str, bool, int]] = (),
    ) -> tuple[list[int], int, bool]:
        """Count tokens for each turn and the trailing generation prompt.

        Each segment is `(text, parse_special, media_extra_tokens)`.
        Returns `(turn_token_counts, total_tokens, estimated)`.
        """
        missing: dict[bytes, tuple[str, bool]] = {}
        turn_keys: list[list[tuple[bytes, int, str, bool]]] = []
        for segs in turns:
            row: list[tuple[bytes, int, str, bool]] = []
            for text, ps, extra in segs:
                if not text and extra == 0:
                    continue
                key = _segment_digest(text, ps) if text else b""
                if text and self._get(key) is None and key not in missing:
                    missing[key] = (text, ps)
                row.append((key, extra, text, ps))
            turn_keys.append(row)

        tail_keys: list[tuple[bytes, int, str, bool]] = []
        for text, ps, extra in tail_segments:
            if not text and extra == 0:
                continue
            key = _segment_digest(text, ps) if text else b""
            if text and self._get(key) is None and key not in missing:
                missing[key] = (text, ps)
            tail_keys.append((key, extra, text, ps))

        estimated = False
        if missing:
            items = list(missing.items())
            try:
                counts = await self._backend.count_segments([v for _, v in items])
                for (k, _), c in zip(items, counts, strict=True):
                    self._put(k, c)
            except TokenizeUnavailableError:
                estimated = True

        turn_counts: list[int] = []
        for row in turn_keys:
            s = 0
            for key, extra, text, _ in row:
                if text:
                    cached = self._get(key)
                    s += cached if cached is not None else _fallback_token_estimate(text)
                s += extra
            turn_counts.append(s)

        tail_total = 0
        for key, extra, text, _ in tail_keys:
            if text:
                cached = self._get(key)
                tail_total += cached if cached is not None else _fallback_token_estimate(text)
            tail_total += extra

        return turn_counts, sum(turn_counts) + tail_total, estimated


def _json_dumps_qwen4(val: Any) -> str:
    """Match Python json.dumps(ensure_ascii=False) spacing used by Qwen4ChatEncoder."""
    return json.dumps(val, ensure_ascii=False)


def _pin_billing_stamp(system: str) -> str:
    if not system.startswith(BILLING_HEADER):
        return system
    chars = list(system)
    cch = system.find("cch=", len(BILLING_HEADER))
    if 0 <= cch <= 160:
        v, end = cch + 4, system.find(";", cch + 4)
        if end > v and end - v <= 16:
            chars[v:end] = ["f"] * (end - v)
    cv = system.find("cc_version=")
    if 0 <= cv <= 160:
        v, end = cv + len("cc_version="), system.find(";", cv)
        if v < end and end - v <= 64:
            parts = system[v:end].split(".")
            if len(parts) > 3:
                tail = v + len(".".join(parts[:3])) + 1
                chars[tail:end] = ["f"] * (end - tail)
    return "".join(chars)


def _normalize_content_parts(
    content: Any,
    segs: list[tuple[str, bool, int]],
    *,
    strip_outer: bool = False,
) -> None:
    if content is None:
        return
    if isinstance(content, str):
        text = content.strip() if strip_outer else content
        if text:
            segs.append((text, False, 0))
        return
    if isinstance(content, dict):
        content = [content]
    if not isinstance(content, list):
        segs.append((_json_dumps_qwen4(content), False, 0))
        return
    part_segs: list[tuple[str, bool, int]] = []
    for part in content:
        if isinstance(part, str):
            part_segs.append((part, False, 0))
            continue
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        if ptype in ("text", "input_text", None):
            part_segs.append((str(part.get("text") or ""), False, 0))
        elif ptype in ("image", "image_url", "input_image"):
            part_segs.append((VISION_IMAGE, True, IMAGE_TOKEN_ESTIMATE))
        elif ptype in ("video", "video_url", "input_video"):
            part_segs.append((VISION_VIDEO, True, VIDEO_TOKEN_ESTIMATE))
        elif ptype in ("audio", "audio_url"):
            part_segs.append((AUDIO_PAD, True, 256))
        elif ptype == "document":
            txt = part.get("text") or ""
            if isinstance(txt, str) and txt:
                part_segs.append((txt, False, 0))
    if strip_outer and part_segs:
        # Mirror Qwen4 outer whitespace trim on data text without cloning content objects.
        for idx, (t, ps, ex) in enumerate(part_segs):
            if ps or not t:
                if ps:
                    break
                continue
            part_segs[idx] = (t.lstrip(), ps, ex)
            if part_segs[idx][0]:
                break
        for idx in range(len(part_segs) - 1, -1, -1):
            t, ps, ex = part_segs[idx]
            if ps or not t:
                if ps:
                    break
                continue
            part_segs[idx] = (t.rstrip(), ps, ex)
            if part_segs[idx][0]:
                break
    segs.extend(p for p in part_segs if p[0] or p[2])


def _effective_effort(req: dict[str, Any]) -> str:
    tkw_raw = req.get("chat_template_kwargs")
    tkw: dict[str, Any] = tkw_raw if isinstance(tkw_raw, dict) else {}
    reasoning_raw = req.get("reasoning")
    reasoning: dict[str, Any] = reasoning_raw if isinstance(reasoning_raw, dict) else {}
    thinking_raw = req.get("thinking")
    thinking: dict[str, Any] = thinking_raw if isinstance(thinking_raw, dict) else {}
    out_cfg_raw = req.get("output_config")
    out_cfg: dict[str, Any] = out_cfg_raw if isinstance(out_cfg_raw, dict) else {}

    if req.get("enable_thinking") is False or reasoning.get("enabled") is False:
        return "off"
    if "thinking" in tkw and not tkw["thinking"]:
        return "off"
    if "enable_thinking" in tkw and "thinking" not in tkw and not tkw["enable_thinking"]:
        return "off"
    if thinking.get("type") == "disabled":
        return "off"

    raw = (
        tkw.get("reasoning_effort")
        or req.get("reasoning_effort")
        or reasoning.get("effort")
        or out_cfg.get("effort")
    )
    if isinstance(raw, str):
        mapped = EFFORT_ALIASES.get(raw.strip().lower())
        if mapped:
            return mapped
    return "high"


def _normalize_tools_openai(tools: Any) -> list[dict[str, Any]]:
    if not isinstance(tools, list):
        return []
    out: list[dict[str, Any]] = []
    for t in tools:
        if not isinstance(t, dict):
            continue
        if t.get("type") == "function" and isinstance(t.get("function"), dict):
            out.append({"type": "function", "function": t["function"]})
        elif t.get("type") == "function":
            out.append({"type": "function", "function": t})
        elif t.get("type") == "custom":
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": t.get("name", ""),
                        "description": t.get("description") or "",
                        "parameters": {"type": "object", "properties": {"input": {"type": "string"}}},
                    },
                }
            )
    return out


def _normalize_tools_anthropic(tools: Any) -> list[dict[str, Any]]:
    if not isinstance(tools, list):
        return []
    out: list[dict[str, Any]] = []
    for t in tools:
        if not isinstance(t, dict) or not t.get("name"):
            continue
        out.append(
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description") or "",
                    "parameters": t.get("input_schema") or {},
                },
            }
        )
    return out


def _render_tools_segs(tools_norm: list[dict[str, Any]], segs: list[tuple[str, bool, int]]) -> None:
    if not tools_norm:
        return
    segs.append(
        (
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
            True,
            0,
        )
    )
    for t in tools_norm:
        segs.append((_json_dumps_qwen4(t), False, 0))
        segs.append(("\n", True, 0))
    segs.append(
        (
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
            True,
            0,
        )
    )
    segs.append((f"{TOOL_CALL_O}\n", True, 0))
    segs.append(
        (
            "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
            False,
            0,
        )
    )
    segs.append((TOOL_CALL_C, True, 0))


def _render_tool_call_segs(call: dict[str, Any], segs: list[tuple[str, bool, int]]) -> None:
    fn_raw = call.get("function")
    fn: dict[str, Any] = fn_raw if isinstance(fn_raw, dict) else call
    name = str(fn.get("name") or "")
    args = fn.get("arguments")
    if isinstance(args, str):
        s = args.strip()
        if not s:
            pairs: list[tuple[str, Any]] = []
        else:
            try:
                parsed = orjson.loads(s)
                pairs = list(parsed.items()) if isinstance(parsed, dict) else [("", parsed)]
            except orjson.JSONDecodeError:
                pairs = [("", args)]
    elif isinstance(args, dict):
        pairs = list(args.items())
    else:
        pairs = []
    body = ["<function=", name, ">\n"]
    for k, v in pairs:
        v_str = v if isinstance(v, str) else _json_dumps_qwen4(v)
        body.extend(("<parameter=", str(k), ">\n", v_str, "\n</parameter>\n"))
    body.append("</function>\n")
    segs.append((f"{TOOL_CALL_O}\n", True, 0))
    segs.append(("".join(body), False, 0))
    segs.append((TOOL_CALL_C, True, 0))


def _messages_to_turn_segments(
    messages: list[dict[str, Any]],
    tools_norm: list[dict[str, Any]],
    effort: str,
    preserve_thinking: bool,
) -> tuple[list[list[tuple[str, bool, int]]], list[tuple[str, bool, int]]]:
    turns: list[list[tuple[str, bool, int]]] = []

    instr = REASONING_INSTRUCTIONS.get(effort)
    effective_msgs: list[dict[str, Any]] = []
    if instr:
        effective_msgs.append({"role": "system", "content": instr})
    for idx, m in enumerate(messages):
        role = m.get("role") or "user"
        if role == "developer":
            role = "system"
        # Basalt's _late_system_to_user turns system messages after index 0 of caller messages into user,
        # BEFORE Qwen4ChatEncoder inserts the reasoning-effort system turn at index 0.
        if role == "system" and idx > 0:
            role = "user"
        if role != m.get("role"):
            effective_msgs.append({**m, "role": role})
        else:
            effective_msgs.append(m)

    if tools_norm and (not effective_msgs or effective_msgs[0].get("role") != "system"):
        effective_msgs.insert(0, {"role": "system", "content": ""})

    last_user = next((i for i in range(len(effective_msgs) - 1, -1, -1) if effective_msgs[i].get("role") == "user"), -1)

    for idx, msg in enumerate(effective_msgs):
        role = msg.get("role") or "user"
        segs: list[tuple[str, bool, int]] = []
        if role == "system":
            segs.append((f"{IM_START}system\n", True, 0))
            before = len(segs)
            _normalize_content_parts(msg.get("content"), segs)
            if tools_norm and idx == 0:
                if len(segs) > before:
                    segs.append(("\n\n", True, 0))
                _render_tools_segs(tools_norm, segs)
            segs.append((f"{IM_END}\n", True, 0))
        elif role == "user":
            segs.append((f"{IM_START}user\n", True, 0))
            _normalize_content_parts(msg.get("content"), segs)
            segs.append((f"{IM_END}\n", True, 0))
        elif role == "tool":
            segs.append((f"{IM_START}tool\n", True, 0))
            _normalize_content_parts(msg.get("content"), segs)
            segs.append((f"\n{IM_END}\n", True, 0))
        elif role == "assistant":
            segs.append((f"{IM_START}assistant\n", True, 0))
            reasoning = ""
            if preserve_thinking or idx >= last_user:
                rc = msg.get("reasoning_content") if "reasoning_content" in msg else msg.get("reasoning")
                if isinstance(rc, str):
                    reasoning = rc.strip()
                elif isinstance(rc, list):
                    reasoning = "".join(
                        p if isinstance(p, str) else str(p.get("text", ""))
                        for p in rc
                        if isinstance(p, (str, dict))
                    ).strip()
            segs.append((THINK_O, True, 0))
            if reasoning:
                segs.append((reasoning, False, 0))
            segs.append((THINK_C, True, 0))
            _normalize_content_parts(msg.get("content"), segs, strip_outer=True)
            for tc in msg.get("tool_calls") or ():
                if isinstance(tc, dict):
                    _render_tool_call_segs(tc, segs)
            segs.append((IM_END, True, 0))
            segs.append(("\n", True, 0))
        turns.append(segs)

    tail: list[tuple[str, bool, int]] = [(f"{IM_START}assistant\n", True, 0), (THINK_O, True, 0)]
    if effort == "off":
        tail.append((THINK_C, True, 0))
    return turns, tail


def _extract_anthropic_messages(req: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    msgs: list[dict[str, Any]] = []
    system = req.get("system")
    if system:
        if isinstance(system, str):
            msgs.append({"role": "system", "content": _pin_billing_stamp(system)})
        else:
            msgs.append({"role": "system", "content": system})
    for m in req.get("messages") or ():
        if not isinstance(m, dict):
            continue
        role = m.get("role") or "user"
        content = m.get("content")
        if isinstance(content, str) or content is None:
            msgs.append({"role": role, "content": content or ""})
            continue
        if isinstance(content, dict):
            content = [content]
        if not isinstance(content, list):
            continue
        parts: list[Any] = []
        reasoning: list[str] = []
        calls: list[dict[str, Any]] = []
        for block in content:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind in ("text", "input_text", "image", "image_url", "video", "video_url", "document", None):
                parts.append(block)
            elif kind == "thinking":
                reasoning.append(str(block.get("thinking") or ""))
            elif kind == "tool_use":
                calls.append({"function": {"name": block.get("name", ""), "arguments": block.get("input") or {}}})
            elif kind == "tool_result":
                msgs.append({"role": "tool", "content": block.get("content") or ""})
        if parts or calls or reasoning:
            out: dict[str, Any] = {"role": role, "content": parts}
            if reasoning:
                out["reasoning_content"] = "".join(reasoning)
            if calls:
                out["tool_calls"] = calls
            msgs.append(out)
    tools = [] if req.get("tool_choice") == "none" or (
        isinstance(req.get("tool_choice"), dict) and req["tool_choice"].get("type") == "none"
    ) else _normalize_tools_anthropic(req.get("tools"))
    return msgs, tools


def _extract_responses_messages(req: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    msgs: list[dict[str, Any]] = []
    instr = req.get("instructions")
    if instr not in (None, ""):
        msgs.append({"role": "system", "content": instr})
    items = req.get("input")
    if isinstance(items, str):
        items = [{"type": "message", "role": "user", "content": items}]
    open_turn: dict[str, Any] | None = None
    thinking: list[str] = []
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            kind = item.get("type") or ("message" if "role" in item else None)
            if kind == "message":
                role = item.get("role") or "user"
                if role == "assistant":
                    open_turn = {"role": "assistant", "content": item.get("content") or ""}
                    if thinking:
                        open_turn["reasoning_content"] = "".join(thinking)
                        thinking.clear()
                    msgs.append(open_turn)
                else:
                    open_turn = None
                    thinking.clear()
                    norm_role = "system" if role == "developer" else role
                    msgs.append({"role": norm_role, "content": item.get("content") or ""})
            elif kind == "reasoning":
                txt = item.get("summary") or item.get("content") or item.get("text") or ""
                if isinstance(txt, list):
                    txt = "".join(str(x.get("text", "")) for x in txt if isinstance(x, dict))
                if txt:
                    if open_turn is not None and (open_turn.get("tool_calls") or open_turn.get("content")):
                        open_turn = None
                    thinking.append(str(txt))
            elif kind in ("function_call", "custom_tool_call"):
                name = str(item.get("name") or "")
                ns = item.get("namespace")
                if isinstance(ns, str) and ns:
                    name = f"{ns}.{name}"
                args = item.get("arguments") if kind == "function_call" else {"input": item.get("input") or ""}
                if open_turn is None or thinking:
                    open_turn = {"role": "assistant", "content": ""}
                    if thinking:
                        open_turn["reasoning_content"] = "".join(thinking)
                        thinking.clear()
                    msgs.append(open_turn)
                open_turn.setdefault("tool_calls", []).append({"function": {"name": name, "arguments": args}})
            elif kind in ("function_call_output", "custom_tool_call_output"):
                msgs.append({"role": "tool", "content": item.get("output") or ""})
                open_turn = None
                thinking.clear()
    tools = [] if req.get("tool_choice") == "none" else _normalize_tools_openai(req.get("tools"))
    return msgs, tools


def _positive_int(val: Any) -> int | None:
    if isinstance(val, int) and not isinstance(val, bool) and val > 0:
        return val
    return None


def _hash_turn_chain(turns: list[list[tuple[str, bool, int]]], turn_counts: list[int]) -> PrefixSignature:
    hashes: list[bytes] = []
    cum: list[int] = []
    running = 0
    chain = hashlib.blake2b(digest_size=16)
    for segs, count in zip(turns, turn_counts, strict=True):
        running += count
        h_turn = hashlib.blake2b(digest_size=16)
        for text, ps, extra in segs:
            h_turn.update(b"\x01" if ps else b"\x00")
            if text:
                h_turn.update(text.encode("utf-8", errors="surrogatepass"))
            if extra:
                h_turn.update(extra.to_bytes(4, "little"))
        chain.update(h_turn.digest())
        hashes.append(chain.digest())
        cum.append(running)
    return PrefixSignature(turn_hashes=tuple(hashes), cumulative_tokens=tuple(cum))


async def analyze_request(
    path: str,
    payload: dict[str, Any],
    counter: SegmentTokenCounter,
) -> PromptAnalysis:
    """Compute exact prompt token count, output budget, and incremental prefix chain."""
    if path == "/v1/completions":
        prompt_val = payload.get("prompt")
        raw_prompt = prompt_val[0] if isinstance(prompt_val, list) and prompt_val else (prompt_val or "")
        segs = [(str(raw_prompt), True, 0)] if raw_prompt else []
        counts, total, estimated = await counter.count_turns([segs] if segs else [])
        sig = _hash_turn_chain([segs] if segs else [], counts)
        max_out = _positive_int(payload.get("max_tokens")) or _positive_int(payload.get("max_completion_tokens"))
        return PromptAnalysis(
            prompt_tokens=total,
            requested_max_tokens=max_out,
            estimated=estimated,
            prefix=sig,
        )

    if path == "/v1/messages":
        messages, tools = _extract_anthropic_messages(payload)
        max_out = _positive_int(payload.get("max_tokens"))
    elif path == "/v1/responses":
        messages, tools = _extract_responses_messages(payload)
        max_out = _positive_int(payload.get("max_output_tokens"))
    else:
        raw_msgs = payload.get("messages")
        messages = [m for m in raw_msgs if isinstance(m, dict)] if isinstance(raw_msgs, list) else []
        tools = [] if payload.get("tool_choice") == "none" else _normalize_tools_openai(payload.get("tools"))
        max_out = _positive_int(payload.get("max_completion_tokens")) or _positive_int(payload.get("max_tokens"))

    effort = _effective_effort(payload)
    tkw_raw = payload.get("chat_template_kwargs")
    tkw: dict[str, Any] = tkw_raw if isinstance(tkw_raw, dict) else {}
    preserve = bool(tkw.get("preserve_reasoning", True))
    turns, tail = _messages_to_turn_segments(messages, tools, effort, preserve)
    turn_counts, total, estimated = await counter.count_turns(turns, tail)
    sig = _hash_turn_chain(turns, turn_counts)
    return PromptAnalysis(
        prompt_tokens=total,
        requested_max_tokens=max_out,
        estimated=estimated,
        prefix=sig,
    )
