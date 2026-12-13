from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import orjson
import psutil

from basalt_swarm.config import RouterSettings
from basalt_swarm.proxy import _scan_first_sse_data, create_app

FIXTURES = Path(__file__).parent / "fixtures" / "stock_v073"


def _load(name: str) -> dict | list:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


class FakeBasaltTransport(httpx.AsyncBaseTransport):
    """In-memory mock Basalt engine capturing headers, rewritten bodies, and cancellation."""

    def __init__(self, *, mode: str = "stock_streamed", serving: int = 5) -> None:
        self.mode = mode
        self.serving = serving
        self.captured_requests: list[dict] = []
        self.aborted_paths: list[str] = []
        self.stream_closed = asyncio.Event()
        self.stream_started = asyncio.Event()
        self.stream_gate: asyncio.Event | None = None
        self.hold_first_1m: asyncio.Event | None = None
        self.first_1m_entered = asyncio.Event()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, content=(FIXTURES / "health.json").read_bytes())
        if path == "/v1/status":
            st = _load("status.json")
            st["concurrency"]["serving"] = self.serving
            if self.mode == "stock_elastic":
                st["context"]["elastic_kv_ceiling"] = 1_490_944
                st["vram"]["elastic"] = True
            return httpx.Response(200, content=orjson.dumps(st))
        if path == "/slots":
            base_row = _load("slots.json")[0]
            rows = [{**base_row, "id": i} for i in range(self.serving)]
            return httpx.Response(200, content=orjson.dumps(rows))
        if path == "/metrics":
            return httpx.Response(200, content=(FIXTURES / "metrics.json").read_bytes())
        if path == "/v1/models":
            return httpx.Response(200, content=(FIXTURES / "models.json").read_bytes())
        if path == "/v1/messages/count_tokens":
            body = orjson.loads(request.content)
            if body.get("model") != "qwen4":
                err = {"type": "error", "error": {"type": "not_found_error", "message": f"model: {body.get('model')}"}}
                return httpx.Response(404, content=orjson.dumps(err))
            return httpx.Response(200, content=orjson.dumps({"input_tokens": 42}))
        if path == "/tokenize":
            body = orjson.loads(request.content)
            content = body.get("content", "")
            toks = list(range(max(1, len(content.split())) if content else 0))
            return httpx.Response(200, content=orjson.dumps({"tokens": toks}))

        raw_body = request.content
        parsed = orjson.loads(raw_body) if raw_body else {}
        hdrs = {k.lower(): v for k, v in request.headers.items()}
        self.captured_requests.append(
            {
                "path": path,
                "headers": hdrs,
                "model": parsed.get("model"),
                "raw_body": raw_body,
            }
        )

        if parsed.get("stream"):
            async def sse_gen():
                try:
                    if self.hold_first_1m is not None and hdrs.get("x-swarm-tier") == "1m":
                        self.first_1m_entered.set()
                        await self.hold_first_1m.wait()
                    self.stream_started.set()
                    if self.stream_gate is not None:
                        await self.stream_gate.wait()
                    if path == "/v1/chat/completions":
                        chunks = [
                            (
                                b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,'
                                b'"model":"qwen4","choices":[{"index":0,"delta":{"role":"assistant","content":""},'
                                b'"finish_reason":null}]}\n\n'
                            ),
                            (
                                b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,'
                                b'"model":"qwen4","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,'
                                b'"id":"call_1","type":"function","function":{"name":"read_file",'
                                b'"arguments":"{\\"path\\":\\"a.py\\"}"}}]},"finish_reason":null}]}\n\n'
                            ),
                            (
                                b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,'
                                b'"model":"qwen4","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],'
                                b'"usage":{"prompt_tokens":20,"completion_tokens":8,"total_tokens":28,'
                                b'"prompt_tokens_details":{"cached_tokens":12}}}\n\n'
                            ),
                            b"data: [DONE]\n\n",
                        ]
                    elif path == "/v1/messages":
                        anth_tools = parsed.get("tools") or []
                        tname = anth_tools[0]["name"] if anth_tools else "grep"
                        chunks = [
                            (
                                b'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1",'
                                b'"type":"message","role":"assistant","model":"qwen4","content":[],'
                                b'"usage":{"input_tokens":20,"output_tokens":0}}}\n\n'
                            ),
                            (
                                f'event: content_block_start\ndata: {{"type":"content_block_start","index":0,'
                                f'"content_block":{{"type":"tool_use","id":"tu_1","name":"{tname}",'
                                f'"input":{{}}}}}}\n\n'
                            ).encode(),
                            (
                                b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
                                b'"delta":{"type":"input_json_delta","partial_json":"{\\"q\\":\\"x\\"}"}}\n\n'
                            ),
                            b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n',
                            (
                                b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":'
                                b'"tool_use"},"usage":{"input_tokens":8,"cache_read_input_tokens":12,'
                                b'"output_tokens":7}}\n\n'
                            ),
                            b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
                        ]
                    else:
                        chunks = [
                            (
                                b'event: response.created\ndata: {"type":"response.created",'
                                b'"response":{"id":"resp_1"}}\n\n'
                            ),
                            (
                                b'event: response.completed\ndata: {"type":"response.completed",'
                                b'"response":{"id":"resp_1","usage":{"input_tokens":20,"output_tokens":5}}}\n\n'
                            ),
                        ]
                    for ch in chunks:
                        yield ch
                        await asyncio.sleep(0)
                except asyncio.CancelledError:
                    self.aborted_paths.append(path)
                    raise

            class _Stream(httpx.AsyncByteStream):
                def __init__(self, gen, on_close):
                    self._gen = gen
                    self._on_close = on_close
                    self._closed = False

                async def __aiter__(self):
                    async for item in self._gen:
                        yield item

                async def aclose(self):
                    if not self._closed:
                        self._closed = True
                        self._on_close()
                        await self._gen.aclose()

            closed_flag = False

            def mark_close():
                nonlocal closed_flag
                closed_flag = True
                self.stream_closed.set()

            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
                stream=_Stream(sse_gen(), mark_close),
            )

        return httpx.Response(
            200,
            headers={"Content-Type": "application/json"},
            content=orjson.dumps(
                {"id": "sync-1", "model": "qwen4", "choices": [{"message": {"role": "assistant", "content": "ok"}}]}
            ),
        )


async def test_openai_chat_sse_passthrough_is_byte_identical_and_rewrites_alias() -> None:
    transport = FakeBasaltTransport(mode="stock_streamed", serving=5)
    app = create_app(RouterSettings(port=8081), transport=transport, auto_poll=False)
    await app.state.router.adapter.refresh()

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        req_body = {
            "model": "qwen4:256k",
            "stream": True,
            "messages": [{"role": "user", "content": "Inspect auth.py"}],
        }
        async with client.stream("POST", "/v1/chat/completions", json=req_body) as resp:
            assert resp.status_code == 200
            assert resp.headers["x-basalt-swarm-tier"] == "256k"
            raw = await resp.aread()

    assert b'"name":"read_file"' in raw
    assert b'"cached_tokens":12' in raw
    assert raw.endswith(b"data: [DONE]\n\n")
    assert app.state.router.recent_events[-1]["aborted"] is False
    prom_bytes, _ = app.state.router.metrics.render_prometheus()
    assert 'basalt_swarm_cancellations_total{phase="streaming"} 1.0' not in prom_bytes.decode("utf-8")
    # Alias rewritten to backend_model ("qwen4") and fast lane pinned on stock_streamed
    cap = transport.captured_requests[-1]
    assert cap["model"] == "qwen4"
    assert cap["headers"]["x-session-id"] == "swarm-lane-fast-0"
    assert cap["headers"]["x-session-conversations"] == "1"


async def test_anthropic_messages_sse_and_responses_sse_preserve_tool_events_and_headers() -> None:
    transport = FakeBasaltTransport(mode="stock_elastic", serving=12)
    app = create_app(RouterSettings(), transport=transport, auto_poll=False)
    await app.state.router.adapter.refresh()

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        async with client.stream(
            "POST",
            "/v1/messages",
            headers={"x-claude-code-session-id": "cc-sess-42", "x-context-tier": "512k"},
            json={"model": "qwen4", "stream": True, "max_tokens": 256, "messages": [{"role": "user", "content": "hi"}]},
        ) as r1:
            assert r1.status_code == 200
            assert r1.headers["x-basalt-swarm-tier"] == "512k"
            body1 = await r1.aread()
        assert b"event: content_block_delta" in body1
        assert b'"partial_json":"{\\"q\\":\\"x\\"}"' in body1

        async with client.stream(
            "POST",
            "/v1/responses",
            headers={"x-session-id": "resp-sess-1"},
            json={"model": "qwen4:1m", "stream": True, "input": "plan refactor"},
        ) as r2:
            assert r2.status_code == 200
            assert r2.headers["x-basalt-swarm-tier"] == "1m"
            body2 = await r2.aread()
        assert b"event: response.completed" in body2

    # In elastic mode, original client session headers must be preserved verbatim
    assert transport.captured_requests[0]["headers"]["x-claude-code-session-id"] == "cc-sess-42"
    assert transport.captured_requests[1]["headers"]["x-session-id"] == "resp-sess-1"


async def test_tier_header_and_overflow_return_exact_api_error_shapes() -> None:
    transport = FakeBasaltTransport()
    app = create_app(RouterSettings(), transport=transport, auto_poll=False)
    await app.state.router.adapter.refresh()

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        r_bad = await client.post(
            "/v1/chat/completions",
            headers={"X-Context-Tier": "999k"},
            json={"model": "qwen4", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_bad.status_code == 400
        assert r_bad.json()["error"]["type"] == "invalid_request_error"

        r_anth = await client.post(
            "/v1/messages",
            headers={"X-Context-Tier": "256k"},
            json={
                "model": "qwen4",
                "max_tokens": 262_140,
                "messages": [{"role": "user", "content": "one two three four five six seven eight nine"}],
            },
        )
        assert r_anth.status_code == 400
        assert r_anth.json()["type"] == "error"
        assert r_anth.json()["error"]["type"] == "invalid_request_error"


async def test_256k_tool_call_bypasses_queued_1m_prefill_under_mock_contention() -> None:
    # 2 slots total: 1 guaranteed 1m lane + 1 fast lane
    transport = FakeBasaltTransport(mode="stock_streamed", serving=2)
    transport.hold_first_1m = asyncio.Event()
    app = create_app(RouterSettings(guaranteed_1m_slots=1), transport=transport, auto_poll=False)
    await app.state.router.adapter.refresh()

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        # Hold the single 1m lane open
        t_1m_active = asyncio.create_task(
            client.post(
                "/v1/chat/completions",
                json={"model": "qwen4:1m", "stream": True, "messages": [{"role": "user", "content": "arch 1"}]},
            )
        )
        await asyncio.wait_for(transport.first_1m_entered.wait(), timeout=1.0)

        # Enqueue a second 1m request (must wait on 1m lane)
        t_1m_queued = asyncio.create_task(
            client.post(
                "/v1/chat/completions",
                json={"model": "qwen4:1m", "stream": False, "messages": [{"role": "user", "content": "arch 2"}]},
            )
        )
        await asyncio.sleep(0.02)
        assert app.state.router.scheduler.queue_depth() == 1

        # 256k tool runner must complete immediately on the fast lane!
        r_fast = await asyncio.wait_for(
            client.post(
                "/v1/chat/completions",
                json={"model": "qwen4:256k", "stream": False, "messages": [{"role": "user", "content": "tool run"}]},
            ),
            timeout=1.0,
        )
        assert r_fast.status_code == 200
        assert not t_1m_queued.done()

        transport.hold_first_1m.set()
        res1, res2 = await asyncio.gather(t_1m_active, t_1m_queued)
        assert res1.status_code == 200
        assert res2.status_code == 200
    assert app.state.router.scheduler.active_count() == 0


async def test_models_endpoint_advertises_tier_aliases_and_prometheus_metrics_exports_rss() -> None:
    transport = FakeBasaltTransport()
    app = create_app(RouterSettings(backend_model="qwen4"), transport=transport, auto_poll=False)
    await app.state.router.adapter.refresh()

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        r_models = await client.get("/v1/models")
        assert r_models.status_code == 200
        ids = {m["id"] for m in r_models.json()["data"]}
        assert {"qwen4", "qwen4:1m", "qwen4:512k", "qwen4:256k", "qwen4:auto"} <= ids

        r_status = await client.get("/swarm/status")
        assert r_status.status_code == 200
        st = r_status.json()
        assert st["adapter"]["mode"] == "stock_streamed"
        assert st["process"]["rss_mib"] < 150

        r_prom = await client.get("/metrics")
        assert r_prom.status_code == 200
        assert "basalt_swarm_rss_bytes" in r_prom.text
        assert "basalt_swarm_active_leases" in r_prom.text


async def test_10mb_payload_keeps_rss_low_and_forwards_exact_bytes_when_model_matches() -> None:
    transport = FakeBasaltTransport()
    app = create_app(RouterSettings(backend_model="qwen4"), transport=transport, auto_poll=False)
    await app.state.router.adapter.refresh()

    rss_before = psutil.Process().memory_info().rss / (1024 * 1024)
    big_text = ("abcdefghi " * 950_000).strip()
    raw_payload = orjson.dumps(
        {"model": "qwen4", "stream": False, "messages": [{"role": "user", "content": big_text}]}
    )
    assert len(raw_payload) > 9_000_000

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers={"Content-Type": "application/json", "X-Context-Tier": "1m"},
            content=raw_payload,
        )
        assert resp.status_code == 200

    # Zero-copy raw byte forwarding when model == backend_model
    assert transport.captured_requests[-1]["raw_body"] == raw_payload
    rss_after = psutil.Process().memory_info().rss / (1024 * 1024)
    assert rss_after - rss_before < 80.0


async def test_model_retrieve_and_count_tokens_rewrite_tier_aliases() -> None:
    transport = FakeBasaltTransport()
    app = create_app(RouterSettings(backend_model="qwen4"), transport=transport, auto_poll=False)
    await app.state.router.adapter.refresh()

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        r_one = await client.get("/v1/models/qwen4:256k")
        assert r_one.status_code == 200
        assert r_one.json()["id"] == "qwen4:256k"
        assert r_one.json()["context_length"] == 262_144

        r_miss = await client.get("/v1/models/nonexistent")
        assert r_miss.status_code == 404

        r_cnt = await client.post(
            "/v1/messages/count_tokens",
            json={"model": "qwen4:256k", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r_cnt.status_code == 200
        assert r_cnt.json()["input_tokens"] == 42


async def test_client_disconnect_mid_stream_aborts_upstream_and_releases_lease() -> None:
    transport = FakeBasaltTransport(mode="stock_streamed", serving=1)
    transport.stream_gate = asyncio.Event()  # hold upstream SSE open after headers
    app = create_app(RouterSettings(), transport=transport, auto_poll=False)
    await app.state.router.adapter.refresh()

    receive_queue: asyncio.Queue[dict] = asyncio.Queue()
    body = orjson.dumps({"model": "qwen4:256k", "stream": True, "messages": [{"role": "user", "content": "hi"}]})
    await receive_queue.put({"type": "http.request", "body": body, "more_body": False})

    sent: list[dict] = []

    async def receive() -> dict:
        return await receive_queue.get()

    async def send(msg: dict) -> None:
        sent.append(msg)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
    }
    asgi_task = asyncio.create_task(app(scope, receive, send))
    await asyncio.wait_for(transport.stream_started.wait(), timeout=1.0)
    await asyncio.sleep(0.02)
    assert app.state.router.scheduler.active_count() == 1

    # Simulate client TCP hang-up
    await receive_queue.put({"type": "http.disconnect"})
    await asyncio.wait_for(transport.stream_closed.wait(), timeout=1.0)
    await asyncio.wait_for(asgi_task, timeout=1.0)

    assert app.state.router.scheduler.active_count() == 0
    prom_bytes, _ = app.state.router.metrics.render_prometheus()
    prom_text = prom_bytes.decode("utf-8")
    assert 'basalt_swarm_cancellations_total{phase="streaming"} 1.0' in prom_text


def test_scan_first_sse_data_ignores_openers_with_spaces_and_detects_first_token() -> None:
    # OpenAI role opener formatted via stdlib json.dumps (spaces + finish_reason: null) must NOT count as first token
    assert not _scan_first_sse_data(
        b'data: {"id": "chatcmpl-1", "choices": [{"index": 0, '
        b'"delta": {"role": "assistant", "content": ""}, "finish_reason": null}]}\n\n'
    )
    assert not _scan_first_sse_data(
        b'event: message_start\ndata: {"type": "message_start", "message": {"id": "m1"}}\n\n'
    )
    assert not _scan_first_sse_data(
        b'event: response.created\ndata: {"type": "response.created", "response": {"id": "r1"}}\n\n'
    )
    assert not _scan_first_sse_data(b": ping\n\ndata: [DONE]\n\n")

    assert _scan_first_sse_data(b'data: {"choices": [{"delta": {"content": "Hi"}}]}\n\n')
    assert _scan_first_sse_data(b'data: {"choices": [{"delta": {"tool_calls": [{"index": 0}]}}]}\n\n')
    assert _scan_first_sse_data(
        b'event: content_block_delta\n'
        b'data: {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "a"}}\n\n'
    )
    assert _scan_first_sse_data(
        b'event: response.completed\ndata: {"type": "response.completed", "response": {"id": "r1"}}\n\n'
    )
