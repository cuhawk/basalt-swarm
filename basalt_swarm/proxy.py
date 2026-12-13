"""Starlette ASGI transparent proxy with zero-copy SSE passthrough and tier scheduling."""
from __future__ import annotations

import asyncio
import contextlib
import time
from collections import deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx
import orjson
import psutil
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import Response, StreamingResponse
from starlette.routing import Route

from basalt_swarm.adapter import BasaltAdapter
from basalt_swarm.config import RouterSettings
from basalt_swarm.metrics import SwarmMetrics
from basalt_swarm.scheduler import AdmissionRequest, BackendUnavailableError, SlotLease, SwarmScheduler
from basalt_swarm.tiers import (
    SESSION_HEADERS,
    ContextOverflowError,
    ContextTier,
    InvalidTierError,
    extract_session_id,
    parse_model_alias,
    resolve_tier,
)
from basalt_swarm.tokenizer import (
    HttpTokenizeBackend,
    SegmentTokenCounter,
    TokenCountBackend,
    analyze_request,
)

_HOP_BY_HOP = frozenset(
    {
        "host",
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "content-length",
    }
)
_SESSION_HEADER_SET = frozenset(SESSION_HEADERS)
_INFERENCE_PATHS = frozenset(
    {
        "/v1/chat/completions",
        "/v1/messages",
        "/v1/v1/messages",
        "/v1/responses",
        "/v1/completions",
    }
)
_PROCESS = psutil.Process()


@dataclass(slots=True)
class RouterRuntime:
    """Shared container bound to app.state.router."""

    settings: RouterSettings
    client: httpx.AsyncClient
    adapter: BasaltAdapter
    scheduler: SwarmScheduler
    counter: SegmentTokenCounter
    metrics: SwarmMetrics
    recent_events: deque[dict[str, Any]]


def _canonical_path(path: str) -> str:
    stripped = path.rstrip("/") or "/"
    if stripped == "/v1/v1/messages":
        return "/v1/messages"
    if stripped == "/v1/v1/messages/count_tokens":
        return "/v1/messages/count_tokens"
    return stripped


def _json_response(status: int, payload: Any, headers: dict[str, str] | None = None) -> Response:
    return Response(
        content=orjson.dumps(payload),
        status_code=status,
        media_type="application/json",
        headers=headers,
    )


def _error_response(path: str, status: int, message: str, err_type: str = "invalid_request_error") -> Response:
    if path.startswith("/v1/messages"):
        return _json_response(
            status,
            {"type": "error", "error": {"type": err_type, "message": message}},
        )
    if path == "/v1/responses":
        code = "context_length_exceeded" if "exceeds" in message else err_type
        return _json_response(
            status,
            {"error": {"type": err_type, "message": message, "param": None, "code": code}},
        )
    return _json_response(status, {"error": {"type": err_type, "message": message}})


def _forward_headers(
    incoming: Request,
    *,
    lease: SlotLease | None = None,
    api_key: str | None = None,
) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in incoming.headers.items():
        low = k.lower()
        if low in _HOP_BY_HOP:
            continue
        if lease is not None and lease.pin_session and low in _SESSION_HEADER_SET:
            continue
        out[k] = v
    if api_key and "authorization" not in {k.lower() for k in out}:
        out["Authorization"] = f"Bearer {api_key}"
    if lease is not None:
        out["X-Swarm-Tier"] = lease.tier.value
        if lease.client_session_id:
            out["X-Swarm-Original-Session"] = lease.client_session_id
        if lease.pin_session:
            out["x-session-id"] = lease.lane_id
            out["x-session-conversations"] = "1"
        if lease.target_slot_id is not None:
            out["X-Target-Slot"] = str(lease.target_slot_id)
            out["X-Context-Tier"] = lease.tier.value
    return out


def _response_headers(upstream_headers: httpx.Headers, lease: SlotLease | None, mode: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in upstream_headers.items():
        low = k.lower()
        if low in _HOP_BY_HOP or low == "content-type":
            continue
        out[k] = v
    if lease is not None:
        out["X-Basalt-Swarm-Tier"] = lease.tier.value
        out["X-Basalt-Swarm-Mode"] = mode
        out["X-Basalt-Swarm-Lane"] = lease.lane_id
        out["X-Basalt-Swarm-Matched-Prefix"] = str(lease.matched_prefix_tokens)
    return out


async def _wait_disconnect(request: Request) -> None:
    """Resolve as soon as the ASGI client disconnects."""
    try:
        while True:
            msg = await request.receive()
            if msg.get("type") == "http.disconnect":
                return
    except RuntimeError:
        return


def _scan_first_sse_data(chunk: bytes) -> bool:
    for line in chunk.splitlines():
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == b"[DONE]":
            continue
        try:
            obj = orjson.loads(payload)
        except orjson.JSONDecodeError:
            return True
        if not isinstance(obj, dict):
            return True
        choices = obj.get("choices")
        if isinstance(choices, list) and choices:
            c0 = choices[0] if isinstance(choices[0], dict) else {}
            if c0.get("finish_reason") is not None or c0.get("text"):
                return True
            delta = c0.get("delta")
            if isinstance(delta, dict):
                return bool(
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("reasoning")
                    or delta.get("tool_calls")
                )
            return False
        ev_type = obj.get("type")
        if isinstance(ev_type, str):
            if ev_type in ("message_start", "ping", "response.created", "response.in_progress"):
                continue
            if ev_type == "content_block_start":
                cb = obj.get("content_block")
                return isinstance(cb, dict) and cb.get("type") == "tool_use"
            if ev_type in ("content_block_delta", "message_delta", "message_stop", "response.completed"):
                return True
            if ev_type.endswith(".delta"):
                return True
            if ev_type == "response.output_item.added":
                item = obj.get("item")
                return isinstance(item, dict) and item.get("type") == "function_call"
            return False
        return True
    return False


def create_app(
    settings: RouterSettings | None = None,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    token_backend: TokenCountBackend | None = None,
    auto_poll: bool = True,
) -> Starlette:
    """Create the Starlette ASGI app for basalt-swarm."""
    cfg = settings or RouterSettings()
    limits = httpx.Limits(max_connections=128, max_keepalive_connections=64)
    timeout = httpx.Timeout(cfg.request_timeout_s, connect=10.0)
    client = httpx.AsyncClient(transport=transport, limits=limits, timeout=timeout)
    metrics = SwarmMetrics()
    scheduler = SwarmScheduler(cfg)
    adapter = BasaltAdapter(
        client,
        cfg.upstream_url,
        api_key=cfg.api_key,
        poll_interval_s=cfg.poll_interval_s,
        default_model=cfg.backend_model,
        on_snapshot=scheduler.update_snapshot,
    )
    tok_backend = token_backend or HttpTokenizeBackend(client, cfg.upstream_url, api_key=cfg.api_key)
    counter = SegmentTokenCounter(tok_backend, cache_entries=cfg.token_cache_entries)
    runtime = RouterRuntime(
        settings=cfg,
        client=client,
        adapter=adapter,
        scheduler=scheduler,
        counter=counter,
        metrics=metrics,
        recent_events=deque(maxlen=64),
    )

    @asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        await adapter.refresh()
        if auto_poll:
            adapter.start()
        try:
            yield
        finally:
            await adapter.stop()
            await client.aclose()

    def _sync_metrics() -> float:
        q_map = {t: scheduler.queue_depth(t) for t in (ContextTier.T256K, ContextTier.T512K, ContextTier.T1M)}
        return metrics.sync_gauges(
            queue_by_tier=q_map,
            active_leases=scheduler.active_count(),
            reserved_tokens=scheduler.reserved_tokens(),
            snap=adapter.snapshot,
        )

    async def handle_health(request: Request) -> Response:
        try:
            r = await client.get(cfg.upstream_url.rstrip("/") + "/health", timeout=3.0)
            data = orjson.loads(r.content) if r.content else {}
            status = r.status_code
        except (httpx.HTTPError, ValueError):
            data = {"status": "unavailable", "loaded": False}
            status = 503
        rss_mib = round(_sync_metrics(), 2)
        if isinstance(data, dict):
            data["basalt_swarm"] = {
                "status": "ok",
                "mode": adapter.snapshot.mode.value,
                "rss_mib": rss_mib,
            }
        return _json_response(status, data)

    async def handle_swarm_status(request: Request) -> Response:
        rss_mib = round(_sync_metrics(), 2)
        snap = adapter.snapshot
        return _json_response(
            200,
            {
                "service": "basalt-swarm",
                "upstream_url": cfg.upstream_url,
                "process": {"rss_mib": rss_mib},
                "adapter": {
                    "healthy": snap.healthy,
                    "loaded": snap.loaded,
                    "mode": snap.mode.value,
                    "model": snap.model_id,
                    "max_context": snap.max_context,
                    "elastic_kv_ceiling": snap.elastic_kv_ceiling,
                    "serving_slots": snap.serving_slots,
                    "running_slots": snap.running_slots,
                    "experts_spilled_bytes": snap.experts_spilled_bytes,
                    "ram_avail_gib": snap.ram_avail_gib,
                    "vram_used_mib": snap.vram_used_mib,
                    "vram_total_mib": snap.vram_total_mib,
                    "decode_tok_s": snap.decode_tok_s,
                    "prefill_tok_s": snap.prefill_tok_s,
                    "conversation_restores": snap.conversation_restores,
                    "host_committed_gib": snap.host_committed_gib,
                    "host_budget_gib": snap.host_budget_gib,
                },
                "scheduler": scheduler.stats_snapshot(),
                "recent_events": list(runtime.recent_events),
            },
        )

    async def handle_metrics(request: Request) -> Response:
        _sync_metrics()
        fmt = (request.query_params.get("format") or "").lower()
        accept = (request.headers.get("accept") or "").lower()
        if fmt == "json" or ("application/json" in accept and fmt != "prometheus"):
            try:
                r = await client.get(cfg.upstream_url.rstrip("/") + "/metrics", timeout=3.0)
                data = orjson.loads(r.content) if r.content else {}
                if isinstance(data, dict):
                    data["basalt_swarm"] = scheduler.stats_snapshot()
                    data["basalt_swarm"]["rss_mib"] = round(_PROCESS.memory_info().rss / (1024 * 1024), 2)
                return _json_response(r.status_code, data)
            except (httpx.HTTPError, ValueError):
                return _json_response(503, {"error": "upstream /metrics unavailable"})
        payload, ctype = metrics.render_prometheus()
        return Response(content=payload, status_code=200, media_type=ctype)

    async def _augmented_models() -> dict[str, Any]:
        try:
            r = await client.get(cfg.upstream_url.rstrip("/") + "/v1/models", timeout=5.0)
            data = orjson.loads(r.content) if r.status_code == 200 and r.content else {"object": "list", "data": []}
        except (httpx.HTTPError, ValueError):
            data = {"object": "list", "data": []}

        rows = list(data.get("data") or [])
        existing = {row.get("id") for row in rows if isinstance(row, dict)}
        base_row = next((row for row in rows if isinstance(row, dict) and row.get("id") == cfg.backend_model), None)
        template = dict(base_row) if base_row else {"id": cfg.backend_model, "object": "model", "owned_by": "basalt"}
        for suffix, cap in (("1m", 1_048_576), ("512k", 524_288), ("256k", 262_144), ("auto", 1_048_576)):
            alias_id = f"{cfg.backend_model}:{suffix}"
            if alias_id not in existing:
                rows.append({**template, "id": alias_id, "context_length": cap})
                existing.add(alias_id)
        data["data"] = rows
        return data

    async def handle_models(request: Request) -> Response:
        return _json_response(200, await _augmented_models())

    async def handle_one_model(request: Request) -> Response:
        model_id = request.path_params["model_id"].strip("/")
        data = await _augmented_models()
        row = next((m for m in data.get("data") or [] if m.get("id") == model_id), None)
        if row is None:
            return _json_response(
                404,
                {
                    "error": {
                        "type": "invalid_request_error",
                        "param": None,
                        "message": f"The model '{model_id}' does not exist",
                        "code": "model_not_found",
                    }
                },
            )
        return _json_response(200, row)

    async def handle_alias_rewrite_passthrough(request: Request) -> Response:
        path = _canonical_path(request.url.path)
        raw_body = await request.body()
        forward_body = raw_body
        if raw_body:
            try:
                parsed = orjson.loads(raw_body)
                if isinstance(parsed, dict) and isinstance(parsed.get("model"), str):
                    backend_model, _ = parse_model_alias(parsed["model"], default_backend=cfg.backend_model)
                    if backend_model != parsed["model"]:
                        parsed["model"] = backend_model
                        forward_body = orjson.dumps(parsed)
            except orjson.JSONDecodeError:
                pass
        target = cfg.upstream_url.rstrip("/") + path
        headers = _forward_headers(request, api_key=cfg.api_key)
        try:
            r = await client.post(target, content=forward_body, headers=headers)
        except httpx.HTTPError as exc:
            return _error_response(path, 502, f"upstream error: {exc}", "server_error")
        return Response(
            content=r.content,
            status_code=r.status_code,
            media_type=r.headers.get("content-type", "application/json"),
        )

    async def handle_status(request: Request) -> Response:
        try:
            r = await client.get(cfg.upstream_url.rstrip("/") + "/v1/status", timeout=5.0)
            data = orjson.loads(r.content) if r.content else {}
            if isinstance(data, dict):
                data["basalt_swarm"] = {
                    "mode": adapter.snapshot.mode.value,
                    **scheduler.stats_snapshot(),
                }
            return _json_response(r.status_code, data)
        except (httpx.HTTPError, ValueError):
            return _json_response(503, {"error": "upstream /v1/status unavailable"})

    async def handle_inference(request: Request) -> Response:
        path = _canonical_path(request.url.path)
        t_start = time.monotonic()

        if not adapter.snapshot.healthy or not adapter.snapshot.loaded:
            await adapter.refresh(fetch_metrics=False)
        if not adapter.snapshot.healthy or not adapter.snapshot.loaded:
            return _error_response(path, 503, "upstream Basalt backend is unavailable or still loading", "server_error")

        raw_body = await request.body()
        if len(raw_body) > cfg.max_body_bytes:
            return _error_response(path, 413, "request body exceeds router limit")
        try:
            payload = orjson.loads(raw_body)
        except orjson.JSONDecodeError as exc:
            return _error_response(path, 400, f"malformed JSON body: {exc}")
        if not isinstance(payload, dict):
            return _error_response(path, 400, "request body must be a JSON object")

        raw_model = payload.get("model")
        backend_model, alias_tier = parse_model_alias(
            raw_model if isinstance(raw_model, str) else None,
            default_backend=cfg.backend_model,
        )
        session_id = extract_session_id(request.headers, payload)
        session_tier = scheduler.get_session_tier(session_id)

        try:
            analysis = await analyze_request(path, payload, counter)
            decision = resolve_tier(
                header_tier=request.headers.get("x-context-tier"),
                alias_tier=alias_tier,
                session_tier=session_tier,
                prompt_tokens=analysis.prompt_tokens,
                requested_max_tokens=analysis.requested_max_tokens,
                default_output_reserve=cfg.default_output_reserve,
                promotion_threshold=cfg.promotion_threshold,
                demotion_threshold=cfg.demotion_threshold,
            )
        except InvalidTierError as exc:
            return _error_response(path, 400, str(exc))
        except ContextOverflowError as exc:
            return _error_response(path, 400, str(exc))

        if decision.promoted and session_tier is not None:
            metrics.tier_promotions_total.labels(from_tier=session_tier.value, to_tier=decision.tier.value).inc()
        elif decision.demoted and session_tier is not None:
            metrics.tier_demotions_total.labels(from_tier=session_tier.value, to_tier=decision.tier.value).inc()

        is_stream = bool(payload.get("stream"))
        if raw_model is None or raw_model == backend_model:
            forward_body = raw_body
        else:
            payload["model"] = backend_model
            forward_body = orjson.dumps(payload)
        del payload, raw_body

        admission_req = AdmissionRequest(
            tier=decision.tier,
            prompt_tokens=analysis.prompt_tokens,
            required_tokens=decision.required_tokens,
            session_id=session_id,
            prefix=analysis.prefix,
        )

        # Wait for admission while watching for client disconnect in queue.
        acquire_task = asyncio.create_task(scheduler.acquire(admission_req), name="acquire-lease")
        disc_task = asyncio.create_task(_wait_disconnect(request), name="queue-disconnect")
        try:
            done, _ = await asyncio.wait({acquire_task, disc_task}, return_when=asyncio.FIRST_COMPLETED)
            if disc_task in done and not acquire_task.done():
                acquire_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await acquire_task
                metrics.cancellations_total.labels(phase="queued").inc()
                return Response(status_code=499)
            lease = await acquire_task
        except BackendUnavailableError as exc:
            return _error_response(path, 503, str(exc), "server_error")
        finally:
            if not disc_task.done():
                disc_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await disc_task

        metrics.queue_wait_seconds.labels(tier=lease.tier.value).observe(lease.wait_s)
        if lease.matched_prefix_tokens > 0:
            metrics.prefix_matched_tokens_total.inc(lease.matched_prefix_tokens)

        upstream_headers = _forward_headers(request, lease=lease, api_key=cfg.api_key)
        target_url = cfg.upstream_url.rstrip("/") + path

        if not is_stream:
            post_task: asyncio.Task[httpx.Response] = asyncio.create_task(
                client.post(target_url, content=forward_body, headers=upstream_headers),
                name="nonstream-post",
            )
            disc_stream: asyncio.Task[None] = asyncio.create_task(
                _wait_disconnect(request), name="nonstream-disconnect"
            )
            try:
                pending_set: set[asyncio.Task[Any]] = {post_task, disc_stream}
                done, _ = await asyncio.wait(pending_set, return_when=asyncio.FIRST_COMPLETED)
                if disc_stream in done and not post_task.done():
                    post_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, httpx.HTTPError):
                        await post_task
                    metrics.cancellations_total.labels(phase="non_stream").inc()
                    return Response(status_code=499)
                resp = await post_task
            except httpx.HTTPError as exc:
                metrics.requests_total.labels(endpoint=path, tier=lease.tier.value, status="502").inc()
                return _error_response(path, 502, f"upstream error: {exc}", "server_error")
            except asyncio.CancelledError:
                post_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, httpx.HTTPError):
                    await post_task
                metrics.cancellations_total.labels(phase="non_stream").inc()
                raise
            finally:
                if not disc_stream.done():
                    disc_stream.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await disc_stream
                await scheduler.release(lease)

            dt = time.monotonic() - t_start
            metrics.ttft_seconds.labels(tier=lease.tier.value).observe(dt)
            metrics.e2e_seconds.labels(tier=lease.tier.value).observe(dt)
            metrics.requests_total.labels(
                endpoint=path, tier=lease.tier.value, status=str(resp.status_code)
            ).inc()
            runtime.recent_events.append(
                {
                    "path": path,
                    "tier": lease.tier.value,
                    "lane": lease.lane_id,
                    "prompt_tokens": analysis.prompt_tokens,
                    "matched_prefix": lease.matched_prefix_tokens,
                    "ttft_s": round(dt, 3),
                    "e2e_s": round(dt, 3),
                    "status": resp.status_code,
                }
            )
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "application/json"),
                headers=_response_headers(resp.headers, lease, adapter.snapshot.mode.value),
            )

        # Streaming zero-copy raw SSE passthrough
        try:
            up_req = client.build_request("POST", target_url, content=forward_body, headers=upstream_headers)
            del forward_body
            up_resp = await client.send(up_req, stream=True)
            del up_req
        except httpx.HTTPError as exc:
            await scheduler.release(lease)
            metrics.requests_total.labels(endpoint=path, tier=lease.tier.value, status="502").inc()
            return _error_response(path, 502, f"upstream error: {exc}", "server_error")

        if up_resp.status_code >= 400:
            try:
                err_bytes = await up_resp.aread()
            finally:
                await up_resp.aclose()
                await scheduler.release(lease)
            metrics.requests_total.labels(
                endpoint=path, tier=lease.tier.value, status=str(up_resp.status_code)
            ).inc()
            return Response(
                content=err_bytes,
                status_code=up_resp.status_code,
                media_type=up_resp.headers.get("content-type", "application/json"),
                headers=_response_headers(up_resp.headers, lease, adapter.snapshot.mode.value),
            )

        async def sse_passthrough() -> AsyncIterator[bytes]:
            first_token_recorded = False
            aborted = False

            async def watch_client() -> None:
                nonlocal aborted
                await _wait_disconnect(request)
                aborted = True
                await up_resp.aclose()

            watcher = asyncio.create_task(watch_client(), name="stream-disconnect")
            try:
                async for chunk in up_resp.aiter_raw():
                    if aborted:
                        break
                    if not first_token_recorded and _scan_first_sse_data(chunk):
                        first_token_recorded = True
                        metrics.ttft_seconds.labels(tier=lease.tier.value).observe(time.monotonic() - t_start)
                        await scheduler.mark_decoding(lease.lease_id)
                    yield chunk
            except (httpx.HTTPError, asyncio.CancelledError):
                aborted = True
                raise
            finally:
                if not watcher.done():
                    watcher.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await watcher
                if aborted:
                    metrics.cancellations_total.labels(phase="streaming").inc()
                with contextlib.suppress(Exception):
                    await up_resp.aclose()
                await scheduler.release(lease)
                e2e = time.monotonic() - t_start
                metrics.e2e_seconds.labels(tier=lease.tier.value).observe(e2e)
                metrics.requests_total.labels(
                    endpoint=path, tier=lease.tier.value, status=str(up_resp.status_code)
                ).inc()
                runtime.recent_events.append(
                    {
                        "path": path,
                        "tier": lease.tier.value,
                        "lane": lease.lane_id,
                        "prompt_tokens": analysis.prompt_tokens,
                        "matched_prefix": lease.matched_prefix_tokens,
                        "e2e_s": round(e2e, 3),
                        "aborted": aborted,
                        "status": up_resp.status_code,
                    }
                )

        return StreamingResponse(
            sse_passthrough(),
            status_code=up_resp.status_code,
            media_type=up_resp.headers.get("content-type", "text/event-stream"),
            headers=_response_headers(up_resp.headers, lease, adapter.snapshot.mode.value),
        )

    async def handle_passthrough(request: Request) -> Response:
        path = _canonical_path(request.url.path)
        query = f"?{request.url.query}" if request.url.query else ""
        target = cfg.upstream_url.rstrip("/") + path + query
        body = await request.body()
        headers = _forward_headers(request, api_key=cfg.api_key)
        try:
            r = await client.request(request.method, target, content=body or None, headers=headers)
        except httpx.HTTPError as exc:
            return _error_response(path, 502, f"upstream error: {exc}", "server_error")
        resp_hdrs = {k: v for k, v in r.headers.items() if k.lower() not in _HOP_BY_HOP and k.lower() != "content-type"}
        return Response(
            content=r.content,
            status_code=r.status_code,
            media_type=r.headers.get("content-type"),
            headers=resp_hdrs,
        )

    routes = [
        Route("/health", handle_health, methods=["GET"]),
        Route("/swarm/status", handle_swarm_status, methods=["GET"]),
        Route("/metrics", handle_metrics, methods=["GET"]),
        Route("/v1/models", handle_models, methods=["GET"]),
        Route("/v1/models/{model_id:path}", handle_one_model, methods=["GET"]),
        Route("/v1/status", handle_status, methods=["GET"]),
        Route("/v1/messages/count_tokens", handle_alias_rewrite_passthrough, methods=["POST"]),
        Route("/v1/v1/messages/count_tokens", handle_alias_rewrite_passthrough, methods=["POST"]),
        Route("/apply-template", handle_alias_rewrite_passthrough, methods=["POST"]),
        Route("/v1/chat/completions", handle_inference, methods=["POST"]),
        Route("/v1/messages", handle_inference, methods=["POST"]),
        Route("/v1/v1/messages", handle_inference, methods=["POST"]),
        Route("/v1/responses", handle_inference, methods=["POST"]),
        Route("/v1/completions", handle_inference, methods=["POST"]),
        Route("/{rest:path}", handle_passthrough, methods=["GET", "POST", "PUT", "DELETE"]),
    ]
    app = Starlette(routes=routes, lifespan=lifespan)
    app.state.router = runtime
    return app
