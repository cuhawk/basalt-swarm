"""CLI entrypoint for basalt-swarm serve, top, and bench commands."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import uvicorn

from basalt_swarm.bench import run_comparison
from basalt_swarm.config import RouterSettings
from basalt_swarm.proxy import create_app
from basalt_swarm.tui import run_top


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="basalt-swarm", description="Context-tiered swarm router for Basalt.")
    sub = parser.add_subparsers(dest="command", required=True)

    srv = sub.add_parser("serve", help="Run the context-tiered OpenAI/Anthropic proxy server.")
    srv.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0).")
    srv.add_argument("--port", type=int, default=8081, help="Bind port (default: 8081).")
    srv.add_argument("--upstream", default="http://127.0.0.1:18081", help="Upstream Basalt server URL.")
    srv.add_argument("--model", default="qwen4", help="Backend model ID.")
    srv.add_argument("--api-key", default=None, help="Optional upstream Bearer API key.")
    srv.add_argument("--poll-interval", type=float, default=0.25, help="Telemetry poll interval (seconds).")
    srv.add_argument("--guaranteed-1m-slots", type=int, default=4, help="Protected 1M lanes in stock streamed mode.")
    srv.add_argument("--elastic-headroom", type=float, default=0.88, help="Max fraction of elastic_kv_ceiling.")
    srv.add_argument("--default-output-reserve", type=int, default=4096, help="Output budget when max_tokens omitted.")
    srv.add_argument("--promotion-threshold", type=float, default=0.85, help="Auto-promote session tier at fill ratio.")
    srv.add_argument("--demotion-threshold", type=float, default=0.50, help="Post-compaction demotion threshold.")
    srv.add_argument("--aging-512k", type=float, default=45.0, help="Aging escalation seconds for 512K tier.")
    srv.add_argument("--aging-1m", type=float, default=90.0, help="Aging escalation seconds for 1M tier.")
    srv.add_argument(
        "--max-concurrent-large-prefills",
        type=int,
        default=1,
        help="Max concurrent large (>4K tok) 512K/1M prefills before decode begins (prevents PromptRead stalling).",
    )
    srv.add_argument(
        "--large-prefill-yield-wait",
        type=float,
        default=20.0,
        help="Seconds a queued large prefill yields while 256K requests are waiting.",
    )
    srv.add_argument("--stock-pin-lanes", action=argparse.BooleanOptionalAction, default=True)
    srv.add_argument("--allow-spill-up", action=argparse.BooleanOptionalAction, default=True)

    top = sub.add_parser("top", help="Show live terminal dashboard for a running basalt-swarm router.")
    top.add_argument("--url", default="http://127.0.0.1:8081", help="Router base URL.")
    top.add_argument("--interval", type=float, default=0.5, help="Refresh interval seconds.")

    bn = sub.add_parser("bench", help="Replay a mixed-tier swarm trace against direct and/or proxied endpoints.")
    bn.add_argument("--direct", default=None, help="Direct Basalt base URL.")
    bn.add_argument("--proxy", default=None, help="Proxied basalt-swarm base URL.")
    bn.add_argument("--trace", type=Path, default=None, help="Optional JSONL trace path (read or generate).")
    bn.add_argument("--out", type=Path, default=None, help="Output JSON report path.")
    bn.add_argument("--seed", type=int, default=42)
    bn.add_argument("--num-1m", type=int, default=6)
    bn.add_argument("--num-512k", type=int, default=4)
    bn.add_argument("--num-256k", type=int, default=12)
    bn.add_argument("--prompt-kb", type=int, default=24)

    return parser


def settings_from_args(args: argparse.Namespace) -> RouterSettings:
    return RouterSettings(
        host=args.host,
        port=args.port,
        upstream_url=args.upstream,
        backend_model=args.model,
        api_key=args.api_key,
        poll_interval_s=args.poll_interval,
        guaranteed_1m_slots=args.guaranteed_1m_slots,
        elastic_headroom_ratio=args.elastic_headroom,
        default_output_reserve=args.default_output_reserve,
        promotion_threshold=args.promotion_threshold,
        demotion_threshold=args.demotion_threshold,
        aging_512k_s=args.aging_512k,
        aging_1m_s=args.aging_1m,
        max_concurrent_large_prefills=args.max_concurrent_large_prefills,
        large_prefill_yield_wait_s=args.large_prefill_yield_wait,
        stock_pin_lanes=args.stock_pin_lanes,
        allow_spill_up=args.allow_spill_up,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        cfg = settings_from_args(args)
        app = create_app(cfg)
        uvicorn.run(app, host=cfg.host, port=cfg.port, loop="uvloop", http="httptools", log_level="info")
        return 0
    if args.command == "top":
        run_top(args.url, interval_s=args.interval)
        return 0
    if args.command == "bench":
        report = asyncio.run(
            run_comparison(
                direct_url=args.direct,
                proxy_url=args.proxy,
                trace_path=args.trace,
                out_path=args.out,
                seed=args.seed,
                num_1m=args.num_1m,
                num_512k=args.num_512k,
                num_256k=args.num_256k,
                prompt_kb=args.prompt_kb,
            )
        )
        print(json.dumps(report, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
