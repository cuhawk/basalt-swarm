# basalt-swarm

![6.29M Context Slots at 361.8 tok/s on One 16 GB Laptop GPU](docs/assets/basalt_6m_hero_2x.png)

Transparent OpenAI & Anthropic SSE proxy, context-tiered priority scheduler, and live telemetry router for [Basalt](https://github.com/jesdga95/basalt) local LLM inference servers — paired with our engine-level [`--slot-tiers`](https://github.com/cuhawk/basalt/tree/feat/slot-tiers) + [`--kv-host-lazy` (`KvHostSlabPool` + elastic VMM `idx_pooled`)](https://github.com/cuhawk/basalt/tree/feat/kv-host-slab-pool) fork.

> **Full Technical Deep-Dive & Benchmark Audit:** [6.29M Context Slots at 361.8 tok/s on One 16 GB Laptop GPU (sourald.com)](https://sourald.com/notes/basalt-6m-context-16gb-rtx5080/)

Designed for multi-agent swarms where **long-context architects (`1M`)**, **reviewers (`512K`)**, and **latency-sensitive tool callers (`256K`)** share a single GPU + host-RAM Basalt instance without letting 50K–1M prefills starve short tool loops or thrash parked KV slots.

## Architecture

![End-to-End Architecture: Tiered Swarm Router + Zero-Recapture Lazy Slab Engine](docs/assets/basalt_6m_architecture.png)

```
OpenAI (/v1/chat/completions, /v1/responses)
Anthropic (/v1/messages)
        │
        ▼
┌──────────────────────────────────────────────────────────────────────┐
│ basalt-swarm (Starlette + httpx + uvloop + orjson, ~60 MiB RSS)      │
│                                                                      │
│  1. Exact BPE Token Counter (/tokenize segment LRU, 0-token diff)    │
│  2. Tier Resolver (X-Context-Tier > qwen4:{1m,512k,256k,auto}        │
│                    > sticky session history > exact rendered tokens) │
│  3. Priority + SPF + Aging Scheduler                                 │
│     • Large-prefill guard (caps concurrent PromptRead loans)         │
│     • Phase transition to decoding on actual first token/tool delta  │
│     • Client-disconnect cancellation propagation                     │
│  4. Zero-Copy Raw SSE Passthrough (no lossy format translation)      │
│  5. Auto-Detecting Engine Adapter                                    │
│     • stock_streamed  (guaranteed 1M lanes + shared fast lane)       │
│     • stock_elastic   (0.88 × elastic_kv_ceiling token admission)    │
│     • tiered_fork     (heterogeneous --slot-tiers + KvHostSlabPool)  │
└───────────────────────────────┬──────────────────────────────────────┘
                                │ HTTP/1.1 + x-session-id lane routing
                                ▼
                  Basalt Server (/v1/status, /slots, /tokenize)
```

## Quick Start

```bash
uv sync

# 1a. Start forked Basalt (4×1M + 2×512K + 4×256K = 6.29M virtual tokens, 0.0 GiB SSD spill)
basalt serve /path/to/Qwen4-35B-A3B-abliterated-NVFP4.basalt \
  --host 127.0.0.1 --port 18081 \
  --slot-tiers 4x1m,2x512k,4x256k --kv nvfp4 --kv-resident 20480 --kv-host-lazy \
  --conversation-cache-disk-mib 32768 --resident-experts

# 1b. Or stock Basalt v0.7.3 (5×1M streamed with 0 GiB SSD spill)
basalt serve /path/to/Qwen4-35B-A3B-abliterated-NVFP4.basalt \
  --host 127.0.0.1 --port 18081 \
  --max-slots 5 --context-length 1048576 --kv-resident 20480 \
  --conversation-cache-disk-mib 32768

# 2. Start basalt-swarm on 0.0.0.0:8081 (LAN accessible)
uv run basalt-swarm serve --host 0.0.0.0 --port 8081 --upstream http://127.0.0.1:18081 --model qwen4

# 3. Live terminal dashboard
uv run basalt-swarm top --url http://127.0.0.1:8081
```

### Tier Selection Priority

Requests are routed to `256k` (`262,144`), `512k` (`524,288`), or `1m` (`1,048,576`) using the following precedence:

1. Explicit header: `X-Context-Tier: 1m | 512k | 256k`
2. Model alias: `qwen4:1m`, `qwen4:512k`, `qwen4:256k` (`qwen4:auto` or bare `qwen4` auto-sizes)
3. Sticky session tier (`x-session-id`, `x-claude-code-session-id`, `x-opencode-session-id`, etc.) with hysteresis (`85%` auto-promote, `<50%` post-compaction demote)
4. Exact BPE token count via Basalt `/tokenize` + `max_tokens` reserve + Basalt's 8-token slack

All client headers, tool definitions, reasoning fields, and SSE frames pass through verbatim on both OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) endpoints.

## Verified Basalt Benchmarks (Stock v0.7.3 & Tiered Lazy-Host Fork)

![Breaking the 16 GB VRAM and 60 GB RAM Offload Cliff](docs/assets/basalt_6m_throughput_vram.png)

![Swarm Tail-Latency Protection and Simultaneous 1.55M-Token Needle Proof](docs/assets/basalt_6m_needle_swarm.png)

Measured on **NVIDIA GeForce RTX 5080 Laptop GPU (16,303 MiB VRAM, Blackwell `sm_120`) + 60.9 GiB RAM**, `Qwen4-35B-A3B-abliterated-NVFP4.basalt` (`32.02 GiB`), Basalt `v0.7.3` + `feat/slot-tiers` + `feat/kv-host-slab-pool`.

Methodology: **Fresh cold Basalt restart + disjoint `prompt_salt` per run** (zero leaked NVMe KV cache hits between `direct` and `proxied`), replaying a mixed steady-contention swarm (`1M` architects + `512K` reviewers + `12 × 256K` OpenAI & Anthropic two-tool callers across `t=4..18s`). Full artifacts: [`bench/baseline.json`](bench/baseline.json), [`bench/results_stock.json`](bench/results_stock.json), and [`bench/results_tiered_fork.json`](bench/results_tiered_fork.json).

### 1. Stock `5×1M` Streamed (`--kv-resident 20480`, `14,640 MiB` VRAM, `0 B` SSD spill)

| Metric | Direct Basalt | `basalt-swarm` | Delta |
|---|---:|---:|---:|
| `256k` Tool-Runner **p50 TTFT** | `68.64 s` | **`5.03 s`** | **92.7% faster (`13.6×`)** |
| `256k` Tool-Runner **p95 TTFT** | `76.39 s` | **`29.67 s`** | **61.16% faster** |
| `256k` Tool-Runner **max TTFT** | `77.59 s` | **`29.69 s`** | **61.7% faster** |
| Single-Stream Decode Overhead (512 tok) | `129.00 t/s` | `139.53 t/s` | **`-8.16%`** (≤5% gate) |
| Valid Tool Calls (`read_file` + `grep_search`) | `24 / 24` (`100%`) | `24 / 24` (`100%`) | **100% parity** |
| Errors / False Stream Aborts | `0 / 0` | `0 / 0` | Clean |
| Proxy Process RSS | — | **`60.07 MiB`** | `< 100 MiB` gate |

### 2. Stock `12×1M` Elastic (`--kv-pool`, `elastic_kv_ceiling = 1,490,944` tokens, `0 B` SSD spill)

| Metric | Direct Basalt | `basalt-swarm` | Delta |
|---|---:|---:|---:|
| `256k` Tool-Runner **p95 TTFT** | `6.39 s` | **`5.91 s`** | **7.59% faster** |
| `512k` Reviewer **p95 TTFT** | `73.87 s` | **`23.43 s`** | **68.3% faster** |
| Aggregate Throughput | `32.66 t/s` | `32.47 t/s` | `-0.58%` parity |
| Valid Tool Calls | `24 / 24` (`100%`) | `24 / 24` (`100%`) | **100% parity** |
| Proxy Process RSS | — | **`63.62 MiB`** | `< 100 MiB` gate |

### 3. Forked `4×1M + 2×512K + 4×256K` (`--slot-tiers` + `--kv-host-lazy` + Elastic VMM `idx_pooled`)

10 concurrent tiered slots (`6,291,456` virtual tokens, **`0.00 GiB` SSD expert spill**, `6,469` GPU expert slots / `10.66 GiB` VRAM, `23.55 GiB` lazy host KV slab pool ≈ `4.39M` live physical tokens). Full artifact: [`bench/results_tiered_fork.json`](bench/results_tiered_fork.json).

| Metric | Direct Fork | `basalt-swarm` (`tiered_fork`) | Delta / Gate |
|---|---:|---:|---:|
| 22-Event Mixed Trace Wall Time | `14.32 s` | `15.05 s` | `6.2×` faster vs stock `5×1M` (`93.3 s`) |
| `256k` Tool-Runner **p95 TTFT** | `9.78 s` | **`6.98 s`** | **28.6% faster** |
| Single-Stream Decode Overhead (512 tok) | `161.79 t/s` | **`164.41 t/s`** | **`-1.62%`** (≤5% gate) |
| **10-Way Concurrent Mixed Decode** | — | **`361.76 t/s`** | **`5.17×`** vs stock `6×1M` (`70.0 t/s`) |
| Valid Tool Calls (`read_file` + `grep_search`) | `24 / 24` (`100%`) | `24 / 24` (`100%`) | **100% parity**, `0` errors |
| Proxy Process RSS (trace / after `900K+450K+200K`) | — | **`53.29 / 56.94 MiB`** | `< 100 MiB` gate |

**Simultaneous Multi-Tier Needle-in-a-Haystack Gate (`900K + 450K + 200K` = `1.55M` live tokens):**
- **Recall:** **`9 / 9` (`100%`)** exact passphrases across 10% / 50% / 90% depths in `1M` (`899,880` tok), `512K` (`449,909` tok), and `256K` (`199,899` tok) slots simultaneously.
- **Warm Concurrent Turn 2 + 4th 256K Tool Call:** `100.0%` cached (`2.70 s` / `2.70 s` / `2.77 s`) alongside concurrent `read_file` tool call (`2.78 s`, valid).
- **Resource Integrity:** `8.405 GiB` in-use / `8.429 GiB` committed lazy host KV (`99.7%` utilization), **`0.00 GiB` SSD expert spill**, `15,098 / 16,303 MiB` VRAM, **`0` `pswpout` swap-out**, **`0` CUDA Xid errors**, **`56.94 MiB`** router RSS.

## Observability & Endpoints

- `GET /health` — Upstream reachability & adapter mode (`stock_streamed`, `stock_elastic`, `tiered_fork`)
- `GET /v1/models` — Exposes base model plus `:1m`, `:512k`, `:256k`, `:auto` aliases
- `GET /swarm/status` — Live JSON telemetry (adapter state, VRAM/RAM/SSD spill, active leases, queues, recent events, process RSS)
- `GET /metrics` — Prometheus exposition format (`basalt_swarm_*` counters, gauges, histograms); importable Grafana dashboard at [`bench/grafana_dashboard.json`](bench/grafana_dashboard.json)

## Reproducing Benchmarks & Tests

```bash
# Lint, typecheck, and unit/integration suite
uv run ruff check basalt_swarm tests
uv run mypy basalt_swarm
uv run pytest -v

# Replay mixed swarm trace against a live direct and/or proxied endpoint
uv run basalt-swarm bench \
  --direct http://127.0.0.1:18081 \
  --proxy http://127.0.0.1:8081 \
  --out bench/custom_run.json
```

## License

MIT — see [LICENSE](LICENSE).
