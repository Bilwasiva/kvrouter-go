# KVRouter-Go

[![CI](https://github.com/Bilwasiva/kvrouter-go/actions/workflows/ci.yml/badge.svg)](https://github.com/Bilwasiva/kvrouter-go/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Bilwasiva/kvrouter-go?style=flat-square)](https://github.com/Bilwasiva/kvrouter-go/releases)
[![Go](https://img.shields.io/badge/Go-1.22%2B_Zero_Deps-00add8?style=flat-square)](https://go.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0b827c?style=flat-square)](LICENSE)

**Zero-dependency Pure Go prefix-aware KV-cache LLM inference router, thread-safe RadixTrie block tracker, disaggregated prefill–decode cluster simulator, and multi-tenant Deficit Round-Robin (DRR) token fairness engine.**

Part of [Bilwasiva Basu Mallick's Polyglot Open-Source Ecosystem](https://bilwasiva.github.io/opensource/) · [Architecture Deep Dive (`ARCHITECTURE.md`)](ARCHITECTURE.md) · [Interactive System Spec](https://bilwasiva.github.io/projects/#spec=kvrouter-go-oss)

---

## Why KVRouter-Go Exists

Modern multi-turn agentic and RAG workloads reuse 70–95% of prompt tokens across turns (shared system prompts, tool schemas, retrieved documents). Naive serving routers fail in opposite directions:
- **Round-Robin / Least-Loaded** scatter identical prefixes across GPU workers, wasting massive prefill compute and pushing `P99 TTFT` past SLA.
- **Strict Prefix Affinity** pins hot Zipf templates onto one worker, triggering extreme load skew (`LoadCV > 1.15`) and queue collapse.
- **Colocated Prefill + Decode** causes heavy uncached prefills to stall decode `P99 TPOT`.
- **FIFO Queuing** allows bursty whale batch jobs to completely starve interactive tenants.

**KVRouter-Go** solves all four in **0 external Go modules** using chained FNV-1a paged KV block hashing (`16 tok/block`), a `sync.RWMutex` Radix Prefix Tree with deterministic LRU eviction, joint affinity + load scoring with an overload circuit breaker, disaggregated P/D modeling, and Deficit Round-Robin token fairness.

---

## Quick Start

```bash
git clone https://github.com/Bilwasiva/kvrouter-go.git
cd kvrouter-go
go test -race -v ./...
go run ./cmd/kvrouter bench --workers 8 --requests 2000 --seed 2026
```

Or install the CLI directly:

```bash
go install github.com/Bilwasiva/kvrouter-go/cmd/kvrouter@v1.0.0
kvrouter bench --workers 8 --requests 2000 --seed 2026 --json
```

---

## Verified Executed Benchmark (`--workers 8 --requests 2000 --block-size 16 --seed 2026`)

| Routing Policy | Cache Hit % | Mean TTFT | P99 TTFT | Mean TPOT | P99 TPOT | SLA Goodput | Worker Load CV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `round_robin` | 60.38% | 29.82 ms | 127.37 ms | 13.83 ms | 24.65 ms | 97.10% | 0.0000 |
| `least_loaded` | 62.39% | 21.49 ms | 102.86 ms | 12.91 ms | 21.93 ms | 99.05% | 0.4972 |
| `strict_affinity` | 91.90% | 5.60 ms | 32.00 ms | 11.15 ms | 14.07 ms | 100.00% | 1.1542 |
| **`kvrouter`** | **91.19%** | **6.69 ms** | **61.71 ms** | **11.27 ms** | **17.37 ms** | **99.95%** | **0.4522** |
| **`kvrouter+disagg`** | **91.19%** | **9.09 ms** | **64.11 ms** | **11.81 ms** | **12.11 ms** | **100.00%** | **0.4522** |

Key takeaways from the executed trace:
- **`+30.81 pp` Cache Hit Uplift & `-77.57%` Mean TTFT** (`29.82 ms → 6.69 ms`, **`-51.55%` P99 TTFT**) over Round-Robin while cutting hotspot skew **`-60.82%`** vs. Strict Affinity (`LoadCV 1.1542 → 0.4522`).
- **Disaggregated Prefill–Decode (`kvrouter+disagg`)** cuts `P99 TPOT` **`-50.87%`** vs. Round-Robin (`24.65 ms → 12.11 ms`) and **`-30.28%`** vs. colocated `kvrouter` (`17.37 ms → 12.11 ms`), hitting **`100.00%` SLA Goodput**.
- **Multi-Tenant Fairness (`16,384` tok budget, whale vs. 4 interactive tenants):** DRR boosts Jain's Fairness Index **`3.2×`** (`0.2000 → 0.6400`) and cuts interactive tenant wait **`-75.4%`** (`16,384 → 4,032` tokens).
- **Concurrent Throughput (4 goroutines, `100,000` ops, `go test -race` clean):** **`823,894 ops/sec`** (`1,213.8 ns/op`).

---

## Citation

See [`CITATION.cff`](CITATION.cff). Licensed under [MIT](LICENSE).
