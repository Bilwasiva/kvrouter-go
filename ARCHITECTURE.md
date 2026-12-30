# Architecture — KVRouter-Go

`kvrouter-go` implements a zero-dependency prefix-aware LLM inference router, RadixTrie KV-cache tracker, disaggregated prefill–decode cluster simulator, and multi-tenant Deficit Round-Robin (DRR) token fairness engine in pure Go (`0` external Go modules).

## 1. System Data Flow

```text
  Incoming Prompt Tokens
          │
          ▼
  ┌──────────────────────────┐
  │  Chained FNV-1a Block    │  h_k = FNV64a(h_{k-1} || block_k)
  │  Hasher (16 tok/block)   │  Matches vLLM APC & SGLang RadixAttention
  └───────────┬──────────────┘
              │  []uint64 block hashes
              ▼
  ┌──────────────────────────┐
  │  Thread-Safe RadixIndex  │  sync.RWMutex prefix tree + per-worker LRU
  │  (pkg/radix)             │  O(L) prefix match across all GPU workers
  └───────────┬──────────────┘
              │  workerID -> matched prefix blocks
              ▼
  ┌──────────────────────────┐
  │  Joint Affinity + Load   │  S(w) = α·HitRatio(w) - β·KVPressure(w) - γ·QueueLoad(w)
  │  Router (pkg/router)     │  Hard overload guard when KVPressure ≥ 0.92 or Queue ≥ 2.20×
  └───────────┬──────────────┘
              │  selected GPU worker
              ▼
  ┌──────────────────────────┐
  │  Disaggregated P/D &     │  Eliminates colocated prefill→decode TPOT stalls
  │  DRR Token Fairness Sim  │  Protects interactive tenants from whale batch bursts
  └──────────────────────────┘
```

## 2. Core Algorithmic Mechanisms

### A. Chained Prefix Hashing (`pkg/radix`)
Paged KV-cache attention depends on the full preceding token sequence, not isolated blocks. `HashTokenBlocks` chains each 64-bit FNV-1a hash from the prior block hash (`h_k = FNV64a(h_{k-1} || tokens[k*B : (k+1)*B])`), guaranteeing that identical leading token prefixes collide to identical block IDs while divergent histories immediately branch.

### B. Joint Cache-Affinity & Load-Aware Scoring (`pkg/router`)
- **Round-Robin / Least-Loaded** ignore KV prefix residency, scattering identical multi-turn system prompts across all workers and forcing redundant prefill FLOPs.
- **Strict Affinity** greedily pins hot Zipf templates to a single worker, causing severe load imbalance and queuing tail latency (`P99 TTFT` spikes).
- **KVRouter** maximizes `S(w) = α·hitRatio(w) - β·kvPressure(w) - γ·queueLoad(w)` with an explicit overload circuit breaker so cold-cache misses are avoided without creating hot-worker queuing collapses.

### C. Disaggregated Prefill–Decode Physics (`pkg/sim`)
Colocating long uncached prefills with autoregressive decode steps stalls Time-Per-Output-Token (`TPOT`). Separating prefill and decode tiers introduces a bounded KV transfer hop (`2.4 ms` over NVLink/RDMA) while eliminating prefill interference on `P99 TPOT`.

### D. Multi-Tenant Deficit Round-Robin (DRR) Fairness (`pkg/router`)
Under FIFO queuing, bursty whale batch requests (`4,096` tokens) starve interactive tenants (`128` tokens). DRR grants each active tenant an equal per-round token quantum (`512` tokens), restoring near-optimal Jain's Fairness Index while cutting interactive wait latency dramatically.
