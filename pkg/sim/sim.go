package sim

import (
	"math"
	"math/rand"
	"sort"
	"sync"
	"time"

	"github.com/Bilwasiva/kvrouter-go/pkg/radix"
	"github.com/Bilwasiva/kvrouter-go/pkg/router"
)

// Request represents a synthetic multi-turn agentic or RAG LLM inference request.
type Request struct {
	ID            int
	ArrivalMs     float64
	PromptTokens  []uint32
	BlockHashes   []uint64
	OutputTokens  int
	TemplateID    int
	SessionTurn   int
}

// PolicyReport aggregates executed cluster metrics for a single routing policy.
type PolicyReport struct {
	Policy                string  `json:"policy"`
	Disaggregated         bool    `json:"disaggregated"`
	Requests              int     `json:"requests"`
	CacheHitRatePct       float64 `json:"cache_hit_rate_pct"`
	MeanTTFTMs            float64 `json:"mean_ttft_ms"`
	P95TTFTMs             float64 `json:"p95_ttft_ms"`
	P99TTFTMs             float64 `json:"p99_ttft_ms"`
	MeanTPOTMs            float64 `json:"mean_tpot_ms"`
	P99TPOTMs             float64 `json:"p99_tpot_ms"`
	SLAGoodputPct         float64 `json:"sla_goodput_pct"`
	WorkerLoadCV          float64 `json:"worker_load_cv"`
	OverloadGuardTriggers int     `json:"overload_guard_triggers"`
	Evictions             uint64  `json:"lru_evictions"`
}

// ConcurrencyBenchReport measures multithreaded RadixTrie + Router throughput.
type ConcurrencyBenchReport struct {
	Goroutines int     `json:"goroutines"`
	TotalOps   int     `json:"total_ops"`
	ElapsedMs  float64 `json:"elapsed_ms"`
	OpsPerSec  float64 `json:"ops_per_sec"`
	NsPerOp    float64 `json:"ns_per_op"`
}

// BenchmarkSuite combines routing policy sweeps, disaggregated P/D comparison, DRR fairness, and concurrency throughput.
type BenchmarkSuite struct {
	Seed            int64                  `json:"seed"`
	Workers         int                    `json:"workers"`
	Requests        int                    `json:"requests"`
	BlockSize       int                    `json:"block_size"`
	PolicyReports   []PolicyReport         `json:"policy_reports"`
	FairnessFIFO    router.DRRResult       `json:"fairness_fifo"`
	FairnessDRR     router.DRRResult       `json:"fairness_drr"`
	Concurrency     ConcurrencyBenchReport `json:"concurrency"`
}

// GenerateWorkload synthesizes a realistic Zipf-skewed multi-turn agentic / RAG prompt stream
// with shared system prompts (512–1024 tokens), conversation prefix reuse, and variable output lengths.
func GenerateWorkload(numRequests, blockSize int, seed int64) []Request {
	rng := rand.New(rand.NewSource(seed))

	// 12 shared enterprise agent/RAG system prompt templates (1 hot Zipf template + long tail)
	const numTemplates = 12
	templates := make([][]uint32, numTemplates)
	for t := 0; t < numTemplates; t++ {
		tLen := (48 + (t%4)*16) * blockSize // 768 to 1536 shared prefix tokens
		toks := make([]uint32, tLen)
		for i := range toks {
			toks[i] = uint32(100000 + t*5000 + i)
		}
		templates[t] = toks
	}

	// Track active multi-turn sessions per template so subsequent turns extend cached prefixes
	sessions := make([][]uint32, numTemplates)
	for t := 0; t < numTemplates; t++ {
		sessions[t] = append([]uint32(nil), templates[t]...)
	}

	reqs := make([]Request, numRequests)
	clockMs := 0.0
	for i := 0; i < numRequests; i++ {
		// Bursty Poisson arrivals (~180 req/s cluster load so load-unaware affinity triggers real queuing!)
		interArrivalMs := -math.Log(1.0-rng.Float64()*0.9999) * 5.6
		clockMs += interArrivalMs

		// Zipf-like skew: template 0 gets ~38% of traffic, template 1 gets ~22%, rest distributed
		u := rng.Float64()
		var tmpl int
		switch {
		case u < 0.38:
			tmpl = 0
		case u < 0.60:
			tmpl = 1
		case u < 0.75:
			tmpl = 2
		default:
			tmpl = 3 + rng.Intn(numTemplates-3)
		}

		// Reset or extend multi-turn session
		if rng.Float64() < 0.22 || len(sessions[tmpl]) > 220*blockSize {
			sessions[tmpl] = append([]uint32(nil), templates[tmpl]...)
		}
		turnDelta := (4 + rng.Intn(8)) * blockSize
		delta := make([]uint32, turnDelta)
		for j := range delta {
			delta[j] = uint32(900000 + i*257 + j)
		}
		prompt := make([]uint32, len(sessions[tmpl])+len(delta))
		copy(prompt, sessions[tmpl])
		copy(prompt[len(sessions[tmpl]):], delta)
		sessions[tmpl] = prompt

		outToks := 32 + rng.Intn(96)
		reqs[i] = Request{
			ID:           i + 1,
			ArrivalMs:    clockMs,
			PromptTokens: prompt,
			BlockHashes:  radix.HashTokenBlocks(prompt, blockSize),
			OutputTokens: outToks,
			TemplateID:   tmpl,
			SessionTurn:  len(prompt) / blockSize,
		}
	}
	return reqs
}

// RunPolicy simulates a cluster of numWorkers GPU nodes handling reqs under the specified routing policy.
// When disaggregated=true, prefill interference on decode TPOT is eliminated (with a 2.4 ms KV-transfer hop).
func RunPolicy(reqs []Request, numWorkers, blockSize, maxBlocksPerWorker int, policy router.Policy, disaggregated bool) PolicyReport {
	idx := radix.NewRadixIndex(maxBlocksPerWorker)
	cfg := router.DefaultConfig(policy)
	rt := router.New(cfg, idx)

	workers := make([]*router.WorkerState, numWorkers)
	for i := 0; i < numWorkers; i++ {
		workers[i] = &router.WorkerState{
			ID:              i,
			MaxQueueTokens:  2400,
			KVBlocksMax:     maxBlocksPerWorker,
			PrefillRateTokS: 28000.0, // H100 FP8 prefill tok/s
			DecodeRateTokS:  95.0,    // Single-stream decode tok/s
		}
	}

	ttfts := make([]float64, 0, len(reqs))
	tpots := make([]float64, 0, len(reqs))
	var totalPromptBlocks, totalHitBlocks int64
	var slaPass int
	var guardTriggers int

	for i, req := range reqs {
		// Decay active queued tokens on each worker as virtual time advances to req.ArrivalMs
		for _, w := range workers {
			if w.AvailableAtMs <= req.ArrivalMs {
				w.ActiveTokens = 0
				w.AvailableAtMs = req.ArrivalMs
			} else {
				remMs := w.AvailableAtMs - req.ArrivalMs
				w.ActiveTokens = int(math.Ceil((remMs / 1000.0) * w.PrefillRateTokS))
			}
			w.KVBlocksUsed = idx.WorkerResidentBlocks(w.ID)
		}

		dec := rt.Route(req.BlockHashes, workers)
		if dec.OverloadGuard {
			guardTriggers++
		}
		w := workers[dec.WorkerID]
		w.RequestsServed++

		totalPromptBlocks += int64(dec.TotalBlocks)
		totalHitBlocks += int64(dec.MatchedBlocks)

		uncachedBlocks := dec.TotalBlocks - dec.MatchedBlocks
		if uncachedBlocks < 0 {
			uncachedBlocks = 0
		}
		uncachedTokens := uncachedBlocks * blockSize
		if uncachedTokens < blockSize {
			uncachedTokens = blockSize // minimum 1 block attention compute
		}

		queueWaitMs := math.Max(0, w.AvailableAtMs-req.ArrivalMs)
		prefillComputeMs := (float64(uncachedTokens) / w.PrefillRateTokS) * 1000.0
		kvTransferMs := 0.0
		if disaggregated {
			kvTransferMs = 2.4 // NVLink / RDMA KV transfer overhead
		}
		ttftMs := queueWaitMs + prefillComputeMs + kvTransferMs

		// Advance worker's prefill pipeline finish time
		w.AvailableAtMs = math.Max(w.AvailableAtMs, req.ArrivalMs) + prefillComputeMs
		w.ActiveTokens += uncachedTokens

		// Compute per-token decode latency (TPOT): colocated prefill stalls decode!
		baseTPOT := 1000.0 / w.DecodeRateTokS // ~10.53 ms
		var tpotMs float64
		if disaggregated {
			// Isolated decode tier: zero prefill stalls, slight batch pressure only
			tpotMs = baseTPOT + 0.15*w.KVPressure()*baseTPOT
		} else {
			// Colocated interference scales with uncached prefill contention on the worker
			interference := (float64(w.ActiveTokens) / float64(w.MaxQueueTokens)) * 9.5
			tpotMs = baseTPOT + interference
		}

		ttfts = append(ttfts, ttftMs)
		tpots = append(tpots, tpotMs)

		// Production SLA: TTFT <= 120 ms AND TPOT <= 22 ms
		if ttftMs <= 120.0 && tpotMs <= 22.0 {
			slaPass++
		}

		// Commit prefix blocks to worker's RadixIndex
		idx.Insert(w.ID, req.BlockHashes, uint64(i+1))
	}

	sort.Float64s(ttfts)
	sort.Float64s(tpots)

	hitPct := 0.0
	if totalPromptBlocks > 0 {
		hitPct = 100.0 * float64(totalHitBlocks) / float64(totalPromptBlocks)
	}

	return PolicyReport{
		Policy:                string(policy),
		Disaggregated:         disaggregated,
		Requests:              len(reqs),
		CacheHitRatePct:       round2(hitPct),
		MeanTTFTMs:            round2(mean(ttfts)),
		P95TTFTMs:             round2(percentile(ttfts, 0.95)),
		P99TTFTMs:             round2(percentile(ttfts, 0.99)),
		MeanTPOTMs:            round2(mean(tpots)),
		P99TPOTMs:             round2(percentile(tpots, 0.99)),
		SLAGoodputPct:         round2(100.0 * float64(slaPass) / float64(len(reqs))),
		WorkerLoadCV:          round4(loadCV(workers)),
		OverloadGuardTriggers: guardTriggers,
		Evictions:             idx.Evictions(),
	}
}

// RunConcurrencyBench measures lock-safe concurrent RadixIndex + KVRouter routing throughput.
func RunConcurrencyBench(goroutines, opsPerGoroutine, numWorkers, blockSize int) ConcurrencyBenchReport {
	idx := radix.NewRadixIndex(2048)
	rt := router.New(router.DefaultConfig(router.PolicyKVRouter), idx)
	workers := make([]*router.WorkerState, numWorkers)
	for i := 0; i < numWorkers; i++ {
		workers[i] = &router.WorkerState{
			ID:             i,
			MaxQueueTokens: 2400,
			KVBlocksMax:    2048,
			KVBlocksUsed:   200 + i*40,
			ActiveTokens:   100 + i*60,
		}
	}

	// Pre-populate 16 realistic prefix paths across workers
	sampleHashes := make([][]uint64, 16)
	for p := 0; p < 16; p++ {
		toks := make([]uint32, 32*blockSize)
		for j := range toks {
			toks[j] = uint32(p*10000 + j)
		}
		sampleHashes[p] = radix.HashTokenBlocks(toks, blockSize)
		idx.Insert(p%numWorkers, sampleHashes[p], uint64(p+1))
	}

	var wg sync.WaitGroup
	start := time.Now()
	for g := 0; g < goroutines; g++ {
		wg.Add(1)
		go func(gid int) {
			defer wg.Done()
			for i := 0; i < opsPerGoroutine; i++ {
				h := sampleHashes[(gid+i)%len(sampleHashes)]
				_ = rt.Route(h, workers)
			}
		}(g)
	}
	wg.Wait()
	elapsed := time.Since(start)
	totalOps := goroutines * opsPerGoroutine
	elapsedSec := elapsed.Seconds()
	if elapsedSec <= 0 {
		elapsedSec = 1e-9
	}
	return ConcurrencyBenchReport{
		Goroutines: goroutines,
		TotalOps:   totalOps,
		ElapsedMs:  round2(elapsedSec * 1000.0),
		OpsPerSec:  round2(float64(totalOps) / elapsedSec),
		NsPerOp:    round2(float64(elapsed.Nanoseconds()) / float64(totalOps)),
	}
}

// RunFullBenchmark executes all routing policies, disaggregated P/D comparison, DRR fairness, and concurrency tests.
func RunFullBenchmark(numWorkers, numRequests, blockSize int, seed int64) BenchmarkSuite {
	reqs := GenerateWorkload(numRequests, blockSize, seed)
	const maxBlocksPerWorker = 1024

	reports := []PolicyReport{
		RunPolicy(reqs, numWorkers, blockSize, maxBlocksPerWorker, router.PolicyRoundRobin, false),
		RunPolicy(reqs, numWorkers, blockSize, maxBlocksPerWorker, router.PolicyLeastLoaded, false),
		RunPolicy(reqs, numWorkers, blockSize, maxBlocksPerWorker, router.PolicyStrictAffinity, false),
		RunPolicy(reqs, numWorkers, blockSize, maxBlocksPerWorker, router.PolicyKVRouter, false),
		RunPolicy(reqs, numWorkers, blockSize, maxBlocksPerWorker, router.PolicyKVRouter, true),
	}

	fifo, drr := router.EvaluateFairness(512, 16384)
	conc := RunConcurrencyBench(4, 25000, numWorkers, blockSize)

	return BenchmarkSuite{
		Seed:          seed,
		Workers:       numWorkers,
		Requests:      numRequests,
		BlockSize:     blockSize,
		PolicyReports: reports,
		FairnessFIFO:  fifo,
		FairnessDRR:   drr,
		Concurrency:   conc,
	}
}

func mean(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	s := 0.0
	for _, x := range xs {
		s += x
	}
	return s / float64(len(xs))
}

func percentile(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	idx := int(math.Ceil(p*float64(len(sorted)))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}

func loadCV(workers []*router.WorkerState) float64 {
	if len(workers) == 0 {
		return 0
	}
	vals := make([]float64, len(workers))
	for i, w := range workers {
		vals[i] = float64(w.RequestsServed)
	}
	m := mean(vals)
	if m == 0 {
		return 0
	}
	var sq float64
	for _, v := range vals {
		d := v - m
		sq += d * d
	}
	return math.Sqrt(sq/float64(len(vals))) / m
}

func round2(v float64) float64 { return math.Round(v*100) / 100 }
func round4(v float64) float64 { return math.Round(v*10000) / 10000 }
