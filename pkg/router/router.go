package router

import (
	"math"
	"sync/atomic"

	"github.com/Bilwasiva/kvrouter-go/pkg/radix"
)

// Policy identifies the routing strategy used to assign inference requests to GPU workers.
type Policy string

const (
	PolicyRoundRobin     Policy = "round_robin"
	PolicyLeastLoaded    Policy = "least_loaded"
	PolicyStrictAffinity Policy = "strict_affinity"
	PolicyKVRouter       Policy = "kvrouter"
)

// WorkerState captures the live telemetry snapshot of a single GPU inference worker.
type WorkerState struct {
	ID              int
	ActiveTokens    int     // Prefill + decode tokens queued or executing
	MaxQueueTokens  int     // Soft concurrency budget before queueing spikes
	KVBlocksUsed    int     // Currently allocated KV blocks
	KVBlocksMax     int     // Total KV-cache block capacity
	PrefillRateTokS float64 // Tokens/sec prefill speed
	DecodeRateTokS  float64 // Tokens/sec decode speed
	AvailableAtMs   float64 // Virtual timeline completion timestamp for discrete-event sim
	RequestsServed  int
}

// KVPressure returns the normalized [0,1] KV-cache memory pressure of a worker.
func (w *WorkerState) KVPressure() float64 {
	if w.KVBlocksMax <= 0 {
		return 0
	}
	p := float64(w.KVBlocksUsed) / float64(w.KVBlocksMax)
	if p > 1.0 {
		return 1.0
	}
	return p
}

// QueueLoad returns the normalized queue pressure of a worker.
func (w *WorkerState) QueueLoad() float64 {
	if w.MaxQueueTokens <= 0 {
		return 0
	}
	return float64(w.ActiveTokens) / float64(w.MaxQueueTokens)
}

// Config configures the joint cache-affinity + load-aware router scoring weights.
type Config struct {
	Policy               Policy
	AlphaCacheAffinity   float64 // Weight on prefix cache hit ratio [0,1]
	BetaKVPressure       float64 // Penalty weight on KV-cache memory pressure
	GammaQueueLoad       float64 // Penalty weight on queued/active prefill load
	OverloadKVThreshold  float64 // Hard overload circuit breaker threshold
	OverloadQueueCeiling float64 // Hard queue ceiling multiplier
}

// DefaultConfig returns production-calibrated KVRouter weights balancing prefix hit locality
// against worker queuing hotspots.
func DefaultConfig(policy Policy) Config {
	return Config{
		Policy:               policy,
		AlphaCacheAffinity:   1.35,
		BetaKVPressure:       0.45,
		GammaQueueLoad:       1.15,
		OverloadKVThreshold:  0.92,
		OverloadQueueCeiling: 2.20,
	}
}

// Decision captures the router's selected worker, prefix match stats, and scoring breakdown.
type Decision struct {
	WorkerID      int
	MatchedBlocks int
	TotalBlocks   int
	HitRatio      float64
	Score         float64
	OverloadGuard bool
}

// Router dispatches incoming LLM requests across workers using the configured policy and RadixIndex.
type Router struct {
	cfg     Config
	index   *radix.RadixIndex
	rrCount uint64
}

// New constructs a new Router backed by a thread-safe RadixIndex.
func New(cfg Config, idx *radix.RadixIndex) *Router {
	return &Router{
		cfg:   cfg,
		index: idx,
	}
}

// Route selects the target GPU worker for a request given its chained KV block hashes and live worker snapshots.
func (r *Router) Route(blockHashes []uint64, workers []*WorkerState) Decision {
	n := len(workers)
	if n == 0 {
		return Decision{WorkerID: -1}
	}
	totalBlocks := len(blockHashes)
	matches := r.index.MatchPrefix(blockHashes)

	switch r.cfg.Policy {
	case PolicyRoundRobin:
		idx := int((atomic.AddUint64(&r.rrCount, 1) - 1) % uint64(n))
		w := workers[idx]
		m := matches[w.ID]
		return Decision{
			WorkerID:      w.ID,
			MatchedBlocks: m,
			TotalBlocks:   totalBlocks,
			HitRatio:      safeRatio(m, totalBlocks),
			Score:         0,
		}

	case PolicyLeastLoaded:
		bestIdx := 0
		bestLoad := math.Inf(1)
		for i, w := range workers {
			load := w.QueueLoad() + 0.25*w.KVPressure()
			if load < bestLoad {
				bestLoad = load
				bestIdx = i
			}
		}
		w := workers[bestIdx]
		m := matches[w.ID]
		return Decision{
			WorkerID:      w.ID,
			MatchedBlocks: m,
			TotalBlocks:   totalBlocks,
			HitRatio:      safeRatio(m, totalBlocks),
			Score:         -bestLoad,
		}

	case PolicyStrictAffinity:
		bestIdx := 0
		bestMatch := -1
		bestLoad := math.Inf(1)
		for i, w := range workers {
			m := matches[w.ID]
			load := w.QueueLoad()
			if m > bestMatch || (m == bestMatch && load < bestLoad) {
				bestMatch = m
				bestLoad = load
				bestIdx = i
			}
		}
		w := workers[bestIdx]
		return Decision{
			WorkerID:      w.ID,
			MatchedBlocks: bestMatch,
			TotalBlocks:   totalBlocks,
			HitRatio:      safeRatio(bestMatch, totalBlocks),
			Score:         safeRatio(bestMatch, totalBlocks),
		}

	default: // PolicyKVRouter: joint cache affinity + load-aware with overload circuit breaker
		bestIdx := 0
		bestScore := math.Inf(-1)
		overloadTriggered := false

		// Check if any non-overloaded candidate exists
		anyHealthy := false
		for _, w := range workers {
			if w.KVPressure() < r.cfg.OverloadKVThreshold && w.QueueLoad() < r.cfg.OverloadQueueCeiling {
				anyHealthy = true
				break
			}
		}

		for i, w := range workers {
			m := matches[w.ID]
			hr := safeRatio(m, totalBlocks)
			kvP := w.KVPressure()
			qL := w.QueueLoad()

			overloaded := kvP >= r.cfg.OverloadKVThreshold || qL >= r.cfg.OverloadQueueCeiling
			if anyHealthy && overloaded {
				overloadTriggered = true
				continue
			}

			score := r.cfg.AlphaCacheAffinity*hr - r.cfg.BetaKVPressure*kvP - r.cfg.GammaQueueLoad*qL
			if score > bestScore {
				bestScore = score
				bestIdx = i
			}
		}
		w := workers[bestIdx]
		m := matches[w.ID]
		return Decision{
			WorkerID:      w.ID,
			MatchedBlocks: m,
			TotalBlocks:   totalBlocks,
			HitRatio:      safeRatio(m, totalBlocks),
			Score:         bestScore,
			OverloadGuard: overloadTriggered,
		}
	}
}

func safeRatio(num, den int) float64 {
	if den <= 0 {
		return 0
	}
	return float64(num) / float64(den)
}

// TenantRequest represents a single queued request belonging to a tenant for DRR scheduling.
type TenantRequest struct {
	TenantID string
	Tokens   int
	ReqID    int
}

// DRRResult summarizes multi-tenant fairness scheduling metrics.
type DRRResult struct {
	Mode                   string             `json:"mode"`
	JainsFairnessIndex     float64            `json:"jains_fairness_index"`
	InteractiveMeanWaitTok float64            `json:"interactive_mean_wait_tokens"`
	WhaleMeanWaitTok       float64            `json:"whale_mean_wait_tokens"`
	TenantCompletedTokens  map[string]float64 `json:"tenant_completed_tokens"`
}

// EvaluateFairness compares naive FIFO queuing against Deficit Round-Robin (DRR) token fairness
// under a bursty whale tenant + interactive tenants workload over a fixed token dispatch budget.
func EvaluateFairness(quantumTokens int, dispatchBudget int) (fifo DRRResult, drr DRRResult) {
	if quantumTokens <= 0 {
		quantumTokens = 512
	}
	if dispatchBudget <= 0 {
		dispatchBudget = 16384
	}

	// Build deterministic arrival stream: 1 whale tenant drops 8 giant 4096-tok jobs ahead of
	// 4 interactive tenants each sending 16 crisp 128-tok prompts.
	var stream []TenantRequest
	id := 0
	for i := 0; i < 8; i++ {
		id++
		stream = append(stream, TenantRequest{TenantID: "whale-batch", Tokens: 4096, ReqID: id})
	}
	interactiveTenants := []string{"interactive-a", "interactive-b", "interactive-c", "interactive-d"}
	for round := 0; round < 16; round++ {
		for _, t := range interactiveTenants {
			id++
			stream = append(stream, TenantRequest{TenantID: t, Tokens: 128, ReqID: id})
		}
	}

	// 1. FIFO evaluation
	fifoCompleted := map[string]float64{
		"whale-batch": 0, "interactive-a": 0, "interactive-b": 0, "interactive-c": 0, "interactive-d": 0,
	}
	dispatched := 0
	var interWaitSum, whaleWaitSum float64
	var interCount, whaleCount float64
	for _, req := range stream {
		if dispatched >= dispatchBudget {
			break
		}
		if req.TenantID == "whale-batch" {
			whaleWaitSum += float64(dispatched)
			whaleCount++
		} else {
			interWaitSum += float64(dispatched)
			interCount++
		}
		grant := req.Tokens
		if dispatched+grant > dispatchBudget {
			grant = dispatchBudget - dispatched
		}
		fifoCompleted[req.TenantID] += float64(grant)
		dispatched += grant
	}
	if interCount == 0 {
		interWaitSum = float64(dispatchBudget)
		interCount = 1
	}
	fifo = DRRResult{
		Mode:                   "fifo",
		JainsFairnessIndex:     jainsIndex(fifoCompleted),
		InteractiveMeanWaitTok: interWaitSum / interCount,
		WhaleMeanWaitTok:       safeDiv(whaleWaitSum, whaleCount),
		TenantCompletedTokens:  fifoCompleted,
	}

	// 2. Deficit Round-Robin (DRR) evaluation
	queues := make(map[string][]TenantRequest)
	order := []string{"whale-batch", "interactive-a", "interactive-b", "interactive-c", "interactive-d"}
	deficit := make(map[string]int)
	drrCompleted := map[string]float64{
		"whale-batch": 0, "interactive-a": 0, "interactive-b": 0, "interactive-c": 0, "interactive-d": 0,
	}
	for _, req := range stream {
		queues[req.TenantID] = append(queues[req.TenantID], req)
	}

	dispatched = 0
	interWaitSum, whaleWaitSum, interCount, whaleCount = 0, 0, 0, 0
	for dispatched < dispatchBudget {
		anyActive := false
		for _, tid := range order {
			if len(queues[tid]) == 0 {
				continue
			}
			anyActive = true
			deficit[tid] += quantumTokens
			for len(queues[tid]) > 0 && queues[tid][0].Tokens <= deficit[tid] && dispatched < dispatchBudget {
				req := queues[tid][0]
				queues[tid] = queues[tid][1:]
				deficit[tid] -= req.Tokens
				if tid == "whale-batch" {
					whaleWaitSum += float64(dispatched)
					whaleCount++
				} else {
					interWaitSum += float64(dispatched)
					interCount++
				}
				grant := req.Tokens
				if dispatched+grant > dispatchBudget {
					grant = dispatchBudget - dispatched
				}
				drrCompleted[tid] += float64(grant)
				dispatched += grant
			}
		}
		if !anyActive {
			break
		}
	}
	drr = DRRResult{
		Mode:                   "deficit_round_robin",
		JainsFairnessIndex:     jainsIndex(drrCompleted),
		InteractiveMeanWaitTok: safeDiv(interWaitSum, interCount),
		WhaleMeanWaitTok:       safeDiv(whaleWaitSum, whaleCount),
		TenantCompletedTokens:  drrCompleted,
	}
	return fifo, drr
}

func jainsIndex(m map[string]float64) float64 {
	var sum, sumSq float64
	n := float64(len(m))
	if n == 0 {
		return 0
	}
	for _, v := range m {
		sum += v
		sumSq += v * v
	}
	if sumSq == 0 {
		return 1.0
	}
	return (sum * sum) / (n * sumSq)
}

func safeDiv(a, b float64) float64 {
	if b == 0 {
		return 0
	}
	return a / b
}
