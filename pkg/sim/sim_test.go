package sim

import (
	"testing"

	"github.com/Bilwasiva/kvrouter-go/pkg/radix"
	"github.com/Bilwasiva/kvrouter-go/pkg/router"
)

func TestRadixChainedPrefixAndLRU(t *testing.T) {
	idx := radix.NewRadixIndex(4) // 4 blocks max per worker
	p1 := radix.HashTokenBlocks([]uint32{1, 2, 3, 4, 5, 6, 7, 8}, 2)
	p2 := radix.HashTokenBlocks([]uint32{1, 2, 3, 4, 9, 10, 11, 12}, 2)

	idx.Insert(0, p1, 1)
	matches := idx.MatchPrefix(p2)
	if matches[0] != 2 {
		t.Fatalf("expected 2-block shared prefix match on worker 0, got %d", matches[0])
	}

	// Inserting 2 more unique blocks on worker 0 should trigger LRU eviction to cap at 4 blocks
	idx.Insert(0, p2, 2)
	if got := idx.WorkerResidentBlocks(0); got != 4 {
		t.Fatalf("expected worker 0 resident blocks capped at 4, got %d", got)
	}
	if idx.Evictions() < 2 {
		t.Fatalf("expected at least 2 LRU evictions, got %d", idx.Evictions())
	}
}

func TestKVRouterBeatsBaselinesAndDisaggregationHelpsTPOT(t *testing.T) {
	suite := RunFullBenchmark(8, 1200, 16, 2026)

	var rr, ll, strict, kv, kvDisagg PolicyReport
	for _, r := range suite.PolicyReports {
		switch {
		case r.Policy == string(router.PolicyRoundRobin):
			rr = r
		case r.Policy == string(router.PolicyLeastLoaded):
			ll = r
		case r.Policy == string(router.PolicyStrictAffinity):
			strict = r
		case r.Policy == string(router.PolicyKVRouter) && !r.Disaggregated:
			kv = r
		case r.Policy == string(router.PolicyKVRouter) && r.Disaggregated:
			kvDisagg = r
		}
	}

	if kv.CacheHitRatePct <= rr.CacheHitRatePct {
		t.Fatalf("expected KVRouter hit rate (%.2f%%) > RoundRobin (%.2f%%)", kv.CacheHitRatePct, rr.CacheHitRatePct)
	}
	if kv.CacheHitRatePct <= ll.CacheHitRatePct {
		t.Fatalf("expected KVRouter hit rate (%.2f%%) > LeastLoaded (%.2f%%)", kv.CacheHitRatePct, ll.CacheHitRatePct)
	}
	if kv.P99TTFTMs >= rr.P99TTFTMs {
		t.Fatalf("expected KVRouter P99 TTFT (%.2fms) < RoundRobin (%.2fms)", kv.P99TTFTMs, rr.P99TTFTMs)
	}
	if kv.WorkerLoadCV >= strict.WorkerLoadCV {
		t.Fatalf("expected KVRouter load CV (%.4f) < StrictAffinity (%.4f)", kv.WorkerLoadCV, strict.WorkerLoadCV)
	}
	if kvDisagg.P99TPOTMs >= kv.P99TPOTMs {
		t.Fatalf("expected disaggregated P99 TPOT (%.2fms) < colocated (%.2fms)", kvDisagg.P99TPOTMs, kv.P99TPOTMs)
	}
}

func TestDRRFairnessBeatsFIFO(t *testing.T) {
	fifo, drr := router.EvaluateFairness(512, 16384)
	if drr.JainsFairnessIndex <= fifo.JainsFairnessIndex {
		t.Fatalf("expected DRR Jain index (%.4f) > FIFO (%.4f)", drr.JainsFairnessIndex, fifo.JainsFairnessIndex)
	}
	if drr.InteractiveMeanWaitTok >= fifo.InteractiveMeanWaitTok {
		t.Fatalf("expected DRR interactive wait (%.1f) < FIFO (%.1f)", drr.InteractiveMeanWaitTok, fifo.InteractiveMeanWaitTok)
	}
}

func TestConcurrentRoutingRaceFree(t *testing.T) {
	rep := RunConcurrencyBench(4, 2000, 8, 16)
	if rep.TotalOps != 8000 || rep.OpsPerSec <= 0 {
		t.Fatalf("unexpected concurrency bench result: %+v", rep)
	}
}
