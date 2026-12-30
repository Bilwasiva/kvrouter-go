package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"

	"github.com/Bilwasiva/kvrouter-go/pkg/router"
	"github.com/Bilwasiva/kvrouter-go/pkg/sim"
)

const version = "1.0.0"

func main() {
	if len(os.Args) < 2 {
		printUsage()
		os.Exit(1)
	}

	switch os.Args[1] {
	case "bench":
		fs := flag.NewFlagSet("bench", flag.ExitOnError)
		workers := fs.Int("workers", 8, "Number of GPU inference workers")
		requests := fs.Int("requests", 2000, "Number of synthetic multi-turn agentic/RAG requests")
		blockSize := fs.Int("block-size", 16, "Tokens per paged KV-cache block")
		seed := fs.Int64("seed", 2026, "Deterministic PRNG seed")
		asJSON := fs.Bool("json", false, "Emit machine-readable JSON")
		_ = fs.Parse(os.Args[2:])

		res := sim.RunFullBenchmark(*workers, *requests, *blockSize, *seed)
		if *asJSON {
			enc := json.NewEncoder(os.Stdout)
			enc.SetIndent("", "  ")
			_ = enc.Encode(res)
			return
		}
		printBenchmarkTable(res)

	case "fairness":
		fs := flag.NewFlagSet("fairness", flag.ExitOnError)
		quantum := fs.Int("quantum", 512, "DRR per-round token quantum")
		budget := fs.Int("budget", 16384, "Total token dispatch budget")
		asJSON := fs.Bool("json", false, "Emit machine-readable JSON")
		_ = fs.Parse(os.Args[2:])

		fifo, drr := router.EvaluateFairness(*quantum, *budget)
		if *asJSON {
			enc := json.NewEncoder(os.Stdout)
			enc.SetIndent("", "  ")
			_ = enc.Encode(map[string]any{"fifo": fifo, "drr": drr})
			return
		}
		fmt.Printf("FIFO  -> Jain's Index: %.4f | Interactive Mean Wait: %.1f tok | Whale Wait: %.1f tok\n",
			fifo.JainsFairnessIndex, fifo.InteractiveMeanWaitTok, fifo.WhaleMeanWaitTok)
		fmt.Printf("DRR   -> Jain's Index: %.4f | Interactive Mean Wait: %.1f tok | Whale Wait: %.1f tok\n",
			drr.JainsFairnessIndex, drr.InteractiveMeanWaitTok, drr.WhaleMeanWaitTok)

	case "version", "--version", "-v":
		fmt.Printf("kvrouter-go v%s (pure Go stdlib, 0 external modules)\n", version)

	default:
		printUsage()
		os.Exit(1)
	}
}

func printUsage() {
	fmt.Println(`kvrouter-go — Zero-Dependency Prefix-Aware KV-Cache LLM Inference Router

Usage:
  kvrouter bench [--workers 8] [--requests 2000] [--block-size 16] [--seed 2026] [--json]
  kvrouter fairness [--quantum 512] [--budget 16384] [--json]
  kvrouter version`)
}

func printBenchmarkTable(res sim.BenchmarkSuite) {
	fmt.Printf("KVRouter-Go v%s | Workers=%d | Requests=%d | BlockSize=%d | Seed=%d\n\n",
		version, res.Workers, res.Requests, res.BlockSize, res.Seed)
	fmt.Printf("%-26s %8s %9s %9s %9s %9s %9s %8s\n",
		"Policy", "HitRate%", "MeanTTFT", "P99 TTFT", "MeanTPOT", "P99 TPOT", "Goodput%", "LoadCV")
	fmt.Println("-------------------------------------------------------------------------------------------------")
	for _, r := range res.PolicyReports {
		label := r.Policy
		if r.Disaggregated {
			label += "+disagg"
		}
		fmt.Printf("%-26s %7.2f%% %7.2fms %7.2fms %7.2fms %7.2fms %7.2f%% %8.4f\n",
			label, r.CacheHitRatePct, r.MeanTTFTMs, r.P99TTFTMs, r.MeanTPOTMs, r.P99TPOTMs, r.SLAGoodputPct, r.WorkerLoadCV)
	}
	fmt.Println()
	fmt.Printf("Multi-Tenant Fairness (16,384 tok budget, whale vs 4 interactive tenants):\n")
	fmt.Printf("  FIFO : Jain=%.4f | Interactive Mean Wait=%.1f tok\n",
		res.FairnessFIFO.JainsFairnessIndex, res.FairnessFIFO.InteractiveMeanWaitTok)
	fmt.Printf("  DRR  : Jain=%.4f | Interactive Mean Wait=%.1f tok\n\n",
		res.FairnessDRR.JainsFairnessIndex, res.FairnessDRR.InteractiveMeanWaitTok)
	fmt.Printf("Concurrent RadixTrie + KVRouter Throughput (%d goroutines, %d ops):\n",
		res.Concurrency.Goroutines, res.Concurrency.TotalOps)
	fmt.Printf("  %.0f ops/sec (%.1f ns/op, %.2f ms total)\n",
		res.Concurrency.OpsPerSec, res.Concurrency.NsPerOp, res.Concurrency.ElapsedMs)
}
