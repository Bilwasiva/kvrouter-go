package radix

import (
	"encoding/binary"
	"hash/fnv"
	"sync"
)

// HashTokenBlocks computes chained FNV-1a 64-bit block hashes for paged KV-cache prefix matching.
// Each block hash depends on both the current block's tokens and the previous block's hash,
// matching vLLM Automatic Prefix Caching (APC) and SGLang RadixAttention semantics.
func HashTokenBlocks(tokens []uint32, blockSize int) []uint64 {
	if blockSize <= 0 || len(tokens) == 0 {
		return nil
	}
	numBlocks := len(tokens) / blockSize
	if numBlocks == 0 {
		return nil
	}
	hashes := make([]uint64, numBlocks)
	var prev uint64 = 14695981039346656037 // FNV offset basis
	var buf [8]byte
	for b := 0; b < numBlocks; b++ {
		h := fnv.New64a()
		binary.LittleEndian.PutUint64(buf[:], prev)
		_, _ = h.Write(buf[:])
		start := b * blockSize
		for i := 0; i < blockSize; i++ {
			binary.LittleEndian.PutUint32(buf[:4], tokens[start+i])
			_, _ = h.Write(buf[:4])
		}
		prev = h.Sum64()
		hashes[b] = prev
	}
	return hashes
}

type trieNode struct {
	children map[uint64]*trieNode
	workers  map[int]uint64 // workerID -> lastAccessTick
}

func newTrieNode() *trieNode {
	return &trieNode{
		children: make(map[uint64]*trieNode),
		workers:  make(map[int]uint64),
	}
}

type workerEntry struct {
	path     []uint64
	node     *trieNode
	lastTick uint64
}

// RadixIndex maintains a thread-safe prefix tree of cached KV-block hashes across GPU workers,
// with deterministic per-worker LRU capacity tracking and O(L) prefix-depth matching.
type RadixIndex struct {
	mu           sync.RWMutex
	root         *trieNode
	maxBlocks    int
	workerBlocks map[int]map[uint64]*workerEntry // workerID -> leaf blockHash -> entry
	evictions    uint64
}

// NewRadixIndex initializes a global prefix index where each worker can retain up to maxBlocksPerWorker KV blocks.
func NewRadixIndex(maxBlocksPerWorker int) *RadixIndex {
	if maxBlocksPerWorker <= 0 {
		maxBlocksPerWorker = 256
	}
	return &RadixIndex{
		root:         newTrieNode(),
		maxBlocks:    maxBlocksPerWorker,
		workerBlocks: make(map[int]map[uint64]*workerEntry),
	}
}

// MatchPrefix returns, for every worker that caches a contiguous prefix of blockHashes,
// the exact number of matched leading blocks.
func (r *RadixIndex) MatchPrefix(blockHashes []uint64) map[int]int {
	r.mu.RLock()
	defer r.mu.RUnlock()

	matches := make(map[int]int)
	curr := r.root
	for depth, bh := range blockHashes {
		next, ok := curr.children[bh]
		if !ok {
			break
		}
		curr = next
		for wID := range curr.workers {
			matches[wID] = depth + 1
		}
	}
	return matches
}

// Insert registers a sequence of KV block hashes as resident on workerID at logical clock tick,
// evicting the oldest blocks on workerID if its KV capacity is exceeded.
func (r *RadixIndex) Insert(workerID int, blockHashes []uint64, tick uint64) {
	if len(blockHashes) == 0 {
		return
	}
	r.mu.Lock()
	defer r.mu.Unlock()

	wMap, ok := r.workerBlocks[workerID]
	if !ok {
		wMap = make(map[uint64]*workerEntry)
		r.workerBlocks[workerID] = wMap
	}

	curr := r.root
	for i, bh := range blockHashes {
		next, exists := curr.children[bh]
		if !exists {
			next = newTrieNode()
			curr.children[bh] = next
		}
		curr = next
		curr.workers[workerID] = tick
		if entry, seen := wMap[bh]; seen {
			entry.lastTick = tick
		} else {
			pathCopy := make([]uint64, i+1)
			copy(pathCopy, blockHashes[:i+1])
			wMap[bh] = &workerEntry{
				path:     pathCopy,
				node:     curr,
				lastTick: tick,
			}
		}
	}

	// Deterministic LRU eviction if worker exceeds KV block budget
	for len(wMap) > r.maxBlocks {
		var oldestHash uint64
		var oldestTick uint64 = ^uint64(0)
		found := false
		for bh, entry := range wMap {
			if !found || entry.lastTick < oldestTick || (entry.lastTick == oldestTick && bh < oldestHash) {
				oldestTick = entry.lastTick
				oldestHash = bh
				found = true
			}
		}
		if !found {
			break
		}
		entry := wMap[oldestHash]
		delete(entry.node.workers, workerID)
		delete(wMap, oldestHash)
		r.evictions++
	}
}

// WorkerResidentBlocks returns the number of cached KV blocks currently held by workerID.
func (r *RadixIndex) WorkerResidentBlocks(workerID int) int {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return len(r.workerBlocks[workerID])
}

// Evictions returns the cumulative number of LRU block evictions performed.
func (r *RadixIndex) Evictions() uint64 {
	r.mu.RLock()
	defer r.mu.RUnlock()
	return r.evictions
}
