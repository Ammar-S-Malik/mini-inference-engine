# Benchmarks

**Setup:** NVIDIA GeForce RTX 5060, PyTorch 2.15.0 (CUDA 13.4), transformers 5.24.1 with `attn_implementation=sdpa`, triton-windows 3.9.0 (fused mode), Python 3.12.8, GPT-2 small, greedy decoding, desktop PC (expect a few percent of run-to-run noise). Every script prints this banner so results can be matched to versions.

**Method:**

- All prompts are tokenized and moved to the GPU **before** timing, for every method. Only generation is timed.
- Each measurement is the best of 2 to 3 timed runs after one warmup run with the same shapes. CUDA graphs are captured when the engine is created, before timing.
- Every method generates exactly the same number of tokens. "HF generate" is HuggingFace `generate()` with `min_new_tokens` set so EOS cannot stop it early.
- **"HF loop"** is a hand-written greedy loop over the same HuggingFace model and KV cache, without `generate()`'s per-step machinery. It is the fair baseline for "is our model implementation faster?"; `generate()` also pays for its wrapper. Before timing, each script checks that the loop produces the same tokens as `generate()`.
- "Aggregate throughput" is total tokens per second across a batch. Each individual request gets *slower* as the batch grows; section 4 measures per-request latency.

Reproduce with `benchmark.py`, `benchmark_batch.py`, `benchmark_engine.py`, `benchmark_chunked.py` and `benchmark_paged.py`; each takes `--fp16`. Benchmarks that compare several engines keep only one alive at a time: each holds a KV cache and CUDA graphs, and on an 8 GB card several fp32 engines at once overflow GPU memory, which Windows handles by paging to system RAM and slowing everything down by 10 to 100x.

## 1. Single request (`benchmark.py`)

Tokens per second, batch 1. "KV cache" is the eager reference loop (`generate_cached`). "+ CUDA graphs" is the engine with one slot.

**fp32**

| new tokens | naive | KV cache | + CUDA graphs | HF generate | HF loop | graphs vs HF loop |
|---|---|---|---|---|---|---|
| 32 | 278 | 313 | 488 | 126 | 140 | 3.49x |
| 64 | 233 | 303 | 497 | 129 | 144 | 3.46x |
| 128 | 175 | 327 | 526 | 136 | 150 | 3.51x |
| 256 | 139 | 340 | 515 | 137 | 153 | 3.36x |
| 512 | 91 | 329 | 473 | 138 | 152 | 3.12x |

**fp16**

| new tokens | naive | KV cache | + CUDA graphs | HF generate | HF loop | graphs vs HF loop |
|---|---|---|---|---|---|---|
| 32 | 304 | 283 | 718 | 133 | 141 | 5.11x |
| 64 | 294 | 265 | 726 | 132 | 145 | 5.01x |
| 128 | 296 | 277 | 739 | 120 | 139 | 5.32x |
| 256 | 309 | 270 | 741 | 134 | 143 | 5.19x |
| 512 | 253 | 265 | 738 | 134 | 140 | 5.29x |

Without a cache, throughput falls as the sequence grows because every step recomputes the whole sequence. With the cache it stays flat. At batch 1 the eager loops are limited by kernel-launch overhead, not GPU compute, which is why fp16 does not help the eager KV-cache loop at all. CUDA graphs replace a few hundred launches per token with one, and only then does fp16's cheaper math show up (about 740 tokens/s, 1.35 ms per token).

![batch 1, fp16](../benchmark_vs_hf_fp16.png)

## 2. Aggregate throughput vs batch size (`benchmark_batch.py`)

Total tokens per second across the batch, 128 new tokens per sequence. "Eager" and "graphs" are the same engine (static policy) with CUDA graphs off and on.

**fp32**

| batch | MiniInfer eager | MiniInfer graphs | HF generate | HF loop | graphs vs HF loop | vs batch 1 |
|---|---|---|---|---|---|---|
| 1 | 162 | 480 | 124 | 135 | 3.56x | 1.0x |
| 2 | 335 | 902 | 207 | 233 | 3.87x | 1.9x |
| 4 | 666 | 1640 | 447 | 499 | 3.28x | 3.4x |
| 8 | 1383 | 2918 | 890 | 1019 | 2.86x | 6.1x |
| 16 | 2774 | 3994 | 1857 | 1957 | 2.04x | 8.3x |
| 32 | 5112 | 6674 | 3679 | 3875 | 1.72x | 13.9x |
| 64 | 8056 | 8633 | 6074 | 6557 | 1.32x | 18.0x |

**fp16**

| batch | MiniInfer eager | MiniInfer graphs | HF generate | HF loop | graphs vs HF loop | vs batch 1 |
|---|---|---|---|---|---|---|
| 1 | 171 | 768 | 132 | 146 | 5.27x | 1.0x |
| 2 | 305 | 1526 | 204 | 227 | 6.72x | 2.0x |
| 4 | 619 | 2960 | 407 | 472 | 6.26x | 3.9x |
| 8 | 1279 | 5420 | 822 | 916 | 5.92x | 7.1x |
| 16 | 2463 | 9267 | 1556 | 1765 | 5.25x | 12.1x |
| 32 | 4779 | 15567 | 3077 | 3470 | 4.49x | 20.3x |
| 64 | 10728 | 23692 | 6364 | 7607 | 3.11x | 30.8x |

CUDA graphs matter most where launch overhead dominates: at small batches, and in fp16, where each kernel is cheaper. In fp32 at batch 64 the GPU is mostly busy with real math, and graphs add only 7% over eager. The gap to HuggingFace narrows as the batch grows for the same reason: both implementations approach the same matmul cost.

![fp16 aggregate throughput vs batch size](../benchmark_batch_fp16.png)
![fp32 aggregate throughput vs batch size](../benchmark_batch_fp32.png)

## 3. Continuous vs static batching (`benchmark_engine.py`, part 1)

Workload: 64 requests with output lengths drawn from nine values between 16 and 256 tokens (mean 109), all waiting at time 0. Throughput counts only useful tokens (what each request asked for). Static batching runs requests in fixed groups in arrival order, and each group lasts as long as its longest request. **MiniInfer static and continuous are the same engine, kernels and CUDA graphs; only the admission rule differs**, so the "vs static" column isolates the gain from scheduling.

**fp32**

| slots | HF static | MiniInfer static | MiniInfer continuous | vs static | vs HF |
|---|---|---|---|---|---|
| 4 | 237 | 856 | 1468 | 1.72x | 6.20x |
| 8 | 373 | 1259 | 2145 | 1.70x | 5.75x |
| 16 | 789 | 1561 | 2385 | 1.53x | 3.02x |
| 32 | 1353 | 2403 | 3006 | 1.25x | 2.22x |

**fp16**

| slots | HF static | MiniInfer static | MiniInfer continuous | vs static | vs HF |
|---|---|---|---|---|---|
| 4 | 201 | 1603 | 2659 | 1.66x | 13.22x |
| 8 | 339 | 2486 | 4094 | 1.65x | 12.09x |
| 16 | 754 | 4129 | 5766 | 1.40x | 7.65x |
| 32 | 1491 | 6470 | 7666 | 1.18x | 5.14x |

**Larger workload at 32 slots** (256 requests): static 2231 vs continuous 3511 tokens/s in fp32 (**1.57x**), static 6034 vs continuous 8186 in fp16 (**1.36x**). The smaller gain at 32 slots with 64 requests is mostly an artifact of the short run: with only two groups, the final stretch with few requests left is a large share of the time. With more requests, the steady-state gain shows.

The "vs HF" column mixes two effects (a faster implementation and a better scheduler), so read it as end-to-end, not as a scheduling result.

![Continuous vs static batching, fp16](../benchmark_engine_fp16.png)
![Continuous vs static batching, fp32](../benchmark_engine_fp32.png)

## 4. Latency under load (`benchmark_engine.py`, part 2)

16 slots, 128 requests from the same length mix, arriving as a Poisson process at 50% and 80% of the engine's measured capacity. Times in milliseconds, measured from each request's **arrival**. TTFT = time to first token; TPOT = time per output token after the first.

**fp32** (capacity about 24 requests/s)

| load | policy | TTFT p50 | TTFT p99 | TPOT p50 | e2e p50 | e2e p99 | tokens/s |
|---|---|---|---|---|---|---|---|
| 50% | static | 459 | 1089 | 3.7 | 913 | 2179 | 990 |
| 50% | continuous | 8 | 17 | 4.9 | 337 | 1337 | 1030 |
| 80% | static | 792 | 1614 | 3.6 | 1156 | 2303 | 1380 |
| 80% | continuous | 8 | 33 | 5.2 | 352 | 1414 | 1558 |

**fp16** (capacity about 57 requests/s)

| load | policy | TTFT p50 | TTFT p99 | TPOT p50 | e2e p50 | e2e p99 | tokens/s |
|---|---|---|---|---|---|---|---|
| 50% | static | 177 | 411 | 1.4 | 340 | 778 | 2372 |
| 50% | continuous | 6 | 16 | 1.9 | 139 | 540 | 2448 |
| 80% | static | 198 | 436 | 1.4 | 339 | 842 | 3578 |
| 80% | continuous | 6 | 30 | 2.1 | 160 | 590 | 3718 |

Under arrivals, latency is where continuous batching really wins. A new request starts within one decode step instead of waiting for the whole current group to finish: median TTFT drops from hundreds of milliseconds to 6 to 8 ms, and median end-to-end latency falls by 2 to 3x. The trade-off is visible too: **TPOT is 30 to 50% higher with continuous batching**, because its batches are fuller and every admission pauses decoding for a prefill. Chunked prefill is the standard fix; section 5 measures when it helps here.

## 5. Chunked prefill and fused steps (`benchmark_chunked.py`)

16 slots, 160 requests arriving as a Poisson process at 50% and 80% of capacity. One request in four has a **700-token prompt**, the rest have short prompts; outputs are 64 to 192 tokens. The budget is `max_batched_tokens`: per step, decodes first, then prompt chunks fill the rest ("none" = whole prompts). Each budget runs in two modes:

- **separate**: the default engine. Chunks (or whole prompts) run as their own eager pass between CUDA-graphed decode steps.
- **fused**: `fused=True`. Decodes and chunks share **one** pass per step, captured in CUDA graphs per token bucket, with the Triton attention kernel ([DESIGN.md](DESIGN.md#fused-steps-and-the-triton-attention-kernel)).

**ITL** (inter-token latency) is every gap between two consecutive tokens of a request; its p99 and max show the stalls a long prefill causes, which TPOT (a per-request average) hides. Times in ms; each row is the median of 3 runs by ITL p99.

**fp16** (capacity about 38 requests/s)

| load | mode | budget | ITL p50 | ITL p99 | ITL max | TPOT p50 | TTFT p50 | TTFT p99 | tokens/s |
|---|---|---|---|---|---|---|---|---|---|
| 50% | separate | none | 3.1 | 9.6 | 18.4 | 3.4 | 7 | 19 | 2304 |
| 50% | separate | 256 | 3.1 | 11.6 | 16.6 | 3.6 | 9 | 93 | 2303 |
| 50% | separate | 128 | 3.1 | 15.3 | 16.8 | 4.0 | 53 | 337 | 2222 |
| 50% | fused | none | 1.2 | 1.4 | 5.1 | 1.2 | 2 | 9 | 2322 |
| 50% | fused | 256 | 1.2 | 2.2 | 2.6 | 1.2 | 2 | 11 | 2323 |
| 50% | fused | 128 | 1.2 | 1.6 | 2.1 | 1.2 | 2 | 15 | 2323 |
| 50% | fused | 64 | 1.2 | 1.5 | 1.6 | 1.2 | 2 | 29 | 2323 |
| 80% | separate | none | 3.1 | 10.9 | 18.5 | 3.7 | 9 | 294 | 3374 |
| 80% | separate | 512 | 3.1 | 11.3 | 16.3 | 3.9 | 16 | 388 | 3316 |
| 80% | separate | 256 | 3.1 | 12.4 | 15.2 | 4.1 | 27 | 509 | 3235 |
| 80% | separate | 128 | 3.2 | 15.1 | 16.1 | 5.1 | 218 | 1111 | 2914 |
| 80% | separate | 64 | 3.2 | 15.7 | 49.6 | 6.4 | 1041 | 2972 | 2229 |
| 80% | fused | none | 1.2 | 1.5 | 9.9 | 1.2 | 2 | 11 | 3688 |
| 80% | fused | 512 | 1.2 | 2.4 | 3.9 | 1.2 | 2 | 10 | 3687 |
| 80% | fused | 256 | 1.2 | 2.3 | 2.5 | 1.2 | 2 | 12 | 3687 |
| 80% | fused | 128 | 1.2 | 1.6 | 1.8 | 1.2 | 2 | 17 | 3687 |
| 80% | fused | 64 | 1.2 | 1.5 | 1.7 | 1.2 | 2 | 32 | 3686 |

**fp32** (capacity about 14 requests/s)

| load | mode | budget | ITL p50 | ITL p99 | ITL max | TPOT p50 | TTFT p50 | TTFT p99 | tokens/s |
|---|---|---|---|---|---|---|---|---|---|
| 50% | separate | none | 9.0 | 26.3 | 60.4 | 9.4 | 12 | 66 | 814 |
| 50% | separate | 128 | 9.0 | 18.7 | 22.6 | 9.7 | 12 | 192 | 813 |
| 50% | fused | none | 3.9 | 4.8 | 39.0 | 3.9 | 6 | 44 | 819 |
| 50% | fused | 128 | 3.9 | 7.6 | 8.2 | 4.0 | 7 | 77 | 819 |
| 50% | fused | 64 | 3.9 | 6.0 | 6.1 | 4.0 | 7 | 122 | 819 |
| 80% | separate | none | 9.0 | 26.4 | 61.0 | 9.9 | 19 | 612 | 1214 |
| 80% | separate | 512 | 9.0 | 21.4 | 33.8 | 10.0 | 32 | 673 | 1209 |
| 80% | separate | 256 | 9.0 | 19.1 | 27.1 | 10.1 | 45 | 755 | 1204 |
| 80% | separate | 128 | 9.0 | 20.1 | 21.2 | 10.7 | 106 | 1098 | 1171 |
| 80% | separate | 64 | 9.5 | 21.3 | 22.3 | 12.0 | 280 | 2143 | 1092 |
| 80% | fused | none | 4.1 | 20.7 | 38.9 | 4.3 | 7 | 50 | 1299 |
| 80% | fused | 512 | 4.2 | 13.9 | 15.7 | 4.3 | 7 | 41 | 1298 |
| 80% | fused | 256 | 4.2 | 10.4 | 11.2 | 4.3 | 7 | 55 | 1298 |
| 80% | fused | 128 | 4.2 | 8.3 | 8.9 | 4.4 | 7 | 88 | 1298 |
| 80% | fused | 64 | 4.2 | 6.4 | 6.5 | 4.4 | 7 | 134 | 1299 |

(The full output, every budget at both loads, is printed by the script.)

**Separate passes: chunking helps only in fp32.** In fp32 a budget of 128 to 256 cuts the worst stall from 61 ms to 21 to 27 ms, but costs time to first token (median 19 → 45 to 106 ms at 80% load). In fp16 it does not help at all: a separate pass costs a fixed ~4 ms of Python and eager kernel launches, and a 700-token prefill only ~6 ms, so splitting it adds passes without removing real work.

**Fused steps: chunking now does what it is for, in both precisions.** With the chunk riding in the decode step, splitting a prompt costs almost nothing extra, so smaller budgets simply cap the stall:

- **fp16, 80% load, budget 128:** ITL p99 **15.1 → 1.6 ms**, worst stall **16 → 1.8 ms**, median TTFT **218 → 2 ms**, throughput **+27%** (2914 → 3687 tokens/s) against separate passes at the same budget. Against the old default (separate, no chunking): ITL p99 10.9 → 1.6 ms, worst stall 18.5 → 1.8 ms, TTFT p99 294 → 17 ms.
- **fp32, 80% load, budget 64:** ITL p99 **26.4 → 6.4 ms** and worst stall **61 → 6.5 ms** against the old default, with throughput up 7% and median TTFT down from 19 to 7 ms. The TTFT tail (p99 134 ms vs 612) is the one cost of a small budget.

**Where the gain comes from.** Three things, in order of size:

1. **Ragged attention.** The old graphed decode step attends every slot over the *longest* slot's length (rounded up to a 64-position bucket), with masking. One 700-token request makes all 16 slots read ~768 positions. The Triton kernel stops at each request's own length. Measured in fp16 with 16 slots: one request at 900 positions and fifteen at 100 cost **3.33 ms** per step in the old engine and **1.36 ms** fused (all at 100: 1.41 vs 1.18 ms). This is why ITL p50 drops from 3.1 to 1.2 ms even in steps with no prefill.
2. **No separate prefill passes.** A chunk adds about 1.6 ms to a fused step (fp16, 256 tokens) instead of a 4.6 ms eager pass of its own.
3. **Graphs for every step.** Prefill work is captured too, so no step pays eager launch overhead.

The throughput gain is smaller than the step-time gain because at these loads the engine is often waiting for requests to arrive.

![Chunked prefill and fused steps, fp16](../benchmark_chunked_fp16.png)

## 6. Paged KV cache (`benchmark_paged.py`)

The 256-request mixed workload of section 3 (outputs 16 to 256 tokens), all waiting at t=0, `max_len` 320. A request writes 108 KV positions on average, but a contiguous slot reserves 320. Within each block of rows, **every configuration has the same KV memory**: *N* contiguous slots, or the same number of positions as 16-position blocks. "Peak running" is the most requests in flight at once. Throughput counts useful tokens; best of 2 runs. "vs base" compares with the separate-pass contiguous cache, the engine's default.

- **separate**: graphed decode steps; the paged cache gathers each slot's blocks into a contiguous copy, then calls SDPA.
- **fused**: `fused=True`; the Triton kernel reads keys and values through the block table, with no copy.

| KV budget (positions) | mode | cache | slots | peak running | fp32 tok/s | vs base | fp16 tok/s | vs base |
|---|---|---|---|---|---|---|---|---|
| 1280 | separate | contiguous | 4 | 4 | 1669 | 1.00x | 2953 | 1.00x |
| 1280 | separate | paged | 4 | 4 | 1477 | 0.89x | 2600 | 0.88x |
| 1280 | separate | paged | 8 | 8 | 1729 | 1.04x | 3341 | 1.13x |
| 1280 | separate | paged | 16 | 13 | 1158 | 0.69x | 2878 | 0.97x |
| 1280 | fused | contiguous | 4 | 4 | 2008 | 1.20x | 3936 | 1.33x |
| 1280 | fused | paged | 4 | 4 | 1962 | 1.18x | 3801 | 1.29x |
| 1280 | fused | paged | 8 | 8 | 2732 | **1.64x** | 5734 | **1.94x** |
| 1280 | fused | paged | 16 | 13 | 1975 | 1.18x | 5741 | **1.94x** |
| 2560 | separate | contiguous | 8 | 8 | 2412 | 1.00x | 4524 | 1.00x |
| 2560 | separate | paged | 8 | 8 | 2071 | 0.86x | 3739 | 0.83x |
| 2560 | separate | paged | 16 | 16 | 2075 | 0.86x | 4807 | 1.06x |
| 2560 | separate | paged | 32 | 25 | 1474 | 0.61x | 3549 | 0.78x |
| 2560 | fused | contiguous | 8 | 8 | 3431 | 1.42x | 7343 | 1.62x |
| 2560 | fused | paged | 8 | 8 | 3346 | 1.39x | 7069 | 1.56x |
| 2560 | fused | paged | 16 | 16 | 3712 | **1.54x** | 10815 | **2.39x** |
| 2560 | fused | paged | 32 | 25 | 3631 | 1.51x | 9813 | 2.17x |
| 5120 | separate | contiguous | 16 | 16 | 2774 | 1.00x | 6228 | 1.00x |
| 5120 | separate | paged | 16 | 16 | 2292 | 0.83x | 5008 | 0.80x |
| 5120 | separate | paged | 32 | 32 | 2541 | 0.92x | 5967 | 0.96x |
| 5120 | separate | paged | 64 | 45 | 1559 | 0.56x | 4089 | 0.66x |
| 5120 | fused | contiguous | 16 | 16 | 4312 | 1.55x | 12889 | 2.07x |
| 5120 | fused | paged | 16 | 16 | 4244 | 1.53x | 12363 | 1.99x |
| 5120 | fused | paged | 32 | 32 | 6020 | **2.17x** | 16728 | **2.69x** |
| 5120 | fused | paged | 64 | 45 | 4760 | 1.72x | 15162 | 2.43x |

**Capacity.** In the same memory the paged cache runs up to 2.8x more requests at once (45 instead of 16), because each request holds only its own positions.

**Separate passes: the gather eats the gain.** With the same slots, paging costs 11 to 20%: attention copies each slot's blocks every step (3.2 ms per step for 64 slots at 256 positions, close to the GPU's memory bandwidth). Extra concurrency wins only at the tightest budget (up to 1.13x).

**Fused: paging is free, so its capacity turns into throughput.** With the Triton kernel the paged cache runs within 2 to 4% of the contiguous one at the same slots (no copy; the remaining cost is the block-table lookup), so the extra requests it fits pay off: **2.69x** the default engine in fp16 and **2.17x** in fp32 at a 5120-position budget, and 1.3 to 1.5x over fused contiguous in the same memory. Part of the fused gain applies to the contiguous cache too (1.2 to 2.1x): ragged attention (each request reads only its own length; outputs here range from 16 to 256 tokens) and prompts riding in the decode step instead of eager prefill passes (section 5).

**Still not free: idle slots.** 4x the slots is slower than 2x in every block. With 4x, requests wait for memory (peak 13, 25 or 45 running), and every step is padded to a CUDA-graph bucket sized by the slot count, while the scheduler's Python work per step grows with the slot count.

![Paged KV cache, fp16](../benchmark_paged_fp16.png)

## Caveats

- These numbers replace an earlier set measured on an older PyTorch with a different method: tokenization inside the static-batching timer, and no hand-written HF baseline. Old and new tables should not be compared directly.
- Speedups over "HF generate" include `generate()`'s wrapper overhead. Use the "HF loop" columns for implementation-to-implementation comparisons.
- "Best of N runs" reports the best case, not the median. Run-to-run noise on this desktop is a few percent.
- fp16 outputs are checked against fp16 single-sequence generation, allowing differences only at near-tied tokens (see [DESIGN.md](DESIGN.md#how-correctness-is-checked)).
