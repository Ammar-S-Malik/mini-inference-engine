# Benchmarks

**Setup:** NVIDIA GeForce RTX 5060, PyTorch 2.15.0 (CUDA 13.4), transformers 5.24.1 with `attn_implementation=sdpa`, Python 3.12.8, GPT-2 small, greedy decoding, desktop PC (expect a few percent of run-to-run noise). Every script prints this banner so results can be matched to versions.

**Method:**

- All prompts are tokenized and moved to the GPU **before** timing, for every method. Only generation is timed.
- Each measurement is the best of 2 to 3 timed runs after one warmup run with the same shapes. CUDA graphs are captured when the engine is created, before timing.
- Every method generates exactly the same number of tokens. "HF generate" is HuggingFace `generate()` with `min_new_tokens` set so EOS cannot stop it early.
- **"HF loop"** is a hand-written greedy loop over the same HuggingFace model and KV cache, without `generate()`'s per-step machinery. It is the fair baseline for "is our model implementation faster?"; `generate()` also pays for its wrapper. Before timing, each script checks that the loop produces the same tokens as `generate()`.
- "Aggregate throughput" is total tokens per second across a batch. Each individual request gets *slower* as the batch grows; section 4 measures per-request latency.

Reproduce with `benchmark.py`, `benchmark_batch.py` and `benchmark_engine.py`; each takes `--fp16`.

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

Under arrivals, latency is where continuous batching really wins. A new request starts within one decode step instead of waiting for the whole current group to finish: median TTFT drops from hundreds of milliseconds to 6 to 8 ms, and median end-to-end latency falls by 2 to 3x. The trade-off is visible too: **TPOT is 30 to 50% higher with continuous batching**, because its batches are fuller and every admission pauses decoding for a prefill. Chunked prefill is the standard fix.

## Caveats

- These numbers replace an earlier set measured on an older PyTorch with a different method: tokenization inside the static-batching timer, and no hand-written HF baseline. Old and new tables should not be compared directly.
- Speedups over "HF generate" include `generate()`'s wrapper overhead. Use the "HF loop" columns for implementation-to-implementation comparisons.
- "Best of N runs" reports the best case, not the median. Run-to-run noise on this desktop is a few percent.
- fp16 outputs are checked against fp16 single-sequence generation, allowing differences only at near-tied tokens (see [DESIGN.md](DESIGN.md#how-correctness-is-checked)).
