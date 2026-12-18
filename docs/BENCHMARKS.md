# Benchmarks

**Setup:** NVIDIA GeForce RTX 5060, PyTorch 2.15.0 (CUDA 13.4), transformers 5.24.1 with `attn_implementation=sdpa`, Python 3.12.8, GPT-2 small, greedy decoding, desktop PC (expect a few percent of run-to-run noise). Every script prints this banner so results can be matched to versions.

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

## 5. Chunked prefill (`benchmark_chunked.py`)

16 slots, 160 requests arriving as a Poisson process at 50% and 80% of capacity. One request in four has a **700-token prompt**, the rest have short prompts; outputs are 64 to 192 tokens. The budget is `max_batched_tokens`: per step, decodes first, then prompt chunks fill the rest ("none" = whole prompts, the engine before this change). **ITL** (inter-token latency) is every gap between two consecutive tokens of a request; its p99 and max show the stalls a long prefill causes, which TPOT (a per-request average) hides. Times in ms; each row is the median of 3 runs by ITL p99.

**fp32** (capacity about 14 requests/s)

| load | budget | ITL p50 | ITL p99 | ITL max | TPOT p50 | TTFT p50 | TTFT p99 | tokens/s |
|---|---|---|---|---|---|---|---|---|
| 50% | none | 9.0 | 26.3 | 61.0 | 9.4 | 11 | 69 | 814 |
| 50% | 512 | 9.0 | 21.2 | 33.4 | 9.4 | 12 | 69 | 814 |
| 50% | 256 | 9.0 | 18.8 | 29.9 | 9.5 | 12 | 101 | 813 |
| 50% | 128 | 9.0 | 18.2 | 21.6 | 9.6 | 12 | 190 | 813 |
| 50% | 64 | 9.0 | 21.7 | 24.1 | 10.3 | 157 | 718 | 793 |
| 80% | none | 9.0 | 26.4 | 60.9 | 9.9 | 18 | 593 | 1215 |
| 80% | 512 | 9.0 | 21.3 | 33.9 | 10.0 | 31 | 680 | 1209 |
| 80% | 256 | 9.0 | 19.2 | 27.5 | 10.1 | 45 | 743 | 1205 |
| 80% | 128 | 9.0 | 19.7 | 21.5 | 10.7 | 103 | 1093 | 1172 |
| 80% | 64 | 9.5 | 21.7 | 22.6 | 12.3 | 334 | 2333 | 1080 |

**fp16** (capacity about 38 requests/s)

| load | budget | ITL p50 | ITL p99 | ITL max | TPOT p50 | TTFT p50 | TTFT p99 | tokens/s |
|---|---|---|---|---|---|---|---|---|
| 50% | none | 3.1 | 10.1 | 18.4 | 3.4 | 7 | 22 | 2293 |
| 50% | 512 | 3.1 | 9.9 | 13.2 | 3.5 | 7 | 31 | 2293 |
| 50% | 256 | 3.1 | 9.7 | 15.8 | 3.5 | 7 | 63 | 2293 |
| 50% | 128 | 3.1 | 13.2 | 15.9 | 3.8 | 46 | 248 | 2241 |
| 50% | 64 | 3.2 | 15.6 | 16.0 | 5.8 | 184 | 1219 | 1984 |
| 80% | none | 3.1 | 9.9 | 18.5 | 3.6 | 8 | 269 | 3382 |
| 80% | 512 | 3.1 | 10.8 | 15.6 | 3.7 | 15 | 353 | 3324 |
| 80% | 256 | 3.1 | 10.0 | 15.4 | 3.9 | 25 | 443 | 3270 |
| 80% | 128 | 3.2 | 14.8 | 15.7 | 4.9 | 172 | 998 | 2961 |
| 80% | 64 | 3.3 | 15.5 | 70.4 | 6.6 | 1138 | 3266 | 2143 |

**fp32: chunking works as intended.** A budget of 128 to 256 cuts the worst stall from 61 ms to 22 to 30 ms and ITL p99 by about 25%, at unchanged throughput. The price is time to first token: a long prompt now takes several steps to prefill, and at 80% load median TTFT grows from 18 ms to 45 ms (256) or 103 ms (128). Below 128 the extra passes cost more than they save.

**fp16: chunking does not help at this model size.** A prefill pass costs a fixed ~4 ms (Python plus a few hundred eager kernel launches) and only ~3 µs per prompt token, so a 700-token prefill (~6 ms) is barely more than the overhead of any pass. Splitting it adds passes without removing real work: ITL p99 stays at 10 ms down to a budget of 256 and gets worse below, while TTFT grows sharply. Chunked prefill is built for prefills that take hundreds of milliseconds (larger models, longer prompts). Making it pay off here would need cheaper chunk passes: running them in the same forward pass as the decode step, as vLLM and Sarathi-Serve do, or capturing them in CUDA graphs (see [DESIGN.md](DESIGN.md#chunked-prefill)).

![Chunked prefill, fp32](../benchmark_chunked_fp32.png)

## 6. Paged KV cache (`benchmark_paged.py`)

The 256-request mixed workload of section 3 (outputs 16 to 256 tokens), all waiting at t=0, `max_len` 320. A request writes 108 KV positions on average, but a contiguous slot reserves 320. Within each block of rows, **every configuration has the same KV memory**: *N* contiguous slots, or the same number of positions as 16-position blocks. "Peak running" is the most requests in flight at once. Throughput counts useful tokens; best of 2 runs.

| KV budget (positions) | cache | slots | peak running | fp32 tok/s | vs contiguous | fp16 tok/s | vs contiguous |
|---|---|---|---|---|---|---|---|
| 1280 | contiguous | 4 | 4 | 1662 | 1.00x | 2890 | 1.00x |
| 1280 | paged | 4 | 4 | 1468 | 0.88x | 2552 | 0.88x |
| 1280 | paged | 8 | 8 | 1705 | **1.03x** | 3331 | **1.15x** |
| 1280 | paged | 16 | 13 | 1160 | 0.70x | 2831 | 0.98x |
| 2560 | contiguous | 8 | 8 | 2420 | 1.00x | 4479 | 1.00x |
| 2560 | paged | 8 | 8 | 2053 | 0.85x | 3815 | 0.85x |
| 2560 | paged | 16 | 16 | 2072 | 0.86x | 4765 | **1.06x** |
| 2560 | paged | 32 | 25 | 1465 | 0.61x | 3597 | 0.80x |
| 5120 | contiguous | 16 | 16 | 2806 | 1.00x | 6469 | 1.00x |
| 5120 | paged | 16 | 16 | 2277 | 0.81x | 5049 | 0.78x |
| 5120 | paged | 32 | 32 | 2527 | 0.90x | 6020 | 0.93x |
| 5120 | paged | 64 | 45 | 1551 | 0.55x | 4137 | 0.64x |

**Capacity: the paged cache does what it should.** In the same memory it runs up to 2.8x more requests at once (45 instead of 16), because each request holds only its own positions.

**Throughput: at GPT-2-small scale, that capacity mostly does not turn into speed yet.** Two costs eat it:

- **The block gather.** Attention copies each slot's blocks into a contiguous tensor every step. With the same slots (rows 2, 6, 10) this costs 12 to 22%. Measured on its own, the gather for 64 slots at 256 positions takes 3.2 ms per step, close to the GPU's memory bandwidth, and the whole graphed decode step goes from 3.5 ms (contiguous) to 6.5 ms (paged). Decode attention is about two thirds of the step at these lengths, so roughly doubling its memory traffic hurts.
- **Idle slots still cost.** The graphed decode step processes every slot, including slots waiting for blocks. With 4x the slots, requests wait for memory (peak 13, 25 or 45 out of 16, 32 or 64), but every step still computes and gathers all rows.

Paging wins only where memory is the binding constraint and the extra concurrency is cheap: the smallest budgets with 2x the slots (up to **1.15x** in fp16). The fixes are known and are the next steps: an attention kernel that reads through the block table instead of gathering (what vLLM's PagedAttention kernel, FlashAttention's `block_table` argument and FlexAttention do), and decode graphs captured per batch size so that only running requests are computed (as nano-vllm does).

![Paged KV cache, fp16](../benchmark_paged_fp16.png)

## Caveats

- These numbers replace an earlier set measured on an older PyTorch with a different method: tokenization inside the static-batching timer, and no hand-written HF baseline. Old and new tables should not be compared directly.
- Speedups over "HF generate" include `generate()`'s wrapper overhead. Use the "HF loop" columns for implementation-to-implementation comparisons.
- "Best of N runs" reports the best case, not the median. Run-to-run noise on this desktop is a few percent.
- fp16 outputs are checked against fp16 single-sequence generation, allowing differences only at near-tied tokens (see [DESIGN.md](DESIGN.md#how-correctness-is-checked)).
