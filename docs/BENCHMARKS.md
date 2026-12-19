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

Tokens per second, batch 1. "KV cache" is the eager reference loop (`generate_cached`). "+ CUDA graphs" is the engine with one slot (fused steps, the default).

**fp32**

| new tokens | naive | KV cache | + CUDA graphs | HF generate | HF loop | graphs vs HF loop |
|---|---|---|---|---|---|---|
| 32 | 233 | 254 | 626 | 132 | 161 | 3.89x |
| 64 | 258 | 296 | 622 | 146 | 163 | 3.82x |
| 128 | 197 | 286 | 609 | 135 | 142 | 4.28x |
| 256 | 146 | 290 | 585 | 145 | 159 | 3.68x |
| 512 | 95 | 294 | 548 | 143 | 162 | 3.37x |

**fp16**

| new tokens | naive | KV cache | + CUDA graphs | HF generate | HF loop | graphs vs HF loop |
|---|---|---|---|---|---|---|
| 32 | 323 | 308 | 972 | 154 | 168 | 5.77x |
| 64 | 290 | 254 | 950 | 147 | 167 | 5.70x |
| 128 | 321 | 284 | 959 | 151 | 163 | 5.89x |
| 256 | 313 | 276 | 936 | 145 | 159 | 5.87x |
| 512 | 268 | 278 | 901 | 145 | 164 | 5.51x |

Without a cache, throughput falls as the sequence grows because every step recomputes the whole sequence. With the cache it stays flat. At batch 1 the eager loops are limited by kernel-launch overhead, not GPU compute, which is why fp16 does not help the eager KV-cache loop at all. CUDA graphs replace a few hundred launches per token with one, and only then does fp16's cheaper math show up (about 950 tokens/s, 1.05 ms per token). The separate-pass engine reached 740 tokens/s here. I have not profiled the difference at batch 1; the likely cause is fewer kernels per layer (one attention kernel instead of building a mask and calling SDPA over a 64-position bucket).

![batch 1, fp16](../benchmark_vs_hf_fp16.png)

## 2. Aggregate throughput vs batch size (`benchmark_batch.py`)

Total tokens per second across the batch, 128 new tokens per sequence. "Eager" and "graphs" are the same engine (static policy, fused steps) with CUDA graphs off and on.

**fp32**

| batch | MiniInfer eager | MiniInfer graphs | HF generate | HF loop | graphs vs HF loop | vs batch 1 |
|---|---|---|---|---|---|---|
| 1 | 217 | 612 | 153 | 161 | 3.80x | 1.0x |
| 2 | 446 | 1154 | 260 | 291 | 3.97x | 1.9x |
| 4 | 918 | 2196 | 525 | 581 | 3.78x | 3.6x |
| 8 | 1843 | 3889 | 1064 | 1138 | 3.42x | 6.4x |
| 16 | 3763 | 4997 | 2039 | 2177 | 2.30x | 8.2x |
| 32 | 5813 | 8578 | 3913 | 4106 | 2.09x | 14.0x |
| 64 | 10228 | 11352 | 6357 | 6865 | 1.65x | 18.5x |

**fp16**

| batch | MiniInfer eager | MiniInfer graphs | HF generate | HF loop | graphs vs HF loop | vs batch 1 |
|---|---|---|---|---|---|---|
| 1 | 229 | 958 | 146 | 166 | 5.76x | 1.0x |
| 2 | 428 | 2011 | 241 | 276 | 7.28x | 2.1x |
| 4 | 899 | 4112 | 464 | 508 | 8.09x | 4.3x |
| 8 | 1820 | 7947 | 987 | 1073 | 7.41x | 8.3x |
| 16 | 3530 | 14499 | 2056 | 2258 | 6.42x | 15.1x |
| 32 | 6887 | 23741 | 3968 | 4351 | 5.46x | 24.8x |
| 64 | 13793 | 36765 | 8087 | 9186 | 4.00x | 38.4x |

CUDA graphs matter most where launch overhead dominates: at small batches, and in fp16, where each kernel is cheaper. In fp32 at batch 64 the GPU is mostly busy with real math, and graphs add only 11% over eager. The gap to HuggingFace narrows as the batch grows for the same reason: both implementations approach the same matmul cost. With fused steps the engine pulls further ahead than the separate-pass engine did (batch 64: 36,765 vs 23,692 tokens/s in fp16, 11,352 vs 8,633 in fp32).

![fp16 aggregate throughput vs batch size](../benchmark_batch_fp16.png)
![fp32 aggregate throughput vs batch size](../benchmark_batch_fp32.png)

## 3. Continuous vs static batching (`benchmark_engine.py`, part 1)

Workload: 64 requests with output lengths drawn from nine values between 16 and 256 tokens (mean 109), all waiting at time 0. Throughput counts only useful tokens (what each request asked for). Static batching runs requests in fixed groups in arrival order, and each group lasts as long as its longest request. **MiniInfer static and continuous are the same engine, kernels and CUDA graphs (fused steps); only the admission rule differs**, so the "vs static" column isolates the gain from scheduling.

**fp32**

| slots | HF static | MiniInfer static | MiniInfer continuous | vs static | vs HF |
|---|---|---|---|---|---|
| 4 | 257 | 1127 | 1921 | 1.71x | 7.49x |
| 8 | 466 | 1851 | 3175 | 1.72x | 6.82x |
| 16 | 855 | 2928 | 4018 | 1.37x | 4.70x |
| 32 | 1479 | 4457 | 5768 | 1.29x | 3.90x |

**fp16**

| slots | HF static | MiniInfer static | MiniInfer continuous | vs static | vs HF |
|---|---|---|---|---|---|
| 4 | 236 | 1946 | 3723 | 1.91x | 15.80x |
| 8 | 412 | 3443 | 6652 | 1.93x | 16.15x |
| 16 | 787 | 6618 | 10989 | 1.66x | 13.96x |
| 32 | 1588 | 11873 | 15392 | 1.30x | 9.69x |

**Larger workload at 32 slots** (256 requests): static 4428 vs continuous 6998 tokens/s in fp32 (**1.58x**), static 11268 vs continuous 19577 in fp16 (**1.74x**). The smaller gain at 32 slots with 64 requests is mostly an artifact of the short run: with only two groups, the final stretch with few requests left is a large share of the time. With more requests, the steady-state gain shows.

Continuous batching gains more with fused steps than it did with separate passes (fp16: 1.30 to 1.93x, was 1.18 to 1.66x). The likely reason: with separate passes every admission paid for its own eager prefill pass, and continuous batching admits far more often than static; in a fused step a new prompt rides along with the decodes.

The "vs HF" column mixes two effects (a faster implementation and a better scheduler), so read it as end-to-end, not as a scheduling result.

![Continuous vs static batching, fp16](../benchmark_engine_fp16.png)
![Continuous vs static batching, fp32](../benchmark_engine_fp32.png)

## 4. Latency under load (`benchmark_engine.py`, part 2)

16 slots, 128 requests from the same length mix, arriving as a Poisson process at 50% and 80% of the engine's measured capacity. Times in milliseconds, measured from each request's **arrival**. TTFT = time to first token; TPOT = time per output token after the first.

**fp32** (capacity about 41 requests/s)

| load | policy | TTFT p50 | TTFT p99 | TPOT p50 | e2e p50 | e2e p99 | tokens/s |
|---|---|---|---|---|---|---|---|
| 50% | static | 169 | 516 | 2.0 | 382 | 1040 | 1746 |
| 50% | continuous | 4 | 6 | 2.1 | 146 | 671 | 1802 |
| 80% | static | 338 | 833 | 2.8 | 560 | 1198 | 2525 |
| 80% | continuous | 4 | 33 | 2.9 | 201 | 855 | 2772 |

**fp16** (capacity about 114 requests/s)

| load | policy | TTFT p50 | TTFT p99 | TPOT p50 | e2e p50 | e2e p99 | tokens/s |
|---|---|---|---|---|---|---|---|
| 50% | static | 108 | 283 | 1.0 | 231 | 468 | 4549 |
| 50% | continuous | 2 | 2 | 1.0 | 70 | 275 | 4844 |
| 80% | static | 259 | 617 | 1.0 | 391 | 659 | 5735 |
| 80% | continuous | 2 | 6 | 1.1 | 73 | 290 | 7310 |

Under arrivals, latency is where continuous batching really wins. A new request starts within one step instead of waiting for the whole current group to finish: median TTFT drops from hundreds of milliseconds to 2 to 4 ms, and median end-to-end latency falls by 2.6 to 5.4x. With separate passes, continuous batching paid for this with 30 to 50% higher TPOT, because every admission paused decoding for an eager prefill pass. With fused steps that cost is gone: TPOT is within 0.1 ms of static batching (the table's rounding). (Capacity rose from the separate-pass engine's 24 and 57 requests/s to 41 and 114, so the 50% and 80% loads here are higher absolute rates than before.)

## 5. Chunked prefill and fused steps (`benchmark_chunked.py`)

16 slots, 160 requests arriving as a Poisson process at 50% and 80% of capacity. One request in four has a **700-token prompt**, the rest have short prompts; outputs are 64 to 192 tokens. The budget is `max_batched_tokens`: per step, decodes first, then prompt chunks fill the rest ("none" = whole prompts). Each budget runs in two modes:

- **separate**: the default engine. Chunks (or whole prompts) run as their own eager pass between CUDA-graphed decode steps.
- **fused**: `fused=True`. Decodes and chunks share **one** pass per step, captured in CUDA graphs per token bucket, with the Triton attention kernel ([DESIGN.md](DESIGN.md#fused-steps-and-the-triton-attention-kernel)).

These runs predate two later changes to fused mode (graph sizes no longer depend on `max_slots`, and fused became the default); with 16 slots and these budgets the first changes little, and the fused rows here set `fused=True` explicitly. **ITL** (inter-token latency) is every gap between two consecutive tokens of a request; its p99 and max show the stalls a long prefill causes, which TPOT (a per-request average) hides. Times in ms; each row is the median of 3 runs by ITL p99.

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

The 256-request mixed workload of section 3 (outputs 16 to 256 tokens), all waiting at t=0, `max_len` 320. A request writes 108 KV positions on average, but a contiguous slot reserves 320. Within each block of rows, **every configuration has the same KV memory**: *N* contiguous slots, or the same number of positions as 16-position blocks. "Peak running" is the most requests in flight at once. Throughput counts useful tokens; best of 2 runs. "vs base" compares with the separate-pass contiguous cache, the engine's default before fused steps.

- **separate**: graphed decode steps; the paged cache gathers each slot's blocks into a contiguous copy, then calls SDPA.
- **fused**: fused steps (now the default); the Triton kernel reads keys and values through the block table, with no copy.

| KV budget (positions) | mode | cache | slots | peak running | fp32 tok/s | vs base | fp16 tok/s | vs base |
|---|---|---|---|---|---|---|---|---|
| 1280 | separate | contiguous | 4 | 4 | 1667 | 1.00x | 2920 | 1.00x |
| 1280 | separate | paged | 4 | 4 | 1479 | 0.89x | 2567 | 0.88x |
| 1280 | separate | paged | 8 | 8 | 1728 | 1.04x | 3337 | 1.14x |
| 1280 | separate | paged | 16 | 13 | 1162 | 0.70x | 2868 | 0.98x |
| 1280 | fused | contiguous | 4 | 4 | 2008 | 1.20x | 3928 | 1.35x |
| 1280 | fused | paged | 4 | 4 | 1951 | 1.17x | 3781 | 1.29x |
| 1280 | fused | paged | 8 | 8 | 2735 | 1.64x | 5688 | 1.95x |
| 1280 | fused | paged | 16 | 13 | 2673 | 1.60x | 5829 | 2.00x |
| 2560 | separate | contiguous | 8 | 8 | 2431 | 1.00x | 4553 | 1.00x |
| 2560 | separate | paged | 8 | 8 | 2063 | 0.85x | 3809 | 0.84x |
| 2560 | separate | paged | 16 | 16 | 2071 | 0.85x | 4714 | 1.04x |
| 2560 | separate | paged | 32 | 25 | 1474 | 0.61x | 3577 | 0.79x |
| 2560 | fused | contiguous | 8 | 8 | 3452 | 1.42x | 7346 | 1.61x |
| 2560 | fused | paged | 8 | 8 | 3356 | 1.38x | 7033 | 1.54x |
| 2560 | fused | paged | 16 | 16 | 3802 | 1.56x | 10809 | 2.37x |
| 2560 | fused | paged | 32 | 25 | 3817 | 1.57x | 10750 | 2.36x |
| 5120 | separate | contiguous | 16 | 16 | 2774 | 1.00x | 6266 | 1.00x |
| 5120 | separate | paged | 16 | 16 | 2287 | 0.82x | 4924 | 0.79x |
| 5120 | separate | paged | 32 | 32 | 2527 | 0.91x | 5883 | 0.94x |
| 5120 | separate | paged | 64 | 45 | 1563 | 0.56x | 4088 | 0.65x |
| 5120 | fused | contiguous | 16 | 16 | 4431 | 1.60x | 12912 | 2.06x |
| 5120 | fused | paged | 16 | 16 | 4350 | 1.57x | 12368 | 1.97x |
| 5120 | fused | paged | 32 | 32 | 6272 | 2.26x | 17019 | 2.72x |
| 5120 | fused | paged | 64 | 45 | 6225 | 2.24x | 16914 | 2.70x |

**Capacity.** In the same memory the paged cache runs up to 2.8x more requests at once (45 instead of 16), because each request holds only its own positions.

**Separate passes: the gather eats the gain.** With the same slots, paging costs 11 to 21%: attention copies each slot's blocks every step (3.2 ms per step for 64 slots at 256 positions, close to the GPU's memory bandwidth). Extra concurrency wins only at the tightest budget (up to 1.14x).

**Fused: paging is nearly free, so its capacity turns into throughput.** With the Triton kernel the paged cache runs within 2 to 4% of the contiguous one at the same slots (no copy; the remaining cost is the block-table lookup), so the extra requests it fits pay off: **2.72x** the separate-pass contiguous cache in fp16 and **2.26x** in fp32 at a 5120-position budget, and 1.1 to 1.5x over fused contiguous in the same memory. Part of the fused gain applies to the contiguous cache too (1.2 to 2.1x): ragged attention (each request reads only its own length; outputs here range from 16 to 256 tokens) and prompts riding in the decode step instead of eager prefill passes (section 5).

**Idle slots cost nothing.** With 4x the slots, requests wait for memory (peak 13, 25 or 45 running), so most extra slots sit idle. In fused mode they no longer cost anything: 4x the slots matches 2x within 3% in every block. An earlier version of the fused engine sized its CUDA graphs by the slot count (every graph had at least as many token rows, query blocks and logit rows as slots), which made 4x the slots up to 28% slower than 2x (at the 5120 budget: fp16 15,162 vs 16,728 tokens/s, fp32 4,760 vs 6,020). Graphs are now sized by the tokens in the step only. Extra slots do not add throughput here either, because memory, not slots, caps how many requests run: profiled at the 5120 budget, 32 and 64 slots run the same 1,120 steps with the same 24.8 tokens per step.

![Paged KV cache, fp16](../benchmark_paged_fp16.png)

## Caveats

- These numbers replace an earlier set measured on an older PyTorch with a different method: tokenization inside the static-batching timer, and no hand-written HF baseline. Old and new tables should not be compared directly.
- Speedups over "HF generate" include `generate()`'s wrapper overhead. Use the "HF loop" columns for implementation-to-implementation comparisons.
- "Best of N runs" reports the best case, not the median. Run-to-run noise on this desktop is a few percent.
- fp16 outputs are checked against fp16 single-sequence generation, allowing differences only at near-tied tokens (see [DESIGN.md](DESIGN.md#how-correctness-is-checked)).
