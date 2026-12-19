# Design

MiniInfer is a small LLM inference engine for GPT-2 (124M). This page explains how the pieces fit together.

## The model (`model.py`)

The forward pass is written in plain PyTorch ops (embeddings, layer norm, attention, MLP) and loads the pretrained HuggingFace weights, so its output can be compared to the reference directly. Attention uses `scaled_dot_product_attention` (SDPA).

The forward pass builds an explicit attention mask only when it needs one. An explicit mask rules out SDPA's fastest (flash) kernel, and building it costs several small kernel launches per step:

| Situation | Masking |
|---|---|
| One new token, no padding (single-sequence decode) | none: the token may see every cached key |
| A whole prompt, no padding | SDPA's built-in `is_causal` |
| Padding, or several new tokens on top of a cache | explicit boolean mask (causal + padding) |

## Four KV caches

Generating a token needs the keys and values of every earlier token. Recomputing them each step is the main cost of naive generation, so they are cached.

| Cache | How it works | Used by |
|---|---|---|
| `KVCache` | Grows with `torch.cat` each step | Single-sequence reference loop |
| `StaticKVCache` | One preallocated buffer per layer, written in place, one shared length | Left-padded batched reference loop |
| `SlotKVCache` | Preallocated `max_len` buffer per slot, independent length per slot | The engine (default) |
| `PagedKVCache` | Shared pool of 16-position blocks, a block table per slot | The engine with `kv_blocks=` |

## Batching with padding (`generate_batched`)

For a batch of prompts with different lengths, prompts are left-padded to one length. An attention mask marks padding, and position ids count only real tokens, so a padded prompt behaves exactly like the same prompt alone. Each padding position is allowed to attend to itself so no row of the mask is fully masked (an all-masked row produces NaNs). This eager loop is kept as a reference; the engine uses the slot cache instead.

## The engine (`engine.py`)

The engine owns a fixed pool of slots. In its separate-pass form (`fused=False`, and the fallback without Triton), each loop iteration does three things. The default fused form merges steps 1 and 2 into one pass; see [Fused steps](#fused-steps-and-the-triton-attention-kernel).

1. **Admit and prefill.** Take every waiting request that has arrived and fits in a free slot (and, with the paged cache, has enough free blocks), and prefill all of them in **one** forward pass (`GPT2.prefill_slots`). With chunked prefill only part of each prompt may be prefilled per step; see below. Prompts are right-padded, so every real token keeps its natural position and no position-id tricks are needed. Keys and values are written straight into each request's slot, with no temporary cache and no copy. Only the last real token of each prompt goes through the LM head.
2. **Decode.** Run one forward pass for all slots at once (`GPT2.decode_slots`). Each slot writes its new key and value at its own position and attends over its own prefix, using a mask built from the per-slot lengths.
3. **Retire.** Record the new tokens. When a request reaches its length, free its slot.

Two scheduling policies share this loop and all of its kernels:

- `policy="continuous"` refills a free slot on the next iteration.
- `policy="static"` admits a new group only when **every** slot is free, so each group lasts as long as its longest request.

Because only the admission rule differs, comparing the two measures scheduling alone. Cache buffers are zero-initialised because masked positions must hold finite values (0 times NaN is NaN).

Requests are validated up front: an empty prompt, `max_new_tokens < 1`, a request longer than `max_len`, or a `max_len` beyond the model's 1024-token context raises `ValueError` instead of failing later inside a CUDA kernel.

The engine records, for every request, when its first token and its last token were produced. `latency_stats` turns these into TTFT (time to first token), TPOT (time per output token) and end-to-end latency, all measured from the request's arrival.

## Chunked prefill

Without chunking, every admitted prompt is prefilled in one pass, and every running request waits for that pass before its next token. A long prompt therefore shows up as a long gap between two tokens of everyone else.

With `max_batched_tokens=B` the engine works like the token-budget schedulers of [Sarathi-Serve](https://arxiv.org/abs/2403.02310) and vLLM V1: each step, every running request gets its one decode token first, and prompt chunks fill the remaining `B - running` tokens, oldest prompt first. A prompt that does not fit is continued in the next step. `B` must exceed `max_slots`, so prefill always makes progress.

A chunk that is not a prompt's first one attends to the earlier chunks already in the cache. `prefill_slots(..., starts, kv_len)` handles this: row *i* writes its keys at positions `starts[i] ..` and each query at absolute position *p* sees keys `0..p`. Right padding past the end of the cache is clamped onto its last position; no real token of the chunk is ever there, because every request leaves room for at least one generated token. Requests still being prefilled sit in their slot with `act = 0`, so the decode graph's writes for them land at their current length, where the next chunk overwrites them.

**Separate passes (the default).** By default a chunk is a separate eager pass between graphed decode steps, which keeps the decode CUDA graphs but costs a full pass of launch overhead per chunk. [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) also keeps prefill and decode in separate steps, and only chunks the first prompt of a batch. A pass costs a fixed overhead (Python and a few hundred kernel launches, about 4 ms here) plus the real compute per token, so this helps only when a long prompt's compute is much larger than that overhead. For GPT-2 small in fp16 a 700-token prefill costs about 6 ms, so separate chunk passes cannot shorten stalls and only add passes (see [BENCHMARKS.md](BENCHMARKS.md#5-chunked-prefill-benchmark_chunkedpy)).

**Fused passes (the default on CUDA with Triton).** vLLM and Sarathi instead run the decode tokens and the prefill chunks in **one** forward pass, so a chunk shares the weight loads and the launch overhead of the decode step ("piggybacking"). The engine does this too in fused mode; see [Fused steps](#fused-steps-and-the-triton-attention-kernel).

## Paged KV cache

The slot cache reserves `max_len` positions for every slot. With a mixed workload most of that is never written: a request with a 10-token prompt and 32 new tokens uses 41 of 320 positions. Memory, not compute, then caps how many requests run at once.

`PagedKVCache` follows [PagedAttention](https://arxiv.org/abs/2309.06180) (vLLM): keys and values live in one pool of fixed-size blocks (16 positions, vLLM's default), and a per-slot **block table** maps the slot's logical block *j* to a physical block in the pool. A request takes only the blocks it needs, so the same memory serves more concurrent requests.

- **Allocation.** The engine owns a free list of block ids. Admission is FIFO: the request at the head of the queue is admitted only when a slot **and** its blocks are free. A request reserves `ceil((prompt + max_new_tokens - 1) / 16)` blocks up front, and returns them when it finishes. vLLM and nano-vllm instead allocate one block at a time as a sequence grows, and **preempt** a request (free its blocks and recompute it later) when the pool runs dry; they must, because a request can stop early at an end-of-sequence token, so its final length is unknown. This engine always generates exactly `max_new_tokens`, so the up-front reservation is exact: it wastes nothing beyond the last partial block and never needs preemption.
- **Null block.** Block 0 is reserved and never allocated. Unused table entries point to it, so every gather stays in bounds, and writes that do not matter (idle slots in the graphed decode step, padding in a prefill chunk) land there. Positions read from it are always masked.
- **Layout and attention.** The pool is `(blocks, 16, heads, head_dim)` per layer, so gathering a slot's blocks reshapes to `(positions, heads, head_dim)` without a further copy. In the separate-pass engine (`fused=False`, or no Triton), attention gathers each slot's blocks into a contiguous tensor and calls SDPA. This is simple and works inside CUDA graphs (the block table is a GPU tensor read by the captured step), but it copies the keys and values each step: 3.2 ms per step at 64 slots of 256 positions, close to this GPU's memory bandwidth. Production engines avoid the copy with kernels that read through the block table directly (vLLM's PagedAttention kernel, FlashAttention's `block_table` argument, [FlexAttention](https://pytorch.org/blog/flexattention-for-inference/)). In fused mode this engine does too, with its own Triton kernel (next section).
- **Padding row.** The block table has one extra all-null row; padding tokens of a fused pass write through it into the null block.

## Fused steps and the Triton attention kernel

On CUDA with Triton installed, every engine step is **one** forward pass over a flat batch of tokens: one token for each decoding request, followed by that step's prompt chunks (or whole prompts without a budget). This is the batch layout of vLLM V1. It is the default (`fused=None`); `fused=False` selects the separate-pass engine described above, which is also what runs without Triton. `GPT2.forward_flat` runs the pass: linear layers, layer norms and the MLP see a plain `(tokens, 768)` matrix, so mixing decodes and prompt tokens costs nothing there; only attention must know which tokens belong together. Only the last token of each sequence goes through the LM head.

**Attention kernel (`paged_attention.py`).** Attention over a flat batch is variable-length: each token attends to its own sequence's cached keys up to its own position. The Triton kernel follows the design of vLLM's unified Triton attention kernel ([vLLM blog](https://vllm.ai/blog/vllm-triton-backend-deep-dive), [PyTorch blog](https://pytorch.org/blog/enabling-vllm-v1-on-amd-gpus-with-triton/)):

- **Grid.** One program per (query block, head). A query block is up to 16 consecutive tokens of **one** sequence: a decode is one block with one row, a 256-token chunk is 16 blocks. The engine builds the block list on the CPU (vLLM finds each block's sequence with a binary search on the GPU instead).
- **Keys straight from the cache.** The program walks its sequence's keys 32 at a time. For each key position it looks up the physical block in the block table and loads keys and values from there, so nothing is gathered into a temporary copy. Scores use an online softmax (FlashAttention style: running max and sum in fp32), so the kernel never materializes the score matrix.
- **Causal masking.** Each query row carries its absolute position *p* and sees keys `0..p`. This one rule covers decodes, first chunks and later chunks (which see earlier chunks already in the cache). The loop stops at the block's largest position.
- **One kernel for both caches.** The slot cache is described as one block of `max_len` positions per slot (`block_table[slot, 0] = slot`), with its own strides, so the same kernel reads either cache.
- **fp32.** For fp32 models the kernel's matrix products use exact fp32 (`input_precision="ieee"`); Triton otherwise defaults to TF32, which would change outputs.

`flat_attention_torch` computes the same thing with one SDPA call per sequence; it is the CPU path and the reference the kernel is tested against.

**CUDA graphs for fused passes.** Graph shapes are fixed, so passes are captured per **token bucket**: powers of two up to 256 tokens, then every 128 up to the step budget (1024 without one). A step is padded up to the smallest bucket that fits. Buckets, and the number of query blocks and logit rows each one carries, depend only on the step's tokens, never on `max_slots`: a step with 24 running requests costs the same whether the engine has 32 slots or 64. (An earlier version started the buckets at the slot count and gave every bucket one logit row per slot; 24 decodes in a 64-slot engine then cost 1.55 ms instead of 1.38 ms in fp16, which made extra slots slower.) Padding tokens write into a harmless place (the null block, or position `max_len - 1` of the slot cache, which no request reads), their query blocks have length 0 so the kernel skips them, and their logits go to a spare row. Because the kernel reads every length from GPU memory, the attention length needs no buckets of its own. Every step, prefill included, is a single graph replay: one host-to-device copy of the step's small index vector, one launch, one sync to read the tokens.

**What it buys** (one step, GPT-2 small, RTX 5060, 256 cached positions per request):

| Step | fp16 | fp32 |
|---|---|---|
| 16 decodes, graphed SDPA step (default engine) | 1.73 ms | 4.73 ms |
| 16 decodes, fused step | 1.39 ms | 4.01 ms |
| 64 decodes, paged cache, gather + SDPA | 6.43 ms | 17.13 ms |
| 64 decodes, paged cache, fused step (Triton kernel) | 2.82 ms | 8.64 ms |
| 16 decodes + a 256-token chunk, separate passes | 1.73 + 4.61 ms | 4.73 + 7.96 ms |
| 16 decodes + a 256-token chunk, one fused step | 2.98 ms | 11.18 ms |

With the kernel, the paged cache costs nothing over the contiguous one (2.82 vs 2.77 ms at 64 slots in fp16), and a 256-token chunk adds about 1.6 ms to a decode step instead of a 4.6 ms pass of its own. End-to-end results are in [BENCHMARKS.md](BENCHMARKS.md).

## CUDA graphs

At batch 1, GPT-2 small is limited by kernel-launch overhead, not by GPU compute: a decode step launches a few hundred small kernels. The engine captures the whole decode step (forward pass, argmax, KV write, length update) in a CUDA graph and replays it with one launch.

A graph has fixed shapes, but the number of keys to attend over grows every step. The engine therefore captures one graph per **bucket** of attention length (64 positions by default) and picks the smallest bucket that covers the longest active sequence. Positions past a slot's length are masked, so the extra work per step is at most 63 masked keys. All of the step's indices (slot lengths, write positions) live on the GPU, so nothing in the captured step touches the CPU. The graphs are captured once, when the `Engine` is created.

## How correctness is checked

Every optimization has a test that compares its output with a simpler reference: the model against HuggingFace, the cached loop against the naive loop, left-padded batching against one-at-a-time generation, and the engine (both policies, chunked prefill, the paged cache and both together, fused steps on both caches, each eager and with CUDA graphs) against one-at-a-time generation. The Triton kernel is also compared directly with the PyTorch reference on both caches, in fp32 and fp16, with scattered blocks and a padding query block. The unit tests push the edge cases further: one-token prefill chunks, one-position blocks, and a block pool so small that requests queue for memory. Each `verify*.py` script runs in fp32 and `--fp16`.

In fp32 every output must match token for token. In fp16, two candidate tokens can be within one rounding step of each other (0.0625 at a logit of about 100), and a different but correct kernel (for example a padded batched prefill instead of a single-prompt flash kernel) can flip the greedy choice. `verify_engine.py --fp16` therefore accepts a mismatch only when, at the first differing token, the reference model itself rates the two tokens within 0.125 of each other. Any other divergence fails. The fused modes hit two or three such ties on the verify prompts where the other modes hit one, because the Triton kernel rounds differently from SDPA (it multiplies the fp16 probabilities by the values, as FlashAttention does); in fp32 every mode matches exactly.

`tests/test_engine.py` runs the same comparisons on a tiny random-weight model in a few seconds, on CPU and (if present) GPU, plus the edge cases above. GitHub Actions runs it on CPU on every push.

## Known limitations and next steps

- Fused passes are padded up to a token bucket, so a step just past a bucket wastes up to 128 tokens of compute (or doubles a small step). vLLM pads the same way for its graphs; finer buckets trade capture time and memory for less padding.
- The Triton kernel uses one query block per 16 tokens of one sequence, so a decode uses 1 of 16 rows of each matrix product. It is memory-bound either way at this size, but a split-KV (flash-decoding) variant would help long contexts at small batch, as vLLM's 3D kernel does.
- Fused mode needs Triton on CUDA (on Windows, the `triton-windows` package); without it the engine defaults to separate passes. `fused=True` without Triton falls back to the PyTorch reference attention, which cannot be graphed.
- No prefix caching: identical prompt prefixes are not shared between requests. Paged blocks make this possible (vLLM and nano-vllm hash full blocks to find shared prefixes).
- The scheduler loop is Python and syncs with the GPU once per step to read the new tokens.
- Speculative decoding (draft with a small model, verify with GPT-2) would cut single-request latency.
