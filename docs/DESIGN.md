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

The engine owns a fixed pool of slots. Each loop iteration does three things:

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

**How this differs from vLLM.** vLLM and Sarathi run the decode tokens and the prefill chunks in **one** forward pass, using variable-length FlashAttention kernels, so a chunk shares the weight loads of the decode step ("piggybacking"). Here a chunk is a separate eager pass between graphed decode steps, which keeps the decode CUDA graphs but costs a full pass of launch overhead per chunk. [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) also keeps prefill and decode in separate steps, and only chunks the first prompt of a batch.

**When it pays off.** A pass costs a fixed overhead (Python and a few hundred kernel launches, about 4 ms here) plus the real compute per token. Chunking trades more passes for shorter ones, so it helps only when a long prompt's compute is much larger than that fixed overhead. For GPT-2 small in fp16 on this GPU, a 700-token prefill costs about 6 ms, barely more than the overhead, so chunking cannot shorten stalls and only adds passes (see [BENCHMARKS.md](BENCHMARKS.md#5-chunked-prefill-benchmark_chunkedpy)). The technique is built for larger models and longer prompts, where a prefill takes hundreds of milliseconds.

## Paged KV cache

The slot cache reserves `max_len` positions for every slot. With a mixed workload most of that is never written: a request with a 10-token prompt and 32 new tokens uses 41 of 320 positions. Memory, not compute, then caps how many requests run at once.

`PagedKVCache` follows [PagedAttention](https://arxiv.org/abs/2309.06180) (vLLM): keys and values live in one pool of fixed-size blocks (16 positions, vLLM's default), and a per-slot **block table** maps the slot's logical block *j* to a physical block in the pool. A request takes only the blocks it needs, so the same memory serves more concurrent requests.

- **Allocation.** The engine owns a free list of block ids. Admission is FIFO: the request at the head of the queue is admitted only when a slot **and** its blocks are free. A request reserves `ceil((prompt + max_new_tokens - 1) / 16)` blocks up front, and returns them when it finishes. vLLM and nano-vllm instead allocate one block at a time as a sequence grows, and **preempt** a request (free its blocks and recompute it later) when the pool runs dry; they must, because a request can stop early at an end-of-sequence token, so its final length is unknown. This engine always generates exactly `max_new_tokens`, so the up-front reservation is exact: it wastes nothing beyond the last partial block and never needs preemption.
- **Null block.** Block 0 is reserved and never allocated. Unused table entries point to it, so every gather stays in bounds, and writes that do not matter (idle slots in the graphed decode step, padding in a prefill chunk) land there. Positions read from it are always masked.
- **Layout and attention.** The pool is `(blocks, 16, heads, head_dim)` per layer, so gathering a slot's blocks reshapes to `(positions, heads, head_dim)` without a further copy. Attention gathers each slot's blocks into a contiguous tensor and calls SDPA. This is simple and works inside CUDA graphs (the block table is a GPU tensor read by the captured step), but it copies the keys and values each step. Production engines avoid the copy with kernels that read through the block table directly (vLLM's PagedAttention kernel, FlashAttention's `block_table` argument, [FlexAttention](https://pytorch.org/blog/flexattention-for-inference/)); that is the next step (see the roadmap).

## CUDA graphs

At batch 1, GPT-2 small is limited by kernel-launch overhead, not by GPU compute: a decode step launches a few hundred small kernels. The engine captures the whole decode step (forward pass, argmax, KV write, length update) in a CUDA graph and replays it with one launch.

A graph has fixed shapes, but the number of keys to attend over grows every step. The engine therefore captures one graph per **bucket** of attention length (64 positions by default) and picks the smallest bucket that covers the longest active sequence. Positions past a slot's length are masked, so the extra work per step is at most 63 masked keys. All of the step's indices (slot lengths, write positions) live on the GPU, so nothing in the captured step touches the CPU. The graphs are captured once, when the `Engine` is created.

## How correctness is checked

Every optimization has a test that compares its output with a simpler reference: the model against HuggingFace, the cached loop against the naive loop, left-padded batching against one-at-a-time generation, and the engine (both policies, chunked prefill, the paged cache and both together, each eager and with CUDA graphs) against one-at-a-time generation. The unit tests push the edge cases further: one-token prefill chunks, one-position blocks, and a block pool so small that requests queue for memory. Each `verify*.py` script runs in fp32 and `--fp16`.

In fp32 every output must match token for token. In fp16, two candidate tokens can be within one rounding step of each other (0.0625 at a logit of about 100), and a different but correct kernel (for example a padded batched prefill instead of a single-prompt flash kernel) can flip the greedy choice. `verify_engine.py --fp16` therefore accepts a mismatch only when, at the first differing token, the reference model itself rates the two tokens within 0.125 of each other. Any other divergence fails.

`tests/test_engine.py` runs the same comparisons on a tiny random-weight model in a few seconds, on CPU and (if present) GPU, plus the edge cases above. GitHub Actions runs it on CPU on every push.

## Known limitations and next steps

- Prefill chunks run as separate eager passes. Running them in the same forward pass as the decode tokens (as vLLM and Sarathi-Serve do), or capturing chunk passes in CUDA graphs, would make chunking pay off at this model size.
- Paged attention gathers each slot's blocks into a contiguous tensor every step. A kernel that reads through the block table (Triton, or FlexAttention) would remove that copy.
- No prefix caching: identical prompt prefixes are not shared between requests. Paged blocks make this possible (vLLM and nano-vllm hash full blocks to find shared prefixes).
- The scheduler loop is Python and syncs with the GPU once per step to read the new tokens.
- Speculative decoding (draft with a small model, verify with GPT-2) would cut single-request latency.
