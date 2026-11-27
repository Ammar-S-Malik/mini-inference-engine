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

## Three KV caches

Generating a token needs the keys and values of every earlier token. Recomputing them each step is the main cost of naive generation, so they are cached.

| Cache | How it works | Used by |
|---|---|---|
| `KVCache` | Grows with `torch.cat` each step | Single-sequence reference loop |
| `StaticKVCache` | One preallocated buffer per layer, written in place, one shared length | Left-padded batched reference loop |
| `SlotKVCache` | Preallocated buffers with an independent length per slot | The engine (static and continuous batching) |

## Batching with padding (`generate_batched`)

For a batch of prompts with different lengths, prompts are left-padded to one length. An attention mask marks padding, and position ids count only real tokens, so a padded prompt behaves exactly like the same prompt alone. Each padding position is allowed to attend to itself so no row of the mask is fully masked (an all-masked row produces NaNs). This eager loop is kept as a reference; the engine uses the slot cache instead.

## The engine (`engine.py`)

The engine owns a fixed pool of slots. Each loop iteration does three things:

1. **Admit.** Take every waiting request that has arrived and fits in a free slot, and prefill all of them in **one** forward pass (`GPT2.prefill_slots`). Prompts are right-padded, so every real token keeps its natural position and no position-id tricks are needed. Keys and values are written straight into each request's slot, with no temporary cache and no copy. Only the last real token of each prompt goes through the LM head.
2. **Decode.** Run one forward pass for all slots at once (`GPT2.decode_slots`). Each slot writes its new key and value at its own position and attends over its own prefix, using a mask built from the per-slot lengths.
3. **Retire.** Record the new tokens. When a request reaches its length, free its slot.

Two scheduling policies share this loop and all of its kernels:

- `policy="continuous"` refills a free slot on the next iteration.
- `policy="static"` admits a new group only when **every** slot is free, so each group lasts as long as its longest request.

Because only the admission rule differs, comparing the two measures scheduling alone. Cache buffers are zero-initialised because masked positions must hold finite values (0 times NaN is NaN).

Requests are validated up front: an empty prompt, `max_new_tokens < 1`, a request longer than `max_len`, or a `max_len` beyond the model's 1024-token context raises `ValueError` instead of failing later inside a CUDA kernel.

The engine records, for every request, when its first token and its last token were produced. `latency_stats` turns these into TTFT (time to first token), TPOT (time per output token) and end-to-end latency, all measured from the request's arrival.

## CUDA graphs

At batch 1, GPT-2 small is limited by kernel-launch overhead, not by GPU compute: a decode step launches a few hundred small kernels. The engine captures the whole decode step (forward pass, argmax, KV write, length update) in a CUDA graph and replays it with one launch.

A graph has fixed shapes, but the number of keys to attend over grows every step. The engine therefore captures one graph per **bucket** of attention length (64 positions by default) and picks the smallest bucket that covers the longest active sequence. Positions past a slot's length are masked, so the extra work per step is at most 63 masked keys. All of the step's indices (slot lengths, write positions) live on the GPU, so nothing in the captured step touches the CPU. The graphs are captured once, when the `Engine` is created.

## How correctness is checked

Every optimization has a test that compares its output with a simpler reference: the model against HuggingFace, the cached loop against the naive loop, left-padded batching against one-at-a-time generation, and the engine (both policies, eager and CUDA graphs) against one-at-a-time generation. Each `verify*.py` script runs in fp32 and `--fp16`.

In fp32 every output must match token for token. In fp16, two candidate tokens can be within one rounding step of each other (0.0625 at a logit of about 100), and a different but correct kernel (for example a padded batched prefill instead of a single-prompt flash kernel) can flip the greedy choice. `verify_engine.py --fp16` therefore accepts a mismatch only when, at the first differing token, the reference model itself rates the two tokens within 0.125 of each other. Any other divergence fails.

`tests/test_engine.py` runs the same comparisons on a tiny random-weight model in a few seconds, on CPU and (if present) GPU, plus the edge cases above. GitHub Actions runs it on CPU on every push.

## Known limitations and next steps

- Prefill pauses decoding while it runs. Production engines chunk it and interleave it with decode steps.
- Every slot's buffer is sized for the longest possible request. A paged cache would allocate memory in small blocks instead.
- The scheduler loop is Python and syncs with the GPU once per step to read the new tokens.
- Speculative decoding (draft with a small model, verify with GPT-2) would cut single-request latency.
