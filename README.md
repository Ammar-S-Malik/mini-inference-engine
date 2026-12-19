# MiniInfer

A small LLM inference engine, written from scratch in PyTorch. It runs GPT-2 (124M) with a hand-written forward pass and the serving optimizations that production systems like vLLM are built on: KV caching, batching, continuous batching, CUDA graphs, chunked prefill, a paged KV cache, and vLLM-style fused steps with a custom Triton attention kernel that reads straight from the paged cache. Every step is verified against HuggingFace and benchmarked against it fairly.

## Results

NVIDIA RTX 5060, PyTorch 2.15 (CUDA 13.4), triton-windows 3.9, greedy decoding, the engine's default fused steps. "HF loop" is a hand-written greedy loop over HuggingFace's own model and KV cache, the fair implementation-to-implementation baseline.

| | Result |
|---|---|
| Single request (batch 1) | **959 tokens/s** (fp16), 609 (fp32): **5.9x** / 4.3x HF loop |
| Batched decoding, batch 64 | **36,765 tokens/s** aggregate (fp16), 11,352 (fp32): **4.0x** / 1.65x HF loop |
| Continuous vs. static batching, same engine and kernels | **1.29x to 1.93x** useful throughput (1.58x to 1.74x on a 256-request run) |
| Time to first token under load, continuous vs. static | **2 to 4 ms** vs. 108 to 338 ms (median), at about the same time per token |
| Fused steps + chunked prefill, 700-token prompts under load | worst token-to-token stall **18.5 → 1.8 ms** (fp16) and **61 → 6.5 ms** (fp32); p99 time to first token 294 → 17 ms (fp16); throughput up 7 to 9% |
| Paged KV cache + Triton kernel, same memory | **2.8x** more concurrent requests and **2.72x** throughput (fp16; 2.26x fp32) vs. the separate-pass contiguous cache; paging itself costs 2 to 4% (11 to 21% with a block gather), and idle slots cost nothing |

![Continuous vs static batching](benchmark_engine_fp16.png)
![Aggregate throughput vs batch size (fp16)](benchmark_batch_fp16.png)

Full tables, methodology and caveats: [docs/BENCHMARKS.md](docs/BENCHMARKS.md). How it works: [docs/DESIGN.md](docs/DESIGN.md).

## Correctness

Each optimization is checked against a reference before it is benchmarked, in fp32 and fp16 (`--fp16`):

- `verify.py`: logits match HuggingFace GPT-2 (max difference ~6e-5 in fp32); greedy output matches HuggingFace token for token; the KV-cached loop equals the naive loop.
- `verify_batch.py`: left-padded batches give the same tokens as generating each prompt alone.
- `verify_engine.py`: the engine (continuous and static scheduling, chunked prefill, paged KV cache and both together, fused steps with the Triton kernel on both caches, each eager and with CUDA graphs; 8 requests through 3 slots) matches single-sequence output. In fp16, differences are allowed only where two tokens are within rounding error of each other.
- `tests/`: fast unit tests on a tiny random-weight model (CPU, a few seconds), including edge cases. They run on GitHub Actions on every push.

## Quick start (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install transformers matplotlib pytest
pip install triton-windows          # Triton on Windows, for fused steps (Linux: pip install triton)

python -m pytest -q tests
python verify.py
python verify_batch.py
python verify_engine.py
python benchmark_engine.py          # add --fp16 for half precision
python benchmark_chunked.py
python benchmark_paged.py
```

RTX 50-series (Blackwell) GPUs need a CUDA 12.8 or newer build of PyTorch. Tested on Python 3.12. Python 3.15.2 crashes (segfault) inside transformers while loading GPT-2, so use 3.12 for the verify and benchmark scripts.

## Files

| File | Purpose |
|---|---|
| `model.py` | GPT-2 architecture, four KV caches (including paged), slot prefill (whole or chunked) and decode, HuggingFace weight loader |
| `generate.py` | Naive, KV-cached and left-padded batched reference loops |
| `engine.py` | Batching engine: continuous or static scheduling, chunked prefill, paged KV block allocation, CUDA-graph decode, fused steps, latency stats |
| `paged_attention.py` | Triton attention kernel over flat batches that reads keys/values through the block table, plus its PyTorch reference |
| `verify*.py` | Correctness checks against HuggingFace and the reference loops |
| `tests/` | Fast unit tests (pytest) |
| `benchmark*.py`, `bench_common.py` | Benchmarks, shared timing and HF baselines, charts |

## Roadmap

- [x] From-scratch forward pass, verified against HuggingFace
- [x] KV cache, static cache, fused attention, fp16
- [x] Batched generation with padding
- [x] Continuous batching with a per-slot KV cache and batched prefill
- [x] CUDA graphs for decode
- [x] Chunked prefill (token budget per step, decodes first)
- [x] Paged KV cache (block allocator, block tables)
- [x] Fuse prefill chunks into the decode pass (one flat pass per step, CUDA-graphed by token bucket)
- [x] Custom Triton attention kernel that reads through the block table (no gather)
- [ ] Llama-style model (RoPE, RMSNorm, SwiGLU, grouped-query attention)
- [ ] Sampling (temperature, top-p) and end-of-sequence stopping with block-by-block allocation
- [ ] Speculative decoding

## Limitations

Greedy decoding only, GPT-2 small only, one GPU. Fused steps and the Triton kernel are the default on CUDA but need Triton installed; without it the engine falls back to separate prefill passes and, for the paged cache, a block gather. Fused steps are padded up to a CUDA-graph token bucket (by at most 2x for small steps, under 128 tokens for large ones). Timings come from a desktop PC, so expect run-to-run noise of a few percent.
