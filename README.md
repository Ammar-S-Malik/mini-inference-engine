# MiniInfer

A small LLM inference engine, written from scratch in PyTorch. It runs GPT-2 (124M) with a hand-written forward pass and the serving optimizations that production systems like vLLM are built on: KV caching, batching, continuous batching and CUDA graphs. Every step is verified against HuggingFace and benchmarked against it fairly.

## Results

NVIDIA RTX 5060, PyTorch 2.15 (CUDA 13.4), greedy decoding. "HF loop" is a hand-written greedy loop over HuggingFace's own model and KV cache, the fair implementation-to-implementation baseline.

| | Result |
|---|---|
| Single request (batch 1) | **738 tokens/s** (fp16), 526 (fp32): **5.3x** / 3.5x HF loop |
| Batched decoding, batch 64 | **23,692 tokens/s** aggregate (fp16), 8,633 (fp32): **3.1x** / 1.3x HF loop |
| Continuous vs. static batching, same engine and kernels | **1.18x to 1.72x** useful throughput (1.36x to 1.57x on a 256-request run) |
| Time to first token under load, continuous vs. static | **6 to 8 ms** vs. 177 to 792 ms (median) |

![Continuous vs static batching](benchmark_engine_fp16.png)
![Aggregate throughput vs batch size (fp16)](benchmark_batch_fp16.png)

Full tables, methodology and caveats: [docs/BENCHMARKS.md](docs/BENCHMARKS.md). How it works: [docs/DESIGN.md](docs/DESIGN.md).

## Correctness

Each optimization is checked against a reference before it is benchmarked, in fp32 and fp16 (`--fp16`):

- `verify.py`: logits match HuggingFace GPT-2 (max difference ~6e-5 in fp32); greedy output matches HuggingFace token for token; the KV-cached loop equals the naive loop.
- `verify_batch.py`: left-padded batches give the same tokens as generating each prompt alone.
- `verify_engine.py`: the engine (continuous and static scheduling, eager and CUDA graphs; 8 requests through 3 slots) matches single-sequence output. In fp16, differences are allowed only where two tokens are within rounding error of each other.
- `tests/`: fast unit tests on a tiny random-weight model (CPU, a few seconds), including edge cases. They run on GitHub Actions on every push.

## Quick start (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install transformers matplotlib pytest

python -m pytest -q tests
python verify.py
python verify_batch.py
python verify_engine.py
python benchmark_engine.py          # add --fp16 for half precision
```

RTX 50-series (Blackwell) GPUs need a CUDA 12.8 or newer build of PyTorch. Tested on Python 3.12. Python 3.15.2 crashes (segfault) inside transformers while loading GPT-2, so use 3.12 for the verify and benchmark scripts.

## Files

| File | Purpose |
|---|---|
| `model.py` | GPT-2 architecture, three KV caches, slot prefill/decode, HuggingFace weight loader |
| `generate.py` | Naive, KV-cached and left-padded batched reference loops |
| `engine.py` | Batching engine: continuous or static scheduling, CUDA-graph decode, latency stats |
| `verify*.py` | Correctness checks against HuggingFace and the reference loops |
| `tests/` | Fast unit tests (pytest) |
| `benchmark*.py`, `bench_common.py` | Benchmarks, shared timing and HF baselines, charts |

## Roadmap

- [x] From-scratch forward pass, verified against HuggingFace
- [x] KV cache, static cache, fused attention, fp16
- [x] Batched generation with padding
- [x] Continuous batching with a per-slot KV cache and batched prefill
- [x] CUDA graphs for decode
- [ ] Chunked prefill
- [ ] Paged KV cache (block allocator)
- [ ] Speculative decoding
- [ ] Custom Triton attention kernel

## Limitations

Greedy decoding only, GPT-2 small only, one GPU. Each admission round's prefill pauses decoding while it runs, which raises time per output token under load (production engines chunk prefill and interleave it with decode). Timings come from a desktop PC, so expect run-to-run noise of a few percent.
