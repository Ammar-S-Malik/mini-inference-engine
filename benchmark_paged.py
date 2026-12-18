"""Paged KV cache: how many requests fit in the same KV memory, and what does paging cost?

The contiguous cache gives every slot a max_len buffer, so with a mixed workload
most of it is reserved but never written. The paged cache hands out 16-position
blocks from a shared pool, and a request reserves only what it will use
(prompt + output). With the same memory, more requests run at once.

Every row uses the same KV memory (`budget` positions per layer). Rows:
  * contiguous: budget / max_len slots.
  * paged, same slots: isolates the cost of paging (gathering blocks each step).
  * paged, more slots: what the freed memory buys.
Each runs twice: "separate" (graphed decode steps, SDPA over a gathered copy for
paged) and "fused" (engine fused=True: the Triton kernel reads blocks in place).
Workload: the mixed-length workload of benchmark_engine.py, all requests waiting at t=0.

Usage:  python benchmark_paged.py            (fp32)
        python benchmark_paged.py --fp16
"""
import gc
import random

import torch

from bench_common import NAME, device, dtype, save_chart, tag, tokenizer
from engine import Engine, Request
from model import load_gpt2

tok = tokenizer()
model = load_gpt2(device, dtype)
prompts = [tok(p).input_ids for p in [
    "The future of efficient AI inference is",
    "Once upon a time in a small village",
    "In 1969, the first humans to walk on the moon were",
    "def fibonacci(n):",
    "The capital of France is",
    "Machine learning models are trained by",
    "The best way to learn programming is",
    "Scientists recently discovered that",
]]
MAX_LEN, BLOCK, R = 64 + 256, 16, 256
rng = random.Random(1)
work = [(prompts[i % len(prompts)], rng.choice([16, 24, 32, 48, 64, 96, 128, 192, 256])) for i in range(R)]
useful = sum(n for _, n in work)
need = sum(len(p) + n - 1 for p, n in work) / R


def run(eng, repeats=2):
    reqs = lambda: [Request(i, p, n) for i, (p, n) in enumerate(work)]
    eng.run(reqs())  # warmup
    return min((eng.run(reqs()) for _ in range(repeats)), key=lambda s: s["seconds"])


print(f"{NAME} | {tag} | {R} requests, outputs 16-256 tokens | a request writes {need:.0f} KV positions "
      f"on average; a contiguous slot reserves {MAX_LEN}")
for slots_c in [4, 8, 16]:
    budget = slots_c * MAX_LEN  # KV positions (per layer) both caches may use
    blocks = budget // BLOCK
    print(f"\nKV budget {budget} positions per layer ({slots_c} contiguous slots = {blocks} paged blocks)")
    print(f"{'mode':>8} | {'cache':>10} | {'slots':>5} | {'KV MB':>6} | {'peak running':>12} | {'tok/s':>6} | vs contiguous")
    print("-" * 79)
    rows = []
    configs = [("contiguous", slots_c, {})] + [
        ("paged", s, dict(kv_blocks=blocks, block_size=BLOCK)) for s in (slots_c, 2 * slots_c, 4 * slots_c)]
    for fused, (name, slots, kw) in [(f, c) for f in (False, True) for c in configs]:
        gc.collect()
        torch.cuda.empty_cache() if device == "cuda" else None
        eng = Engine(model, slots, MAX_LEN, fused=fused, **kw)
        s = run(eng)
        mb = eng.cache.bytes() / 2**20
        rows.append((fused, name, slots, s["tok_per_s"]))
        print(f"{'fused' if fused else 'separate':>8} | {name:>10} | {slots:>5} | {mb:>6.0f} | {s['peak_running']:>12} | {useful / s['seconds']:>6.0f} | "
              f"{s['tok_per_s'] / rows[0][3]:>9.2f}x")
        del eng
    if slots_c == 16:
        paged = lambda f: [r for r in rows if r[0] == f and r[1] == "paged"]  # noqa: E731
        contig = lambda f: [r for r in rows if r[0] == f and r[1] == "contiguous"][0][3]  # noqa: E731
        xs = [r[2] for r in paged(False)]
        save_chart(f"benchmark_paged_{tag}.png", f"Same KV memory ({budget} positions), {R} requests ({tag})",
                   "max slots (concurrent requests)", "useful tokens / second",
                   [(f"paged ({blocks} blocks of {BLOCK}), fused + Triton kernel", "o-", xs,
                     [r[3] for r in paged(True)]),
                    ("paged, separate (gather + SDPA)", "o--", xs, [r[3] for r in paged(False)]),
                    (f"contiguous ({slots_c} slots), fused", "s-", xs, [contig(True)] * len(xs)),
                    (f"contiguous ({slots_c} slots), separate", "s--", xs, [contig(False)] * len(xs))],
                   logx=True)
