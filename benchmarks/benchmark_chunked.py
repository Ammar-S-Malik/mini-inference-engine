"""Chunked prefill: does it stop long prompts from stalling everyone else's decoding?

Workload: requests arrive over time (Poisson). Most have short prompts; one in
four has a long prompt (~700 tokens). Without chunking, every long prompt is
prefilled in one pass and every running request waits for it: a long gap
between two of its tokens. With a token budget per step (max_batched_tokens),
decodes go first and prompt chunks fill the rest, so running requests keep
producing tokens while a long prompt is prefilled over several steps.

Each budget runs twice: "separate" (chunks run as their own pass between graphed
decode steps) and "fused" (decodes and chunks in ONE graphed pass with the Triton
attention kernel, engine fused=True).

Reports inter-token latency (ITL: every gap between consecutive tokens of a
request), time to first token (TTFT) and throughput, for several budgets.

Usage:  python benchmark_chunked.py            (fp32)
        python benchmark_chunked.py --fp16
"""
import gc
import random

import torch

from bench_common import NAME, device, dtype, save_chart, tag, tokenizer
from engine import Engine, Request
from model import load_gpt2

tok = tokenizer()
model = load_gpt2(device, dtype)

SLOTS, R, LONG_LEN, MAX_LEN = 16, 160, 700, 1024
short_prompts = [tok(p).input_ids for p in [
    "The future of efficient AI inference is",
    "Once upon a time in a small village",
    "In 1969, the first humans to walk on the moon were",
    "def fibonacci(n):",
    "The capital of France is",
    "Scientists recently discovered that",
]]
text = tok("The history of computing is a story of people finding ways to make machines do more "
           "work with less effort. Early computers filled whole rooms and were programmed by hand. ").input_ids
long_prompt = (text * (LONG_LEN // len(text) + 1))[:LONG_LEN]

rng = random.Random(0)
work = []  # (prompt ids, output length)
for i in range(R):
    p = long_prompt if rng.random() < 0.25 else rng.choice(short_prompts)
    work.append((p, rng.choice([64, 96, 128, 192])))


def requests(arrivals):
    return [Request(i, p, n, arrival=a) for i, ((p, n), a) in enumerate(zip(work, arrivals))]


def poisson(rate, seed=1):
    r, t, out = random.Random(seed), 0.0, []
    for _ in range(R):
        t += r.expovariate(rate)
        out.append(t)
    return out


budgets = [None, 512, 256, 128, 64]
loads = [0.5, 0.8]


def engine(budget, fused=False):
    # One engine at a time: each holds a full KV cache (1.2 GB in fp32) plus CUDA graphs, and
    # several at once can overflow GPU memory, which Windows "solves" by paging to system RAM.
    gc.collect()
    torch.cuda.empty_cache() if device == "cuda" else None
    return Engine(model, SLOTS, MAX_LEN, max_batched_tokens=budget, fused=fused)  # graph capture: untimed


# load: a fraction of the unchunked engine's capacity with everything waiting at t=0
eng = engine(None)
eng.run(requests([0.0] * R))  # warmup
capacity = R / eng.run(requests([0.0] * R))["seconds"]
del eng
print(f"{NAME} | {tag} | {SLOTS} slots | {R} requests, 25% with a {LONG_LEN}-token prompt | "
      f"capacity ~{capacity:.0f} req/s")

arrivals = {load: poisson(load * capacity) for load in loads}
results = {load: [] for load in loads}
for fused in (False, True):
    for b in budgets:
        eng = engine(b, fused)
        for load in loads:
            eng.run(requests(arrivals[load]))  # warmup
            runs = [eng.run(requests(arrivals[load])) for _ in range(3)]
            results[load].append((fused, b, sorted(runs, key=lambda s: s["itl_p99"])[1]))  # median by ITL p99
        del eng

for load in loads:
    print(f"\nload {load:.0%} ({load * capacity:.1f} req/s); times in ms")
    print(f"{'mode':>8} | {'budget':>7} | {'ITL p50':>7} | {'ITL p99':>7} | {'ITL max':>7} | {'TPOT p50':>8} | "
          f"{'TTFT p50':>8} | {'TTFT p99':>8} | {'tok/s':>5} | prefill passes")
    print("-" * 105)
    for fused, b, s in results[load]:
        ms = {k: v * 1000 for k, v in s.items() if k.startswith(("itl", "ttft", "tpot"))}
        print(f"{'fused' if fused else 'separate':>8} | {str(b or 'none'):>7} | {ms['itl_p50']:>7.1f} | {ms['itl_p99']:>7.1f} | {ms['itl_max']:>7.1f} | "
              f"{ms['tpot_p50']:>8.1f} | {ms['ttft_p50']:>8.0f} | {ms['ttft_p99']:>8.0f} | "
              f"{s['tok_per_s']:>5.0f} | {s['prefill_passes']}")

xs = list(range(len(budgets)))
sep = [s for f, _, s in results[0.8] if not f]
fus = [s for f, _, s in results[0.8] if f]
save_chart(f"benchmark_chunked_{tag}.png", f"Stalls with 700-token prompts at 80% load, {SLOTS} slots ({tag})",
           "token budget per step (left = no chunking)", "gap between two tokens (ms)",
           [("worst stall (ITL max), separate chunk passes", "s--", xs, [s["itl_max"] * 1000 for s in sep]),
            ("ITL p99, separate chunk passes", "o--", xs, [s["itl_p99"] * 1000 for s in sep]),
            ("worst stall (ITL max), fused pass", "s-", xs, [s["itl_max"] * 1000 for s in fus]),
            ("ITL p99, fused pass", "o-", xs, [s["itl_p99"] * 1000 for s in fus])],
           xticks=(xs, [str(b or "none") for b in budgets]))
