"""Record what the scheduler does, step by step, for the demo video (demo_render.py).

Runs the real engine on the GPU twice on the same workload: once with static
batching and once with continuous batching. Requests arrive over time (Poisson).
Every prefill and decode step is logged: which request sits in which slot and
how many tokens it has produced. The trace is written to demo/trace_<tag>.json.

The trace hook adds a little Python work per step, so absolute numbers here are
slightly below benchmark_engine.py; both policies pay the same cost.

Usage:  python demo_record.py --fp16
"""
import json
import os
import random

import torch

from bench_common import device, dtype, tag, tokenizer
from engine import Engine, Request
from model import load_gpt2

SLOTS = 8
R = 48
RATE = 45.0  # requests per second (Poisson)
LENGTHS = [16, 24, 32, 48, 64, 96, 128, 192, 256]  # skewed output-length mix
MAX_LEN = 64 + 256

PROMPTS = [
    "The future of efficient AI inference is",
    "Once upon a time in a small village",
    "In 1969, the first humans to walk on the moon were",
    "The best way to learn programming is",
    "Scientists recently discovered that",
    "The most important invention of the 20th century was",
    "Here is a recipe for chocolate cake:",
    "The stock market today",
    "My favorite thing about living in the city is",
    "The history of the Roman Empire",
    "How to train a neural network:",
    "Breaking news: a team of engineers",
]

tok = tokenizer()
model = load_gpt2(device, dtype)
prompt_ids = [tok(p).input_ids for p in PROMPTS]

rng = random.Random(7)
work, t = [], 0.0
for i in range(R):
    work.append((rng.randrange(len(PROMPTS)), rng.choice(LENGTHS), t))
    t += rng.expovariate(RATE)


def requests():
    return [Request(i, prompt_ids[p], n, arrival=a) for i, (p, n, a) in enumerate(work)]


def record(policy):
    eng = Engine(model, SLOTS, MAX_LEN, policy=policy)
    eng.run(requests())  # warmup
    reqs = requests()
    events = []

    def on_step(t, kind, slots):
        events.append({
            "t": t,
            "kind": kind,
            "slots": [None if r is None else [r.rid, len(r.tokens)] for r in slots],
            "tokens": sum(len(r.tokens) for r in reqs),
        })

    stats = eng.run(reqs, on_step=on_step)
    print(f"{policy:>10}: {stats['seconds'] * 1e3:6.0f} ms, {stats['tok_per_s']:6.0f} tok/s, "
          f"TTFT p50 {stats['ttft_p50'] * 1e3:5.0f} ms, p99 {stats['ttft_p99'] * 1e3:5.0f} ms, "
          f"{stats['steps']} steps")
    return {
        "policy": policy,
        "stats": stats,
        "events": events,
        "requests": [{"rid": r.rid, "prompt": PROMPTS[work[r.rid][0]], "arrival": r.arrival,
                      "max_new_tokens": r.max_new_tokens, "t_first": r.t_first, "t_done": r.t_done,
                      "text": [tok.decode(r.tokens[:k]) for k in range(len(r.tokens) + 1)]}
                     for r in reqs],
    }


gpu = torch.cuda.get_device_name() if device == "cuda" else "CPU"
out = {"gpu": gpu, "dtype": tag, "slots": SLOTS, "rate": RATE,
       "runs": {p: record(p) for p in ("static", "continuous")}}
os.makedirs("demo", exist_ok=True)
path = f"demo/trace_{tag}.json"
with open(path, "w", encoding="utf-8") as f:
    json.dump(out, f)
print("wrote", path)
