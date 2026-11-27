"""Continuous vs static batching on a mixed-length workload, plus latency under load.

Part 1 (throughput): R requests with different output lengths, all waiting at
time 0. Static batching runs them in fixed groups in arrival order; every group
lasts as long as its LONGEST request. Continuous batching refills a slot the
moment its request finishes. Throughput counts only USEFUL tokens.
MiniInfer static and continuous run the same engine, kernels and CUDA graphs;
only the scheduling policy differs. All prompts are tokenized before timing.

Part 2 (latency): requests arrive over time (Poisson process). Reports time to
first token (TTFT), time per output token (TPOT) and end-to-end latency,
measured from each request's arrival.

Usage:  python benchmark_engine.py            (fp32)
        python benchmark_engine.py --fp16
"""
import random

from bench_common import NAME, banner, best_time, device, dtype, hf_generate, load_hf, save_chart, tag, tokenizer
from engine import Engine, Request
from model import load_gpt2

tok = tokenizer()
model = load_gpt2(device, dtype)
hf = load_hf()

prompts = [
    "The future of efficient AI inference is",
    "Once upon a time in a small village",
    "In 1969, the first humans to walk on the moon were",
    "def fibonacci(n):",
    "The capital of France is",
    "Machine learning models are trained by",
    "The best way to learn programming is",
    "Scientists recently discovered that",
]
prompt_ids = [tok(p).input_ids for p in prompts]  # tokenized once, untimed
MAX_LEN = 64 + 256  # prompt (< 64 tokens) + longest output


def workload(R, seed=0):
    rng = random.Random(seed)
    lengths = [rng.choice([16, 24, 32, 48, 64, 96, 128, 192, 256]) for _ in range(R)]  # skewed mix
    return [(i % len(prompts), n) for i, n in enumerate(lengths)]


def requests(work, arrivals=None):
    return [Request(i, prompt_ids[p], n, arrival=arrivals[i] if arrivals else 0.0) for i, (p, n) in enumerate(work)]


def engine_seconds(eng, work):
    return lambda: eng.run(requests(work))["seconds"]


def hf_static(slots, work):
    groups = []  # pre-tokenize every group so only generation is timed
    for i in range(0, len(work), slots):
        chunk = work[i : i + slots]
        enc = tok([prompts[p] for p, _ in chunk], return_tensors="pt", padding=True).to(device)
        groups.append((enc, max(n for _, n in chunk)))  # group runs until its longest request is done

    def run():
        for enc, n in groups:
            hf_generate(hf, enc, n, tok.eos_token_id)
    return run


def best_seconds(fn, repeats=2):
    """Engine runs time themselves (excludes nothing but setup); others use wall time."""
    fn()  # warmup
    return min(fn() for _ in range(repeats))


print(banner(hf))

# ---- Part 1: throughput, everything waiting at t=0 ------------------------------------
R = 64
work = workload(R)
useful = sum(n for _, n in work)
print(f"\n[1] {R} requests, output lengths 16-256 (mean {useful / R:.0f}), {useful} useful tokens, all at t=0")
print(f"{'slots':>5} | {'HF static':>10} | {NAME + ' static':>16} | {NAME + ' continuous':>20} | vs static | vs HF")
print("-" * 82)
rows, engines = [], {}
for slots in [4, 8, 16, 32]:
    static = Engine(model, slots, MAX_LEN, policy="static")  # graph capture: untimed
    cont = Engine(model, slots, MAX_LEN, policy="continuous")
    engines[slots] = (static, cont)
    t_hf = best_time(hf_static(slots, work), repeats=2)
    t_st = best_seconds(engine_seconds(static, work))
    t_ct = best_seconds(engine_seconds(cont, work))
    rows.append((slots, useful / t_hf, useful / t_st, useful / t_ct))
    print(f"{slots:>5} | {useful / t_hf:>10.0f} | {useful / t_st:>16.0f} | {useful / t_ct:>20.0f} | "
          f"{t_st / t_ct:>8.2f}x | {t_hf / t_ct:>4.2f}x")

# Larger workload at 32 slots: is the smaller gain there just the short run's tail?
big = workload(256, seed=1)
big_useful = sum(n for _, n in big)
static, cont = engines[32]
t_st, t_ct = best_seconds(engine_seconds(static, big)), best_seconds(engine_seconds(cont, big))
print(f"   32 slots, 256 requests: {NAME} static {big_useful / t_st:.0f}, continuous {big_useful / t_ct:.0f} "
      f"tokens/s ({t_st / t_ct:.2f}x)")

xs = [r[0] for r in rows]
save_chart(f"benchmark_engine_{tag}.png", f"Mixed-length workload, {R} requests ({tag})",
           "slots (max concurrent sequences)", "useful tokens / second",
           [(f"{NAME} continuous batching", "o-", xs, [r[3] for r in rows]),
            (f"{NAME} static batching", "o--", xs, [r[2] for r in rows]),
            ("HuggingFace generate (static)", "s--", xs, [r[1] for r in rows])], logx=True)

# ---- Part 2: latency with requests arriving over time ---------------------------------
SLOTS, R2 = 16, 128
work2 = workload(R2, seed=2)
static, cont = engines[SLOTS]
capacity = R2 / best_seconds(engine_seconds(cont, work2), repeats=1)  # req/s when everything waits at t=0
print(f"\n[2] latency, {SLOTS} slots, {R2} requests, Poisson arrivals "
      f"(continuous capacity ~{capacity:.0f} req/s); times in ms, measured from arrival")
print(f"{'load':>5} | {'policy':>10} | {'TTFT p50':>9} | {'TTFT p99':>9} | {'TPOT p50':>9} | {'e2e p50':>8} | {'e2e p99':>8} | tok/s")
print("-" * 88)
for load in [0.5, 0.8]:
    rate = load * capacity
    rng = random.Random(3)
    t, arrivals = 0.0, []
    for _ in range(R2):
        t += rng.expovariate(rate)
        arrivals.append(t)
    for name, eng in (("static", static), ("continuous", cont)):
        eng.run(requests(work2, arrivals))  # warmup
        s = eng.run(requests(work2, arrivals))
        ms = {k: v * 1000 for k, v in s.items() if k.endswith(("p50", "p99"))}
        print(f"{load:>4.0%} | {name:>10} | {ms['ttft_p50']:>9.0f} | {ms['ttft_p99']:>9.0f} | {ms['tpot_p50']:>9.1f} | "
              f"{ms['e2e_p50']:>8.0f} | {ms['e2e_p99']:>8.0f} | {s['tok_per_s']:>5.0f}")
