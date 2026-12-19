"""Aggregate throughput vs batch size: our engine vs HuggingFace.

Every method decodes the same pre-tokenized batch for exactly N new tokens.
"Aggregate" = total tokens/s across the batch; each request individually gets
slower as the batch grows (see benchmark_engine.py for per-request latency).

Usage:  python benchmark_batch.py            (fp32)
        python benchmark_batch.py --fp16
"""
from bench_common import NAME, banner, best_time, check_hf_loop, device, dtype, hf_generate, hf_loop, load_hf, save_chart, tag, tokenizer
from engine import Engine
from model import load_gpt2

tok = tokenizer()
ours = load_gpt2(device, dtype)
hf = load_hf()

base = [
    "The future of efficient AI inference is",
    "Once upon a time in a small village",
    "In 1969, the first humans to walk on the moon were",
    "def fibonacci(n):",
    "The capital of France is",
    "Machine learning models are trained by",
    "The best way to learn programming is",
    "Scientists recently discovered that",
]
N = 128
batch_sizes = [1, 2, 4, 8, 16, 32, 64]

print(banner(hf))
print(f"aggregate generated tokens/sec ({N} new tokens per sequence)")
cols = [f"{NAME} eager", f"{NAME} graphs", "HF generate", "HF loop"]
print(f"{'batch':>5} | " + " | ".join(f"{c:>16}" for c in cols) + " | graphs vs HF loop | graphs vs batch 1")
print("-" * 130)
rows = []
for B in batch_sizes:
    prompts = [base[i % len(base)] for i in range(B)]
    enc = tok(prompts, return_tensors="pt", padding=True).to(device)  # HF input: left-padded, untimed
    ids = [tok(p).input_ids for p in prompts]  # our input: unpadded token lists, untimed
    max_len = max(map(len, ids)) + N
    eager = Engine(ours, B, max_len, policy="static", cuda_graph=False)
    graphed = Engine(ours, B, max_len, policy="static")  # CUDA graphs captured here, untimed
    if B == batch_sizes[-1]:
        check_hf_loop(hf, enc, 32, tok.eos_token_id)
    fns = [lambda: eager.generate(ids, N), lambda: graphed.generate(ids, N),
           lambda: hf_generate(hf, enc, N, tok.eos_token_id), lambda: hf_loop(hf, enc, N)]
    tps = [B * N / best_time(fn) for fn in fns]
    rows.append((B, *tps))
    print(f"{B:>5} | " + " | ".join(f"{t:>16.0f}" for t in tps) + f" | {tps[1] / tps[3]:>16.2f}x | {tps[1] / rows[0][2]:>16.1f}x")
    del eager, graphed

xs = [r[0] for r in rows]
save_chart(f"benchmark_batch_{tag}.png", f"GPT-2 small: aggregate throughput vs batch size ({tag})",
           "batch size (concurrent sequences)", "aggregate tokens / second",
           [(c, s, xs, [r[i + 1] for r in rows]) for i, (c, s) in enumerate(zip(cols, ["o-", "o-", "s--", "s:"]))], logx=True)
