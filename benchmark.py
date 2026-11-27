"""Single-sequence decoding: naive vs KV cache vs CUDA graphs vs HuggingFace.

Usage:  python benchmark.py            (fp32)
        python benchmark.py --fp16
"""
import torch

from bench_common import NAME, banner, best_time, check_hf_loop, device, dtype, hf_generate, hf_loop, load_hf, save_chart, tag, tokenizer
from engine import Engine
from generate import generate_cached, generate_naive
from model import load_gpt2

tok = tokenizer()
model = load_gpt2(device, dtype)
hf = load_hf()
enc = tok(["The future of efficient AI inference is"], return_tensors="pt").to(device)  # tokenized once, untimed
ids, prompt = enc.input_ids, enc.input_ids[0].tolist()
lengths = [32, 64, 128, 256, 512]
engine = Engine(model, max_slots=1, max_len=len(prompt) + max(lengths))  # graphs captured here, untimed

print(banner(hf))
check_hf_loop(hf, enc, 64, tok.eos_token_id)
methods = [
    ("naive", lambda n: generate_naive(model, ids, n)),
    ("KV cache", lambda n: generate_cached(model, ids, n)),
    ("+ CUDA graphs", lambda n: engine.generate([prompt], n)),
    ("HF generate", lambda n: hf_generate(hf, enc, n, tok.eos_token_id)),
    ("HF loop", lambda n: hf_loop(hf, enc, n)),
]
w = 13
print("tokens/second, batch 1")
print(f"{'new tokens':>10} | " + " | ".join(f"{m:>{w}}" for m, _ in methods) + " | graphs vs HF loop")
print("-" * (14 + 16 * len(methods) + 18))
rows = []
for n in lengths:
    tps = [n / best_time(lambda: fn(n)) for _, fn in methods]
    rows.append((n, *tps))
    print(f"{n:>10} | " + " | ".join(f"{t:>{w}.1f}" for t in tps) + f" | {tps[2] / tps[4]:>16.2f}x")

xs = [r[0] for r in rows]
styles = ["o-", "o-", "o-", "s--", "s:"]
save_chart(f"benchmark_vs_hf_{tag}.png", f"GPT-2 small, batch 1 ({tag})", "new tokens generated", "tokens / second",
           [(f"{NAME} {m}" if i < 3 else m, styles[i], xs, [r[i + 1] for r in rows]) for i, (m, _) in enumerate(methods)])
