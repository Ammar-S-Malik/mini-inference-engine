"""The batching engine must produce the same tokens as generating each request alone.

Checks both scheduling policies (continuous, static), with and without CUDA
graphs, then chunked prefill (a token budget small enough to split every prompt),
the paged KV cache, and both together. Uses fewer slots than requests, so slots are freed and refilled mid-run,
and output lengths that cross several CUDA-graph attention buckets.

Usage:  python verify_engine.py                  (GPT-2, fp32)
        python verify_engine.py --fp16 | --bf16
        python verify_engine.py --model smollm2  (or tinyllama, or a HF Llama model id)
"""
import torch
from transformers import AutoTokenizer

from engine import Engine, Request
from generate import generate_cached
from model import cli_settings, load_model

device = "cuda" if torch.cuda.is_available() else "cpu"
hf_id, dtype, tag = cli_settings()
tok = AutoTokenizer.from_pretrained(hf_id)
model = load_model(hf_id, device, dtype)

prompts = [
    "The future of efficient AI inference is",
    "Once upon a time",
    "In 1969, the first humans to walk on the moon were",
    "def fibonacci(n):",
    "The capital of France is",
    "Machine learning models are trained by",
    "The best way to learn programming is",
    "Scientists recently discovered that",
]
new_tokens = [12, 140, 25, 1, 33, 18, 90, 22]  # different lengths -> slots finish at different times


def make_requests():
    return [Request(i, tok(p).input_ids, n) for i, (p, n) in enumerate(zip(prompts, new_tokens))]


refs = []
for r in make_requests():
    ids = torch.tensor([r.prompt_ids], device=device)
    refs.append(generate_cached(model, ids, r.max_new_tokens)[0, len(r.prompt_ids):].tolist())

# In fp16/bf16 a different (but correct) kernel can flip greedy argmax when two tokens are
# within rounding error of each other (one fp16 step is 0.0625 at |logit| ~ 100; bf16
# keeps 3 fewer mantissa bits, so its steps are 8x larger at the same magnitude).
# A mismatch passes only if, at the FIRST differing token, the reference model itself
# rates the engine's choice within TIE_TOL of its own best token. fp32 allows none.
TIE_TOL = {torch.float32: 0.0, torch.float16: 0.125, torch.bfloat16: 0.5}[dtype]


@torch.no_grad()
def near_tie(r, ref):
    d = next(i for i, (a, b) in enumerate(zip(ref, r.tokens)) if a != b)
    logits = model(torch.tensor([r.prompt_ids + ref[:d]], device=device))[0, -1].float()
    gap = (logits[ref[d]] - logits[r.tokens[d]]).item()
    return d, gap, dtype != torch.float32 and gap <= TIE_TOL


graphs = [False, True] if device == "cuda" else [False]
modes = [(f"separate, {p}", dict(policy=p, fused=False)) for p in ("continuous", "static")]
modes += [("separate, chunked (budget 6)", dict(fused=False, max_batched_tokens=6)),
          ("separate, paged KV (block 16)", dict(fused=False, kv_blocks=40)),
          ("separate, paged + chunked", dict(fused=False, kv_blocks=40, max_batched_tokens=6)),
          ("fused, continuous (the default)", dict(fused=True)),
          ("fused, static", dict(fused=True, policy="static")),
          ("fused (budget 6)", dict(fused=True, max_batched_tokens=6)),
          ("fused paged (budget 6)", dict(fused=True, kv_blocks=40, max_batched_tokens=6)),
          ("fused paged, whole prompts", dict(fused=True, kv_blocks=40))]
ok = True
for (label, kw), graph in [(m, g) for m in modes for g in graphs]:
    reqs = make_requests()
    stats = Engine(model, max_slots=3, max_len=192, cuda_graph=graph, **kw).run(reqs)  # 8 requests, 3 slots
    name = f"{label}, {'CUDA graphs' if graph else 'eager'}"
    bad, ties = [], []
    for r, ref in zip(reqs, refs):
        if r.tokens != ref:
            d, gap, tie = near_tie(r, ref)
            (ties if tie else bad).append((r, d, gap))
    ok &= not bad
    status = "BAD" if bad else "OK "
    print(f"[{tag}] [{status}] {name:<46} {stats['tokens']} tokens in {stats['steps']} decode steps")
    for r, d, gap in ties:
        print(f"   req {r.rid}: near-tie at token {d} (logit gap {gap:.3f}), allowed")
    for r, d, gap in bad:
        print(f"   req {r.rid} diverges at token {d} (logit gap {gap:.3f})")
        print(f"   req {r.rid} alone :", tok.decode(refs[r.rid]))
        print(f"   req {r.rid} engine:", tok.decode(r.tokens))

assert ok, "engine output differs from one-at-a-time output"
print("\nAll engine outputs match single-sequence outputs.")
