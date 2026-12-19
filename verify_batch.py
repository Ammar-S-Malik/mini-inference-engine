"""Batched generation (left padding + static cache) must match one-at-a-time generation.

Usage:  python verify_batch.py                  (GPT-2, fp32)
        python verify_batch.py --fp16 | --bf16
        python verify_batch.py --model smollm2  (or tinyllama, or a HF Llama model id)
"""
import torch
from transformers import AutoTokenizer

from generate import generate_batched, generate_cached
from model import cli_settings, load_model

device = "cuda" if torch.cuda.is_available() else "cpu"
hf_id, dtype, tag = cli_settings()
tok = AutoTokenizer.from_pretrained(hf_id)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
tok.padding_side = "left"
model = load_model(hf_id, device, dtype)

prompts = [
    "The future of efficient AI inference is",
    "Once upon a time",
    "In 1969, the first humans to walk on the moon were",
    "def fibonacci(n):",
    "The capital of France is",
]
N = 30

enc = tok(prompts, return_tensors="pt", padding=True).to(device)
batched = generate_batched(model, enc.input_ids, enc.attention_mask, N)
P = enc.input_ids.size(1)

# fp16/bf16: a mismatch passes only if, at the first differing token, the model rates the
# batched choice within TIE_TOL of the single-sequence one (same rule as verify_engine.py).
TIE_TOL = {torch.float32: 0.0, torch.float16: 0.125, torch.bfloat16: 0.5}[dtype]

ok = True
for i, prompt in enumerate(prompts):
    single_ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    single = generate_cached(model, single_ids, N)[0, single_ids.size(1):]
    got = batched[i, P:]
    status = "OK "
    if not torch.equal(single, got):
        d = int((single != got).nonzero()[0])
        with torch.no_grad():
            logits = model(torch.cat([single_ids[0], single[:d]])[None])[0, -1].float()
        gap = (logits[single[d]] - logits[got[d]]).item()
        tie = dtype != torch.float32 and gap <= TIE_TOL
        ok &= tie
        status = "OK " if tie else "BAD"
    print(f"[{tag}] [{status}] {prompt!r} (prompt len {single_ids.size(1)}, padded to {P})")
    if not torch.equal(single, got):
        print(f"   {'near-tie' if tie else 'diverges'} at token {d} (logit gap {gap:.3f})" + (", allowed" if tie else ""))
        if not tie:
            print("   single :", tok.decode(single))
            print("   batched:", tok.decode(got))

assert ok, "batched output differs from one-at-a-time output"
print("\nAll batched outputs match single-sequence outputs.")
