"""Correctness check: our from-scratch GPT-2 must match HuggingFace's.

Usage:  python verify.py            (fp32)
        python verify.py --fp16     (both models in fp16)
"""
import sys

import torch
from transformers import AutoTokenizer, GPT2LMHeadModel

from generate import generate_cached, generate_naive
from model import load_gpt2

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if "--fp16" in sys.argv else torch.float32
tag = "fp16" if dtype == torch.float16 else "fp32"
tok = AutoTokenizer.from_pretrained("gpt2")
prompt = "The future of efficient AI inference is"
ids = tok(prompt, return_tensors="pt").input_ids.to(device)

ours = load_gpt2(device, dtype)
hf = GPT2LMHeadModel.from_pretrained("gpt2").to(device=device, dtype=dtype).eval()

# fp16 rounds every op, so the two implementations drift further apart; logits are O(100).
tol = 1e-3 if dtype == torch.float32 else 0.25
with torch.no_grad():
    diff = (ours(ids).float() - hf(ids).logits.float()).abs().max().item()
print(f"[{tag}] 1) max |logit difference| vs HuggingFace: {diff:.2e} (tolerance {tol:g})")
assert diff < tol, "forward pass does not match HuggingFace"

N = 40
with torch.no_grad():
    ref = hf.generate(
        ids,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=N,
        do_sample=False,
        pad_token_id=tok.eos_token_id,
    )
naive = generate_naive(ours, ids, N)
cached = generate_cached(ours, ids, N)

same_hf = torch.equal(naive, ref)
print(f"[{tag}] 2) naive  == HuggingFace greedy: {same_hf}")
print(f"[{tag}] 3) cached == naive:              {torch.equal(cached, naive)}")
assert same_hf, "greedy output differs from HuggingFace"
assert torch.equal(cached, naive), "KV cache changed the output - there is a bug"

print("\nSample output:\n" + tok.decode(cached[0]))
print("\nAll checks passed.")
