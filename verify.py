"""Correctness check: our from-scratch model must match HuggingFace's.

Usage:  python verify.py                      (GPT-2, fp32)
        python verify.py --fp16 | --bf16      (both models in that dtype)
        python verify.py --model smollm2      (or tinyllama, or a HF Llama model id)
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from generate import generate_cached, generate_naive
from model import cli_settings, load_model

device = "cuda" if torch.cuda.is_available() else "cpu"
hf_id, dtype, tag = cli_settings()
tok = AutoTokenizer.from_pretrained(hf_id)
prompt = "The future of efficient AI inference is"
ids = tok(prompt, return_tensors="pt").input_ids.to(device)

ours = load_model(hf_id, device, dtype)
hf = AutoModelForCausalLM.from_pretrained(hf_id, dtype=dtype).to(device).eval()

# fp16/bf16 round every op, so the two implementations drift further apart (GPT-2 logits
# are O(100)); bf16 keeps 3 fewer mantissa bits than fp16.
tol = {torch.float32: 1e-3, torch.float16: 0.25, torch.bfloat16: 1.0}[dtype]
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
        pad_token_id=tok.eos_token_id if tok.pad_token_id is None else tok.pad_token_id,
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
