"""Greedy generation loops: naive (recompute everything) vs. KV-cached."""
import torch

from model import KVCache


@torch.no_grad()
def generate_naive(model, input_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
    """Every step re-runs the model over the ENTIRE sequence so far."""
    ids = input_ids
    for _ in range(max_new_tokens):
        logits = model(ids)[:, -1, :]
        nxt = logits.argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
    return ids


@torch.no_grad()
def generate_cached(model, input_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
    """Prefill once over the prompt, then feed ONE new token per step."""
    cache = KVCache(model.cfg.n_layer)
    logits = model(input_ids, cache)[:, -1, :]  # prefill: fills the cache
    ids = input_ids
    for step in range(max_new_tokens):
        nxt = logits.argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
        if step < max_new_tokens - 1:
            logits = model(nxt, cache)[:, -1, :]  # decode: only the new token
    return ids

