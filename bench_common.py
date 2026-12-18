"""Shared benchmark helpers: settings, timing, environment banner, HF baselines."""
import platform
import sys
import time

import torch
import transformers
from transformers import AutoTokenizer, GPT2LMHeadModel

NAME = "MiniInfer"  # name of our engine in tables and charts
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if "--fp16" in sys.argv else torch.float32
tag = "fp16" if dtype == torch.float16 else "fp32"


def sync():
    if device == "cuda":
        torch.cuda.synchronize()


def best_time(fn, repeats: int = 3) -> float:
    """Best wall time of `repeats` runs after one warmup run of the same work.

    All inputs must be prepared (tokenized, on device) before calling: only
    generation is timed, identically for every method.
    """
    fn()  # warmup: same shapes as the timed runs
    best = float("inf")
    for _ in range(repeats):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        best = min(best, time.perf_counter() - t0)
    return best


def tokenizer():
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # HF batched generation needs left padding
    return tok


def load_hf():
    return GPT2LMHeadModel.from_pretrained("gpt2").to(device=device, dtype=dtype).eval()


def banner(hf) -> str:
    gpu = torch.cuda.get_device_name() if device == "cuda" else platform.processor()
    return (f"{gpu} | torch {torch.__version__} (CUDA {torch.version.cuda}) | transformers "
            f"{transformers.__version__} (attn_implementation={hf.config._attn_implementation}) | "
            f"Python {platform.python_version()} | {tag}")


@torch.no_grad()
def hf_generate(hf, enc, n, pad_id):
    """HuggingFace's own generate(), forced to produce exactly n tokens per sequence."""
    return hf.generate(enc.input_ids, attention_mask=enc.attention_mask, max_new_tokens=n,
                       min_new_tokens=n, do_sample=False, pad_token_id=pad_id)


@torch.no_grad()
def hf_loop(hf, enc, n):
    """Hand-written greedy loop over HF's model with its KV cache.

    Same model and cache as generate() but none of generate()'s per-step
    machinery (logits processors, stopping criteria), so comparing against it
    measures the model implementation rather than the generate() wrapper.
    """
    am = enc.attention_mask
    pos = (am.long().cumsum(-1) - 1).clamp(min=0)
    out = hf(input_ids=enc.input_ids, attention_mask=am, position_ids=pos, use_cache=True, logits_to_keep=1)
    toks = []
    for step in range(n):
        nxt = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        toks.append(nxt)
        if step == n - 1:
            break
        am = torch.cat([am, torch.ones_like(nxt)], dim=1)
        pos = pos[:, -1:] + 1
        out = hf(input_ids=nxt, attention_mask=am, position_ids=pos,
                 past_key_values=out.past_key_values, use_cache=True)
    return torch.cat([enc.input_ids] + toks, dim=1)


def check_hf_loop(hf, enc, n, pad_id):
    """Fairness guard: the hand-written loop must produce what generate() produces."""
    a, b = hf_loop(hf, enc, n), hf_generate(hf, enc, n, pad_id)
    if not torch.equal(a, b):
        agree = (a == b).float().mean().item()
        print(f"  note: HF loop and HF generate() differ ({agree:.1%} of tokens agree)")


def save_chart(path, title, xlabel, ylabel, series, logx=False, xticks=None):
    """series: list of (label, style, xs, ys). xticks: optional (positions, labels)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(7, 4))
        for label, style, xs, ys in series:
            plt.plot(xs, ys, style, label=label)
        if logx:
            plt.xscale("log", base=2)
        if xticks:
            plt.xticks(*xticks)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.title(title)
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"Saved chart to {path}")
    except Exception as e:  # never lose the table because plotting failed
        print(f"(chart skipped: {e})")
