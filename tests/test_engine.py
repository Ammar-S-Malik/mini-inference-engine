"""Fast unit tests on a tiny random-weight GPT-2. No downloads; run on CPU in seconds.

    python -m pytest -q

The full-size checks against HuggingFace live in verify*.py.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine import Engine, Request  # noqa: E402
from generate import generate_batched, generate_cached, generate_naive  # noqa: E402
from model import GPT2, GPT2Config  # noqa: E402

TINY = GPT2Config(vocab_size=97, n_ctx=128, n_embd=32, n_head=4, n_layer=2)
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(scope="module", params=DEVICES)
def model(request):
    torch.manual_seed(0)
    return GPT2(TINY).to(request.param).eval()


def dev(model):
    return next(model.parameters()).device


def prompt(i, n):
    return [(7 * i + 3 * j) % TINY.vocab_size for j in range(n)]


def alone(model, ids, n):
    t = torch.tensor([ids], device=dev(model))
    return generate_cached(model, t, n)[0, len(ids):].tolist()


def test_cached_equals_naive(model):
    ids = torch.tensor([prompt(1, 9)], device=dev(model))
    assert torch.equal(generate_cached(model, ids, 20), generate_naive(model, ids, 20))


def test_fast_mask_paths_match_explicit_mask(model):
    """is_causal / no-mask fast paths must equal the explicit-mask path."""
    ids = torch.tensor([prompt(2, 12)], device=dev(model))
    ones = torch.ones_like(ids)
    with torch.no_grad():
        assert torch.allclose(model(ids), model(ids, attention_mask=ones), atol=1e-5)


def test_left_padded_batch_matches_alone(model):
    prompts = [prompt(i, n) for i, n in enumerate([3, 9, 6, 1])]
    P = max(map(len, prompts))
    ids = torch.zeros(len(prompts), P, dtype=torch.long)
    am = torch.zeros(len(prompts), P, dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, P - len(p):], am[i, P - len(p):] = torch.tensor(p), 1
    out = generate_batched(model, ids.to(dev(model)), am.to(dev(model)), 15)
    for i, p in enumerate(prompts):
        assert out[i, P:].tolist() == alone(model, p, 15)


@pytest.mark.parametrize("policy", ["continuous", "static"])
@pytest.mark.parametrize("graph", [False, True])
def test_engine_matches_alone(model, policy, graph):
    if graph and dev(model).type != "cuda":
        pytest.skip("CUDA graphs need a GPU")
    lens = [5, 40, 1, 17, 9, 60, 3]
    reqs = [Request(i, prompt(i, 2 + i), n) for i, n in enumerate(lens)]
    Engine(model, max_slots=3, max_len=100, policy=policy, cuda_graph=graph, bucket=16).run(reqs)
    for r in reqs:
        assert r.tokens == alone(model, r.prompt_ids, r.max_new_tokens), f"request {r.rid}"


def test_engine_reports_latency(model):
    reqs = [Request(i, prompt(i, 4), 6, arrival=0.002 * i) for i in range(4)]
    stats = Engine(model, max_slots=2, max_len=32, cuda_graph=False).run(reqs)
    assert stats["tokens"] == 24
    assert all(r.t_first >= r.arrival and r.t_done >= r.t_first for r in reqs)
    assert stats["ttft_p50"] >= 0 and stats["tpot_p50"] > 0


@pytest.mark.parametrize("bad", [Request(0, [1, 2], 0), Request(0, [], 4), Request(0, [1] * 30, 10)])
def test_engine_rejects_bad_requests(model, bad):
    with pytest.raises(ValueError):
        Engine(model, max_slots=1, max_len=32, cuda_graph=False).run([bad])


def test_engine_rejects_max_len_beyond_context(model):
    with pytest.raises(ValueError):
        Engine(model, max_slots=1, max_len=TINY.n_ctx + 1, cuda_graph=False)
