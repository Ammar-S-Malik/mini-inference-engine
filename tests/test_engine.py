"""Fast unit tests on tiny random-weight models (GPT-2 and Llama). No downloads; run on CPU in seconds.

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
from model import GPT2, GPT2Config, llama_from_hf  # noqa: E402

TINY = GPT2Config(vocab_size=97, n_ctx=128, n_embd=32, n_head=4, n_layer=2)
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def tiny_hf_llama(n_head=4, n_kv_head=2, tied=False):
    """A random HF LlamaForCausalLM: 2 layers, head_dim 16, grouped-query attention.
    Weights are larger than HF's default init (and norm weights are not all ones) so
    logits are well spread: greedy tokens then don't hinge on rounding-level ties."""
    from transformers import LlamaConfig as HFLlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = HFLlamaConfig(vocab_size=TINY.vocab_size, hidden_size=16 * n_head, intermediate_size=96,
                        num_hidden_layers=2, num_attention_heads=n_head, num_key_value_heads=n_kv_head,
                        max_position_embeddings=TINY.n_ctx, rope_theta=500.0, rms_norm_eps=1e-5,
                        tie_word_embeddings=tied, initializer_range=0.3)
    hf = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if "norm" in name:
                p.normal_(1.0, 0.2)
    return hf


@pytest.fixture(scope="module", params=[(a, d) for a in ("gpt2", "llama") for d in DEVICES],
                ids=lambda p: f"{p[0]}-{p[1]}")
def model(request):
    arch, device = request.param
    torch.manual_seed(0)
    m = GPT2(TINY) if arch == "gpt2" else llama_from_hf(tiny_hf_llama())
    return m.to(device).eval()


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
    Engine(model, fused=False, max_slots=3, max_len=100, policy=policy, cuda_graph=graph, bucket=16).run(reqs)
    for r in reqs:
        assert r.tokens == alone(model, r.prompt_ids, r.max_new_tokens), f"request {r.rid}"


def test_engine_reports_latency(model):
    reqs = [Request(i, prompt(i, 4), 6, arrival=0.002 * i) for i in range(4)]
    stats = Engine(model, fused=False, max_slots=2, max_len=32, cuda_graph=False).run(reqs)
    assert stats["tokens"] == 24
    assert all(r.t_first >= r.arrival and r.t_done >= r.t_first for r in reqs)
    assert stats["ttft_p50"] >= 0 and stats["tpot_p50"] > 0


@pytest.mark.parametrize("bad", [Request(0, [1, 2], 0), Request(0, [], 4), Request(0, [1] * 30, 10)])
def test_engine_rejects_bad_requests(model, bad):
    with pytest.raises(ValueError):
        Engine(model, fused=False, max_slots=1, max_len=32, cuda_graph=False).run([bad])


def test_engine_rejects_max_len_beyond_context(model):
    with pytest.raises(ValueError):
        Engine(model, fused=False, max_slots=1, max_len=TINY.n_ctx + 1, cuda_graph=False)


# ---- chunked prefill and paged KV cache ------------------------------------------------
LONG = [5, 40, 1, 17, 9, 60, 3]  # output lengths
PLEN = [30, 2, 45, 11, 1, 25, 38]  # prompt lengths: several longer than the chunk budgets below


def long_requests(arrival_gap=0.0):
    return [Request(i, prompt(i, p), n, arrival=arrival_gap * i) for i, (p, n) in enumerate(zip(PLEN, LONG))]


def check(model, reqs):
    for r in reqs:
        assert r.tokens == alone(model, r.prompt_ids, r.max_new_tokens), f"request {r.rid}"


@pytest.mark.parametrize("policy", ["continuous", "static"])
@pytest.mark.parametrize("budget", [4, 7, 16, 64])
@pytest.mark.parametrize("graph", [False, True])
def test_chunked_prefill_matches_alone(model, policy, budget, graph):
    if graph and dev(model).type != "cuda":
        pytest.skip("CUDA graphs need a GPU")
    reqs = long_requests()
    stats = Engine(model, fused=False, max_slots=3, max_len=110, policy=policy, cuda_graph=graph, bucket=16,
                   max_batched_tokens=budget).run(reqs)
    check(model, reqs)
    if budget < max(PLEN):
        assert stats["prefill_passes"] > 1


def test_chunked_prefill_one_token_chunks(model):
    """Budget = slots + 1: while every other slot decodes, prompts advance one token per step."""
    reqs = long_requests()
    Engine(model, fused=False, max_slots=3, max_len=110, cuda_graph=False, max_batched_tokens=4).run(reqs)
    check(model, reqs)


@pytest.mark.parametrize("policy", ["continuous", "static"])
@pytest.mark.parametrize("block_size", [1, 4, 16])
@pytest.mark.parametrize("graph", [False, True])
def test_paged_matches_alone(model, policy, block_size, graph):
    if graph and dev(model).type != "cuda":
        pytest.skip("CUDA graphs need a GPU")
    reqs = long_requests()
    Engine(model, fused=False, max_slots=3, max_len=110, policy=policy, cuda_graph=graph, bucket=16,
           kv_blocks=200 // block_size, block_size=block_size).run(reqs)
    check(model, reqs)


def test_paged_small_pool_queues_requests(model):
    """A pool that holds ~one request at a time: requests wait for blocks, slots go unused."""
    reqs = long_requests()
    biggest = max(p + n - 1 for p, n in zip(PLEN, LONG))
    stats = Engine(model, fused=False, max_slots=4, max_len=110, cuda_graph=False,
                   kv_blocks=-(-biggest // 4) + 2, block_size=4).run(reqs)
    check(model, reqs)
    assert stats["peak_running"] < 4


@pytest.mark.parametrize("graph", [False, True])
def test_paged_and_chunked_together(model, graph):
    if graph and dev(model).type != "cuda":
        pytest.skip("CUDA graphs need a GPU")
    reqs = long_requests(arrival_gap=0.001)
    Engine(model, fused=False, max_slots=3, max_len=110, cuda_graph=graph, bucket=16, max_batched_tokens=8,
           kv_blocks=40, block_size=4).run(reqs)
    check(model, reqs)


def test_engine_reports_inter_token_latency(model):
    reqs = long_requests()
    stats = Engine(model, fused=False, max_slots=3, max_len=110, cuda_graph=False, max_batched_tokens=8).run(reqs)
    assert 0 < stats["itl_p50"] <= stats["itl_p99"] <= stats["itl_max"]


def test_engine_rejects_bad_chunk_and_pool_settings(model):
    with pytest.raises(ValueError):
        Engine(model, fused=False, max_slots=4, max_len=32, cuda_graph=False, max_batched_tokens=4)
    with pytest.raises(ValueError):  # needs ceil((30 + 2 - 1) / 4) = 8 blocks, pool has 5
        Engine(model, fused=False, max_slots=1, max_len=64, cuda_graph=False, kv_blocks=5, block_size=4).run(
            [Request(0, prompt(0, 30), 2)])


# ---- fused steps and the Triton attention kernel ---------------------------------------
from model import FlatMeta, PagedKVCache, SlotKVCache  # noqa: E402
from paged_attention import BLOCK_M, HAS_TRITON  # noqa: E402

needs_triton = pytest.mark.skipif(not (HAS_TRITON and torch.cuda.is_available()), reason="needs triton + CUDA")


def flat_case(cache, seqs, H, D, dtype):
    """Random q for a flat batch; seqs = [(slot, p0, n)]. Fills the cache with random K/V first."""
    torch.manual_seed(1)
    T = sum(n for _, _, n in seqs)
    for layer_k, layer_v in zip(cache.k, cache.v):
        layer_k.normal_(), layer_v.normal_()
    q = torch.randn(T, 3 * H, D, device="cuda", dtype=dtype)[:, :H]  # strided like the real split
    pos, slot, qb, ref, t = [], [], [], [], 0
    for s, p0, n in seqs:
        pos += range(p0, p0 + n)
        slot += [s] * n
        qb += [(s, t + o, min(BLOCK_M, n - o)) for o in range(0, n, BLOCK_M)]
        ref.append((s, t, n, p0))
        t += n
    qb.append((0, 0, 0))  # a padding block must be skipped
    c = lambda xs: torch.tensor(xs, device="cuda")  # noqa: E731
    meta = FlatMeta(c(pos), c(slot), c([b[0] for b in qb]), c([b[1] for b in qb]), c([b[2] for b in qb]),
                    c([0]), "triton", ref)
    return q, meta


def run_kernel_case(dtype, kind, D, H, H_kv):
    from paged_attention import flat_attention_torch, flat_attention_triton
    max_len = 160
    if kind == "slot":
        cache = SlotKVCache(1, 4, H_kv, max_len, D, "cuda", dtype)
    else:
        cache = PagedKVCache(1, 4, H_kv, max_len, D, "cuda", dtype, num_blocks=100, block_size=4)
        perm = torch.randperm(100, device="cuda")[:80] + 1  # scattered, non-contiguous blocks
        cache.block_table[:4, :20] = perm.view(4, 20)
    # decodes at odd positions, a chunk continuing a prompt, a fresh prompt, a 1-token chunk
    seqs = [(0, 37, 1), (1, 3, 1), (2, 20, 45), (3, 0, 33)]
    q, meta = flat_case(cache, seqs, H, D, dtype)
    kc, vc, strides, table, bs = cache.kernel_view(0)
    out = flat_attention_triton(q, kc, vc, strides, table, bs, meta.pos, meta.qb_slot, meta.qb_start, meta.qb_len,
                                group=H // H_kv)
    ref = flat_attention_torch(q, cache, 0, meta.seqs)
    tol = 1e-5 if dtype == torch.float32 else 2e-3 if dtype == torch.float16 else 1.6e-2
    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)


@needs_triton
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("kind", ["slot", "paged"])
@pytest.mark.parametrize("D", [8, 64])
def test_triton_kernel_matches_torch(dtype, kind, D):
    run_kernel_case(dtype, kind, D, H=3, H_kv=3)


@needs_triton
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("kind", ["slot", "paged"])
@pytest.mark.parametrize("H,H_kv", [(4, 2), (9, 3), (14, 2), (15, 5), (16, 2), (32, 4), (7, 1)])
@pytest.mark.parametrize("D", [64, 128])
def test_triton_kernel_gqa(dtype, kind, H, H_kv, D):
    """Grouped-query attention: groups 2, 3, 7, 8; odd head counts; head_dim 64 and 128."""
    run_kernel_case(dtype, kind, D, H, H_kv)


def fused_backends(model):
    out = ["torch"]
    if dev(model).type == "cuda" and HAS_TRITON:
        out.append("triton")
    return out


@pytest.mark.parametrize("policy", ["continuous", "static"])
@pytest.mark.parametrize("budget", [None, 4, 7, 16, 64])
@pytest.mark.parametrize("paged", [False, True])
def test_fused_matches_alone(model, policy, budget, paged):
    for backend in fused_backends(model):
        for graph in ([False, True] if backend == "triton" else [False]):
            reqs = long_requests(arrival_gap=0.0005)
            kw = dict(kv_blocks=60, block_size=4) if paged else {}
            stats = Engine(model, max_slots=3, max_len=110, policy=policy, cuda_graph=graph, fused=True,
                           attn_backend=backend, max_batched_tokens=budget, **kw).run(reqs)
            for r in reqs:
                assert r.tokens == alone(model, r.prompt_ids, r.max_new_tokens), \
                    f"request {r.rid} ({backend}, graph={graph})"
            if budget is not None and budget < max(PLEN):
                assert stats["prefill_passes"] > 1


def test_fused_small_pool_and_one_token_outputs(model):
    reqs = [Request(i, prompt(i, p), n) for i, (p, n) in enumerate(zip(PLEN, [1, 3, 1, 8, 1, 2, 5]))]
    for backend in fused_backends(model):
        for r in reqs:
            r.tokens = []
        Engine(model, max_slots=4, max_len=110, cuda_graph=backend == "triton", fused=True,
               attn_backend=backend, max_batched_tokens=10, kv_blocks=14, block_size=4).run(reqs)
        for r in reqs:
            assert r.tokens == alone(model, r.prompt_ids, r.max_new_tokens), f"request {r.rid} ({backend})"


def test_fused_rejects_bad_backend(model):
    with pytest.raises(ValueError):
        Engine(model, max_slots=2, max_len=32, cuda_graph=False, fused=True, attn_backend="flash")
    if dev(model).type == "cpu":
        with pytest.raises(ValueError):
            Engine(model, max_slots=2, max_len=32, cuda_graph=False, fused=True, attn_backend="triton")


def test_fused_is_the_default_with_triton_on_cuda(model):
    eng = Engine(model, max_slots=2, max_len=32, cuda_graph=False)
    assert eng.fused == (dev(model).type == "cuda" and HAS_TRITON)


def test_fused_step_size_ignores_idle_slots(model):
    """Graph buckets and their query-block / logit rows depend on tokens, not max_slots."""
    small = Engine(model, max_slots=2, max_len=32, cuda_graph=False, fused=True, attn_backend="torch")
    big = Engine(model, max_slots=64, max_len=32, cuda_graph=False, fused=True, attn_backend="torch")
    assert small._flat_buckets() == big._flat_buckets()
    assert big._bucket_shape(4) == (1 + 4, 4)


# ---- Llama-style model against HuggingFace ---------------------------------------------
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n_head,n_kv_head,tied", [(4, 2, False), (4, 4, True), (6, 1, False)])
def test_llama_matches_hf(device, n_head, n_kv_head, tied):
    """Same random weights in HF's LlamaForCausalLM and ours: logits agree in fp32, for a
    plain prompt, a cached decode, and a left-padded batch (RoPE positions from the mask)."""
    hf = tiny_hf_llama(n_head, n_kv_head, tied).to(device)
    ours = llama_from_hf(hf)
    ids = torch.tensor([prompt(3, 20)], device=device)
    with torch.no_grad():
        torch.testing.assert_close(ours(ids), hf(ids).logits, atol=1e-4, rtol=1e-4)
        am = torch.ones(2, 20, dtype=torch.long, device=device)
        am[1, :7] = 0
        batch = torch.cat([ids, ids])
        pos = (am.cumsum(-1) - 1).clamp(min=0)
        ref = hf(batch, attention_mask=am, position_ids=pos).logits
        got = ours(batch, attention_mask=am)
        torch.testing.assert_close(got[am.bool()], ref[am.bool()], atol=1e-4, rtol=1e-4)
    assert generate_cached(ours, ids, 15).tolist() == generate_naive(ours, ids, 15).tolist()
    hf_out = hf.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=15, do_sample=False,
                         min_new_tokens=15, pad_token_id=0)
    assert generate_cached(ours, ids, 15).tolist() == hf_out.tolist()


def test_llama_keeps_rope_frequencies_fp32():
    m = llama_from_hf(tiny_hf_llama()).half()
    assert m.inv_freq.dtype == torch.float32 and m.embed_tokens.weight.dtype == torch.float16


def test_llama_rejects_unsupported_configs():
    from model import llama_config_from_hf
    hf = tiny_hf_llama()
    hf.config.rope_parameters = {"rope_type": "llama3", "rope_theta": 5e5, "factor": 32.0}
    with pytest.raises(NotImplementedError):
        llama_config_from_hf(hf.config)
