"""Attention over a flat batch of tokens that reads keys/values straight from the KV cache.

The fused engine step packs every sequence's new tokens into one flat batch of
T tokens: one token per decoding request plus prompt chunks of any length. Each
token attends causally to its own sequence's cached keys (positions 0..pos).

Both KV caches are described the same way, as blocks addressed through a block
table, so one kernel serves both:
  * PagedKVCache: pool (blocks, block_size, H, D), block_table[slot, j] = block id.
  * SlotKVCache:  buffer (slots, H, max_len, D) is one block of max_len
    positions per slot, with block_table[slot, 0] = slot.
A key's address is  block * stride_block + offset * stride_offset + head * stride_head,
with block = block_table[slot, pos // block_size], offset = pos % block_size.

The Triton kernel follows the design of vLLM's unified Triton attention: one
program per (query block, head); a query block holds up to BLOCK_M tokens of a
single sequence. With grouped-query attention, query head h reads key/value head
h // group (the simple mapping: each key block is read once per query head, not
once per group). It walks that sequence's keys BLOCK_N at a time through the
block table, with an online softmax (FlashAttention style), so nothing is
gathered into a temporary copy. The loop bound is read from GPU memory, so the
launch never depends on sequence lengths and CUDA graphs can capture it.

flat_attention_torch is the same computation in plain PyTorch (one SDPA call per
sequence); it is the CPU path and the reference the kernel is tested against.
"""
import math
import os

import torch
import torch.nn.functional as F

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")  # keep Triton's current default, silence its warning
try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # CPU-only installs: the engine falls back to flat_attention_torch
    HAS_TRITON = False

BLOCK_M = 16  # query rows per program (tl.dot needs >= 16)
BLOCK_N = 32  # keys per inner-loop iteration

if HAS_TRITON:

    @triton.jit
    def _flat_paged_attention_kernel(
        Q, K, V, O, BT, POS, QB_SLOT, QB_START, QB_LEN,
        sq_t, sq_h, so_t, so_h, sk_b, sk_o, sk_h, s_bt, qk_scale,
        BS: tl.constexpr, D: tl.constexpr, D_PAD: tl.constexpr, GROUP: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, IEEE: tl.constexpr,
    ):
        qb = tl.program_id(0)
        h = tl.program_id(1)  # query head
        kv_h = h // GROUP  # its key/value head: KV head j serves query heads j*G .. j*G+G-1 (HF layout)
        n = tl.load(QB_LEN + qb)
        if n == 0:  # padding query block (CUDA-graph buckets are padded)
            return
        slot = tl.load(QB_SLOT + qb)
        start = tl.load(QB_START + qb)
        rows = tl.arange(0, BLOCK_M)
        rmask = rows < n
        d = tl.arange(0, D_PAD)
        dmask = d < D
        qpos = tl.load(POS + start + rows, mask=rmask, other=0)  # absolute position of each query
        q = tl.load(Q + (start + rows)[:, None] * sq_t + h * sq_h + d[None, :],
                    mask=rmask[:, None] & dmask[None, :], other=0.0)
        kv_end = tl.max(qpos, axis=0) + 1  # causal: no row needs keys past its own position

        m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_M], tl.float32)
        acc = tl.zeros([BLOCK_M, D_PAD], tl.float32)
        for n0 in range(0, kv_end, BLOCK_N):
            kp = n0 + tl.arange(0, BLOCK_N)
            kmask = kp < kv_end
            blk = tl.load(BT + slot * s_bt + kp // BS, mask=kmask, other=0)
            base = blk * sk_b + (kp % BS) * sk_o + kv_h * sk_h
            lmask = kmask[:, None] & dmask[None, :]
            k = tl.load(K + base[:, None] + d[None, :], mask=lmask, other=0.0)
            v = tl.load(V + base[:, None] + d[None, :], mask=lmask, other=0.0)
            if IEEE:  # fp32 model: exact fp32 math (tl.dot would default to TF32)
                s = tl.dot(q, tl.trans(k), input_precision="ieee")
            else:
                s = tl.dot(q, tl.trans(k))
            s = s * qk_scale  # scale includes log2(e): softmax in base 2
            s = tl.where(kp[None, :] <= qpos[:, None], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, axis=1))  # key 0 is always visible: m_new is finite
            p = tl.exp2(s - m_new[:, None])
            alpha = tl.exp2(m_i - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            if IEEE:
                acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
            else:
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new
        out = acc / l_i[:, None]
        tl.store(O + (start + rows)[:, None] * so_t + h * so_h + d[None, :],
                 out.to(O.dtype.element_ty), mask=rmask[:, None] & dmask[None, :])


def flat_attention_triton(q, k_cache, v_cache, strides, block_table, block_size, pos, qb_slot, qb_start, qb_len,
                          group=1):
    """q: (T, H, D) (last dim contiguous). k_cache/v_cache: the layer's cache tensors, holding
    H / group key/value heads; strides = (block, offset, head) in elements. pos: (T,) absolute positions.
    qb_slot / qb_start / qb_len: (NQB,) query blocks (slot, first token, rows; rows=0 = padding).
    Returns (T, H, D); rows of padding tokens are zero."""
    T, H, D = q.shape
    o = torch.zeros(T, H, D, device=q.device, dtype=q.dtype)
    grid = (qb_slot.numel(), H)
    _flat_paged_attention_kernel[grid](
        q, k_cache, v_cache, o, block_table, pos, qb_slot, qb_start, qb_len,
        q.stride(0), q.stride(1), o.stride(0), o.stride(1), *strides, block_table.stride(0),
        (1.0 / math.sqrt(D)) * 1.4426950408889634,
        BS=block_size, D=D, D_PAD=max(16, triton.next_power_of_2(D)), GROUP=group,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, IEEE=q.dtype == torch.float32,
    )
    return o


def flat_attention_torch(q, cache, layer, seqs):
    """Reference: seqs is a CPU list of (slot, first token index, n tokens, first position).
    The cache may hold fewer key/value heads than q has heads (grouped-query attention)."""
    out = torch.zeros_like(q)
    for slot, st, n, p0 in seqs:
        k, v = cache.read_seq(layer, slot, p0 + n)  # (H, p0+n, D)
        qq = q[st : st + n].transpose(0, 1)  # (H, n, D)
        mask = torch.arange(p0 + n, device=q.device)[None, :] <= (p0 + torch.arange(n, device=q.device))[:, None]
        out[st : st + n] = F.scaled_dot_product_attention(
            qq, k, v, attn_mask=mask, enable_gqa=k.size(0) != qq.size(0)).transpose(0, 1)
    return out
