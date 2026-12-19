"""GPT-2 and Llama-style models written from scratch, with KV caches.

Everything in here is plain PyTorch ops on purpose: the point of the project is
that you understand (and can later optimize) every line of the forward pass.

Both models share the generation entry points in CausalLM (forward, prefill_slots,
decode_slots, forward_flat); they differ only in their blocks, how tokens are
embedded and how positions enter (GPT-2: a learned table; Llama: rotary embeddings).
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from paged_attention import flat_attention_torch, flat_attention_triton


@dataclass
class FlatMeta:
    """Describes a flat batch of T tokens drawn from several sequences.

    pos, tok_slot: (T,) each token's absolute position and slot (where its K/V goes).
    qb_slot, qb_start, qb_len: (NQB,) query blocks for the Triton kernel; each covers
    up to BLOCK_M consecutive tokens of one sequence (qb_len = 0: padding).
    logit_idx: (L,) tokens whose logits are needed (the last token of each sequence).
    backend: "triton" or "torch"; seqs: CPU list of (slot, first token, n, first pos),
    used only by the torch backend.
    """
    pos: torch.Tensor
    tok_slot: torch.Tensor
    qb_slot: torch.Tensor
    qb_start: torch.Tensor
    qb_len: torch.Tensor
    logit_idx: torch.Tensor
    backend: str = "torch"
    seqs: list = None


@dataclass
class GPT2Config:
    vocab_size: int = 50257
    n_ctx: int = 1024
    n_embd: int = 768
    n_head: int = 12
    n_layer: int = 12

    @property
    def n_kv_head(self) -> int:  # every query head has its own key/value head
        return self.n_head

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head


@dataclass
class LlamaConfig:
    """A Llama-style decoder (Llama 2, TinyLlama, SmolLM2). Defaults: TinyLlama 1.1B."""
    vocab_size: int = 32000
    n_ctx: int = 2048  # max_position_embeddings
    n_embd: int = 2048
    n_head: int = 32
    n_kv_head: int = 4  # grouped-query attention: n_head / n_kv_head query heads share one K/V head
    head_dim: int = 64
    n_layer: int = 22
    intermediate_size: int = 5632
    rms_eps: float = 1e-5
    rope_theta: float = 10000.0
    tie_embeddings: bool = False
    qkv_bias: bool = False  # bias on Q/K/V only (Qwen2.5); HF Llama's attention_bias also biases o_proj


class KVCache:
    """Stores the keys/values of every layer so past tokens are never recomputed.

    Each tensor has shape (batch, n_head, seq_len, head_dim) and grows along
    dim=2 every time new tokens are appended.
    """

    def __init__(self, n_layer: int):
        self.k = [None] * n_layer
        self.v = [None] * n_layer

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        if self.k[layer] is None:
            self.k[layer], self.v[layer] = k, v
        else:
            self.k[layer] = torch.cat([self.k[layer], k], dim=2)
            self.v[layer] = torch.cat([self.v[layer], v], dim=2)
        return self.k[layer], self.v[layer]

    @property
    def seq_len(self) -> int:
        return 0 if self.k[0] is None else self.k[0].size(2)

    def advance(self, n: int):  # grows by itself in update(); nothing to do
        pass


class StaticKVCache:
    """Preallocated cache: one big buffer per layer, written in place.

    No torch.cat and no reallocation per step. Buffers have shape
    (batch, n_head, max_len, head_dim); `length` says how much is filled.
    """

    def __init__(self, n_layer, batch, n_head, max_len, head_dim, device, dtype):
        shape = (batch, n_head, max_len, head_dim)
        self.k = [torch.empty(shape, device=device, dtype=dtype) for _ in range(n_layer)]
        self.v = [torch.empty(shape, device=device, dtype=dtype) for _ in range(n_layer)]
        self.length = 0
        self.max_len = max_len

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        T, s = k.size(2), self.length
        assert s + T <= self.max_len, "static cache is full"
        self.k[layer][:, :, s : s + T] = k
        self.v[layer][:, :, s : s + T] = v
        return self.k[layer][:, :, : s + T], self.v[layer][:, :, : s + T]

    @property
    def seq_len(self) -> int:
        return self.length

    def advance(self, n: int):  # called once per forward, after all layers wrote
        self.length += n


class SlotKVCache:
    """Cache for continuous batching: one independent sequence per slot.

    Unlike StaticKVCache (one shared length), every slot has its own length in
    `lens`, so slots can hold sequences at different points and be refilled
    with a new request the moment the old one finishes.
    Buffers are zero-initialised: masked-out positions must hold finite values.

    Two write modes:
      * prefill (`prefill` is set to (slots, pos, kv_len)): k, v are (n, H, T, D)
        for n prompt chunks. Row i is written into slot slots[i] at positions
        pos[i] (pos=None means 0..T-1). With kv_len=None the chunks are whole
        prompts and attend only to themselves; otherwise each row attends over
        the first kv_len cached positions of its slot (earlier chunks + this one).
      * decode: k, v are (slots, H, 1, D); slot i writes at position lens[i].
        Every index lives on the GPU, so a CUDA graph can capture this step.
    """

    def __init__(self, n_layer, slots, n_head, max_len, head_dim, device, dtype):
        shape = (slots, n_head, max_len, head_dim)
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(n_layer)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(n_layer)]
        self.lens = torch.zeros(slots, dtype=torch.long, device=device)  # tokens cached per slot
        self.slot_idx = torch.arange(slots, device=device)
        self.kv_len = 1  # how many key positions this decode step attends over
        self.max_len = max_len
        self.prefill = None

    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v)

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        if self.prefill is not None:
            slots, pos, kv_len = self.prefill
            if pos is None:  # whole prompts from position 0: plain slice write
                T = k.size(2)
                self.k[layer][slots, :, :T] = k
                self.v[layer][slots, :, :T] = v
            else:  # (n, T, H, D) at [slot, :, position]
                self.k[layer][slots[:, None], :, pos] = k.transpose(1, 2)
                self.v[layer][slots[:, None], :, pos] = v.transpose(1, 2)
            if kv_len is None:  # prompts attend only to themselves
                return k, v
            return self.k[layer][slots, :, :kv_len], self.v[layer][slots, :, :kv_len]
        self.k[layer][self.slot_idx, :, self.lens] = k[:, :, 0]  # each slot writes at its own position
        self.v[layer][self.slot_idx, :, self.lens] = v[:, :, 0]
        return self.k[layer][:, :, : self.kv_len], self.v[layer][:, :, : self.kv_len]

    # ---- flat (fused) batches: see paged_attention.py ----
    def write_flat(self, layer, slot, pos, k, v):
        """slot, pos: (T,); k, v: (T, H, D)."""
        self.k[layer][slot, :, pos] = k
        self.v[layer][slot, :, pos] = v

    def read_seq(self, layer, slot, n):
        return self.k[layer][slot, :, :n], self.v[layer][slot, :, :n]

    def kernel_view(self, layer):
        """Each slot is one block of max_len positions: block_table[slot, 0] = slot."""
        if not hasattr(self, "flat_table"):
            self.flat_table = self.slot_idx[:, None].clone()
        k = self.k[layer]
        return k, self.v[layer], (k.stride(0), k.stride(2), k.stride(1)), self.flat_table, self.max_len

    def pad_target(self, slots):
        # Padding tokens write here. A request never writes or reads position
        # max_len - 1 (prompt + max_new_tokens <= max_len), so this is never read.
        return 0, self.max_len - 1


class PagedKVCache:
    """Paged cache: keys/values live in fixed-size blocks drawn from one shared pool.

    Instead of reserving max_len positions per slot, each sequence gets only the
    blocks it needs; `block_table[slot, j]` is the pool block holding the slot's
    positions j*block_size .. (j+1)*block_size - 1. Block 0 is a reserved "null"
    block: unused table entries point to it, so every gather stays in bounds and
    stray writes (padding, idle slots) land somewhere harmless. Positions read
    from it are always masked out.

    Pool layout is (blocks, block_size, H, D) so a gather of a slot's blocks
    reshapes to (n, positions, H, D) without a copy. Same interface as
    SlotKVCache; the engine owns block allocation and fills `block_table`.
    All indexing happens on the GPU, so the decode step is CUDA-graph capturable.
    """

    def __init__(self, n_layer, slots, n_head, max_len, head_dim, device, dtype, num_blocks, block_size):
        shape = (num_blocks + 1, block_size, n_head, head_dim)  # +1: block 0 is the null block
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(n_layer)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(n_layer)]
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.max_blocks = -(-max_len // block_size)
        # one extra all-null row: the target of padding tokens in fused batches
        self.block_table = torch.zeros(slots + 1, self.max_blocks, dtype=torch.long, device=device)
        self.lens = torch.zeros(slots, dtype=torch.long, device=device)
        self.slot_idx = torch.arange(slots, device=device)
        self.kv_len = 1
        self.max_len = max_len
        self.prefill = None

    def bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.k + self.v)

    def _write(self, layer, slots, pos, k, v):
        """slots (n,), pos (n, T) absolute positions, k/v (n, H, T, D)."""
        blk = self.block_table[slots[:, None], pos // self.block_size]
        off = pos % self.block_size
        self.k[layer][blk, off] = k.transpose(1, 2)  # (n, T, H, D)
        self.v[layer][blk, off] = v.transpose(1, 2)

    def _read(self, layer, slots, kv_len):
        """First kv_len positions of each slot as (n, H, kv_len, D)."""
        nb = -(-kv_len // self.block_size)
        blk = self.block_table[slots, :nb]  # (n, nb)
        n = blk.size(0)
        k = self.k[layer][blk].view(n, nb * self.block_size, *self.k[layer].shape[2:])
        v = self.v[layer][blk].view(n, nb * self.block_size, *self.v[layer].shape[2:])
        return k[:, :kv_len].transpose(1, 2), v[:, :kv_len].transpose(1, 2)

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        if self.prefill is not None:
            slots, pos, kv_len = self.prefill
            if pos is None:
                pos = torch.arange(k.size(2), device=k.device)[None].expand(k.size(0), -1)
            self._write(layer, slots, pos, k, v)
            if kv_len is None:
                return k, v
            return self._read(layer, slots, kv_len)
        self._write(layer, self.slot_idx, self.lens[:, None], k, v)
        return self._read(layer, self.slot_idx, self.kv_len)

    # ---- flat (fused) batches: see paged_attention.py ----
    def write_flat(self, layer, slot, pos, k, v):
        """slot, pos: (T,); k, v: (T, H, D)."""
        blk = self.block_table[slot, pos // self.block_size]
        off = pos % self.block_size
        self.k[layer][blk, off] = k
        self.v[layer][blk, off] = v

    def read_seq(self, layer, slot, n):
        k, v = self._read(layer, torch.tensor([slot], device=self.lens.device), n)
        return k[0], v[0]

    def kernel_view(self, layer):
        k = self.k[layer]
        return k, self.v[layer], (k.stride(0), k.stride(1), k.stride(2)), self.block_table, self.block_size

    def pad_target(self, slots):
        return slots, 0  # the extra block-table row: all entries point to the null block


def flat_attend(q, layer_idx, cache, meta, group=1):
    """Attention for a flat batch whose keys/values are already in the cache.
    q: (T, H, D); group: query heads per key/value head. Returns (T, H, D)."""
    if meta.backend == "triton":
        kc, vc, strides, table, bs = cache.kernel_view(layer_idx)
        return flat_attention_triton(q, kc, vc, strides, table, bs, meta.pos,
                                     meta.qb_slot, meta.qb_start, meta.qb_len, group)
    return flat_attention_torch(q, cache, layer_idx, meta.seqs)


class Attention(nn.Module):
    def __init__(self, cfg: GPT2Config):
        super().__init__()
        self.n_head = cfg.n_head
        self.c_attn = nn.Linear(cfg.n_embd, 3 * cfg.n_embd)
        self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd)

    def forward(self, x, layer_idx: int, cache=None, mask=None, causal=False, rope=None):
        B, T, C = x.shape
        H = self.n_head
        q, k, v = self.c_attn(x).split(C, dim=2)
        # (B, T, C) -> (B, H, T, head_dim)
        q = q.view(B, T, H, C // H).transpose(1, 2)
        k = k.view(B, T, H, C // H).transpose(1, 2)
        v = v.view(B, T, H, C // H).transpose(1, 2)

        if cache is not None:
            k, v = cache.update(layer_idx, k, v)  # k, v now cover past + new tokens

        # mask: bool, True = this query may attend to this key. Shape (B|1, 1, T, S).
        # Without an explicit mask SDPA may pick its fastest (flash) kernel.
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(out)

    def forward_flat(self, x, layer_idx: int, cache, meta, rope=None):
        """x: (T, C), a flat batch of tokens from many sequences (see FlatMeta)."""
        T, C = x.shape
        H = self.n_head
        q, k, v = self.c_attn(x).split(C, dim=1)
        q, k, v = q.view(T, H, C // H), k.view(T, H, C // H), v.view(T, H, C // H)
        cache.write_flat(layer_idx, meta.tok_slot, meta.pos, k, v)  # write first: tokens attend to themselves
        return self.c_proj(flat_attend(q, layer_idx, cache, meta).reshape(T, C))


class MLP(nn.Module):
    def __init__(self, cfg: GPT2Config):
        super().__init__()
        self.c_fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.c_proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd)

    def forward(self, x):
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, cfg: GPT2Config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(cfg.n_embd, eps=1e-5)
        self.attn = Attention(cfg)
        self.ln_2 = nn.LayerNorm(cfg.n_embd, eps=1e-5)
        self.mlp = MLP(cfg)

    def forward(self, x, layer_idx: int, cache=None, mask=None, causal=False, rope=None):
        x = x + self.attn(self.ln_1(x), layer_idx, cache, mask, causal)
        x = x + self.mlp(self.ln_2(x))
        return x

    def forward_flat(self, x, layer_idx: int, cache, meta, rope=None):
        x = x + self.attn.forward_flat(self.ln_1(x), layer_idx, cache, meta)
        return x + self.mlp(self.ln_2(x))


class CausalLM(nn.Module):
    """Generation entry points shared by every model. A subclass provides:
      h            the transformer blocks; each has forward(x, i, cache, mask, causal, rope)
                   and forward_flat(x, i, cache, meta, rope)
      embed(ids, pos) -> x      token (and, for GPT-2, position) embeddings
      rope(pos)                 per-layer position input (None for GPT-2)
      head(x) -> logits         final norm and output projection
    pos is any shape of absolute positions matching ids: (T,), (B, T) or (B, 1).
    """

    def _blocks(self, x, pos, cache, mask=None, causal=False):
        rope = self.rope(pos)
        for i, block in enumerate(self.h):
            x = block(x, i, cache, mask, causal, rope)
        return x

    def rope(self, pos):
        return None

    def forward(self, idx, cache=None, attention_mask=None, position_ids=None):
        """idx: (B, T) token ids -> logits (B, T, vocab).

        attention_mask: optional (B, past+T) tensor of 1 (real token) / 0 (padding),
        covering cached tokens AND the new ones. Used for left-padded batches.
        """
        B, T = idx.shape
        past = cache.seq_len if cache is not None else 0
        S = past + T
        assert S <= self.cfg.n_ctx, "sequence longer than context window"
        dev = idx.device

        if position_ids is None:
            if attention_mask is None:
                position_ids = torch.arange(past, S, device=dev)
            else:  # position = number of real tokens before this one
                position_ids = (attention_mask.long().cumsum(-1) - 1).clamp(min=0)[:, past:]

        # Only build a mask when one is needed: an explicit mask rules out
        # SDPA's flash kernel and costs several small kernel launches.
        mask, causal = None, False
        if attention_mask is None and T == 1:
            pass  # one new query may attend to every cached key
        elif attention_mask is None and past == 0:
            causal = True  # plain prompt: SDPA's built-in causal masking
        else:
            # Causal mask (T, S): query i sits at absolute position S-T+i.
            mask = torch.ones(T, S, dtype=torch.bool, device=dev).tril(diagonal=S - T)[None, None]
            if attention_mask is not None:
                mask = mask & attention_mask.bool()[:, None, None, :]
                # Let every position see itself so a padding row is never fully masked
                # (an all-masked row would produce NaNs).
                diag = torch.zeros(T, S, dtype=torch.bool, device=dev)
                diag[torch.arange(T, device=dev), torch.arange(T, device=dev) + (S - T)] = True
                mask = mask | diag[None, None]

        x = self._blocks(self.embed(idx, position_ids), position_ids, cache, mask, causal)
        if cache is not None:
            cache.advance(T)
        return self.head(x)

    def prefill_slots(self, ids, prompt_lens, cache, slots, starts=None, kv_len=None):
        """Prefill several prompts (or prompt chunks) in one pass, writing KV straight into `slots`.

        ids: (n, T) RIGHT-padded token chunks; prompt_lens: (n,) real chunk lengths;
        slots: (n,) target slot of each chunk (all on the model's device).
        starts: None for whole prompts from position 0, else (n,) the position of
        each chunk's first token; earlier positions must already be in the cache
        (chunked prefill). kv_len (int, with starts) = max(starts + prompt_lens).
        Right padding keeps every real token at its natural position, and the
        padded keys land at or past the chunk's end, where nothing reads them
        before they are overwritten.
        Returns the logits of each chunk's last real token: (n, vocab).
        """
        n, T = ids.shape
        assert T <= cache.max_len and T <= self.cfg.n_ctx, "prompt longer than cache / context"
        dev = ids.device
        ar = torch.arange(T, device=dev)
        if starts is None:
            pos, write_pos = ar, None
            if n == 1:
                mask, causal = None, True  # no padding: fused causal kernel
            else:
                causal = False
                key_ok = ar[None, :] < prompt_lens[:, None]  # (n, T)
                # a padded query row still sees key 0, so no row is ever fully masked
                mask = torch.ones(T, T, dtype=torch.bool, device=dev).tril()[None, None] & key_ok[:, None, None, :]
        else:
            causal = False
            qpos = starts[:, None] + ar  # (n, T) absolute position of every query
            # Padding past the end of the cache is clamped onto its last position, which a
            # real token of this chunk never occupies (requests leave room for >= 1 new token).
            pos = write_pos = qpos.clamp(max=cache.max_len - 1)
            # query at position p sees keys 0..p: earlier chunks (already cached) and itself
            mask = (torch.arange(kv_len, device=dev)[None, None, :] <= qpos[:, :, None])[:, None]
        cache.prefill = (slots, write_pos, None if starts is None else kv_len)
        try:
            x = self._blocks(self.embed(ids, pos), pos, cache, mask, causal)
        finally:
            cache.prefill = None
        cache.lens[slots] = prompt_lens if starts is None else starts + prompt_lens
        x = x[torch.arange(n, device=dev), prompt_lens - 1]  # only the last real token needs logits
        return self.head(x)

    def decode_slots(self, tokens, cache, kv_len: int):
        """One decode step for every slot at once (continuous batching).

        tokens: (slots, 1) the last token of each slot's sequence.
        cache.lens[i] is that token's position. Returns logits (slots, vocab).
        Shapes depend only on (slots, kv_len), so a CUDA graph can capture it.
        """
        assert kv_len <= min(cache.max_len, self.cfg.n_ctx), "sequence longer than cache / context"
        dev = tokens.device
        cache.kv_len = kv_len
        # slot i may attend to keys 0..lens[i] (its own new key is written at lens[i])
        mask = (torch.arange(kv_len, device=dev)[None, :] <= cache.lens[:, None])[:, None, None, :]
        pos = cache.lens[:, None]
        x = self._blocks(self.embed(tokens, pos), pos, cache, mask)
        return self.head(x)[:, 0, :]

    def forward_flat(self, ids, cache, meta):
        """One pass over a flat batch: decode tokens and prompt chunks of many sequences.

        ids: (T,) token ids; meta (FlatMeta) gives each token's position and slot and
        the query blocks for attention. Keys/values of every token are written to the
        cache. Returns logits (L, vocab) for the tokens listed in meta.logit_idx.
        """
        x = self.embed(ids, meta.pos)
        rope = self.rope(meta.pos)
        for i, block in enumerate(self.h):
            x = block.forward_flat(x, i, cache, meta, rope)
        return self.head(x[meta.logit_idx])


class GPT2(CausalLM):
    def __init__(self, cfg: GPT2Config = GPT2Config()):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)  # token embeddings
        self.wpe = nn.Embedding(cfg.n_ctx, cfg.n_embd)  # position embeddings
        self.h = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd, eps=1e-5)

    def embed(self, ids, pos):
        return self.wte(ids) + self.wpe(pos)

    def head(self, x):
        return F.linear(self.ln_f(x), self.wte.weight)  # lm_head is tied to wte


# ---- Llama-style models ----------------------------------------------------------------
class RMSNorm(nn.Module):
    """x / rms(x) * weight. Computed in fp32 and cast back BEFORE the weight multiply,
    in the same order as HuggingFace, so fp16/bf16 results match it."""

    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dt)


def rotate_half(x):
    """Pairs dimension i with i + D/2 (HF's layout, not interleaved pairs)."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x, cos, sin):
    """x: (..., T, heads, D); cos, sin: (..., T, 1, D)."""
    return x * cos + rotate_half(x) * sin


class LlamaAttention(nn.Module):
    def __init__(self, cfg: LlamaConfig):
        super().__init__()
        self.n_head, self.n_kv_head, self.head_dim = cfg.n_head, cfg.n_kv_head, cfg.head_dim
        q, kv = cfg.n_head * cfg.head_dim, cfg.n_kv_head * cfg.head_dim
        self.sizes = (q, kv, kv)
        self.qkv = nn.Linear(cfg.n_embd, q + 2 * kv, bias=cfg.qkv_bias)  # q_proj, k_proj, v_proj fused
        self.o_proj = nn.Linear(q, cfg.n_embd, bias=False)

    def _qkv(self, x, rope):
        """x: (..., T, C) -> q (..., T, H, D), k and v (..., T, H_kv, D); RoPE applied to q, k."""
        q, k, v = self.qkv(x).split(self.sizes, dim=-1)
        q = q.unflatten(-1, (self.n_head, self.head_dim))
        k = k.unflatten(-1, (self.n_kv_head, self.head_dim))
        v = v.unflatten(-1, (self.n_kv_head, self.head_dim))
        cos, sin = rope
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v

    def forward(self, x, layer_idx: int, cache=None, mask=None, causal=False, rope=None):
        B, T, _ = x.shape
        q, k, v = (t.transpose(1, 2) for t in self._qkv(x, rope))  # (B, heads, T, D)
        if cache is not None:
            k, v = cache.update(layer_idx, k, v)  # keys are cached already rotated
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal,
                                             enable_gqa=self.n_kv_head != self.n_head)
        return self.o_proj(out.transpose(1, 2).reshape(B, T, -1))

    def forward_flat(self, x, layer_idx: int, cache, meta, rope):
        T = x.size(0)
        q, k, v = self._qkv(x, rope)  # (T, heads, D)
        cache.write_flat(layer_idx, meta.tok_slot, meta.pos, k, v)
        out = flat_attend(q, layer_idx, cache, meta, self.n_head // self.n_kv_head)
        return self.o_proj(out.reshape(T, -1))


class SwiGLU(nn.Module):
    def __init__(self, cfg: LlamaConfig):
        super().__init__()
        self.gate_up = nn.Linear(cfg.n_embd, 2 * cfg.intermediate_size, bias=False)  # gate_proj, up_proj fused
        self.down = nn.Linear(cfg.intermediate_size, cfg.n_embd, bias=False)

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class LlamaBlock(nn.Module):
    def __init__(self, cfg: LlamaConfig):
        super().__init__()
        self.norm_1 = RMSNorm(cfg.n_embd, cfg.rms_eps)
        self.attn = LlamaAttention(cfg)
        self.norm_2 = RMSNorm(cfg.n_embd, cfg.rms_eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, x, layer_idx: int, cache=None, mask=None, causal=False, rope=None):
        x = x + self.attn(self.norm_1(x), layer_idx, cache, mask, causal, rope)
        return x + self.mlp(self.norm_2(x))

    def forward_flat(self, x, layer_idx: int, cache, meta, rope):
        x = x + self.attn.forward_flat(self.norm_1(x), layer_idx, cache, meta, rope)
        return x + self.mlp(self.norm_2(x))


class Llama(CausalLM):
    def __init__(self, cfg: LlamaConfig = LlamaConfig()):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.h = nn.ModuleList([LlamaBlock(cfg) for _ in range(cfg.n_layer)])
        self.norm = RMSNorm(cfg.n_embd, cfg.rms_eps)
        self.lm_head = None if cfg.tie_embeddings else nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # RoPE inverse frequencies: a plain attribute, not a buffer, so model.to(dtype) never
        # rounds them (they must stay fp32); _apply below moves them with the parameters.
        self.inv_freq = self.inv_freq_of(cfg)

    @staticmethod
    def inv_freq_of(cfg):
        return 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float) / cfg.head_dim))

    def _apply(self, fn, *args, **kwargs):
        super()._apply(fn, *args, **kwargs)
        self.inv_freq = self.inv_freq.to(self.embed_tokens.weight.device)
        return self

    def embed(self, ids, pos):
        return self.embed_tokens(ids)  # positions enter through RoPE only

    def rope(self, pos):
        """cos, sin for each position, (..., T, 1, D): angles and cos/sin in fp32, then
        cast to the model dtype (HF's order). Computed per step from the positions, which
        are already on the GPU, so CUDA graphs capture it."""
        freqs = pos.float()[..., None] * self.inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        dt = self.embed_tokens.weight.dtype
        return emb.cos().to(dt)[..., None, :], emb.sin().to(dt)[..., None, :]

    def head(self, x):
        w = self.embed_tokens.weight if self.lm_head is None else self.lm_head.weight
        return F.linear(self.norm(x), w)


def load_gpt2(device: str = "cuda", dtype: torch.dtype = torch.float32) -> GPT2:
    """Load the pretrained GPT-2 small weights from HuggingFace into our model."""
    from transformers import GPT2LMHeadModel

    sd = GPT2LMHeadModel.from_pretrained("gpt2").state_dict()

    def g(key: str) -> torch.Tensor:  # key naming differs slightly across versions
        return sd[key] if key in sd else sd["transformer." + key]

    cfg = GPT2Config()
    new = {"wte.weight": g("wte.weight"), "wpe.weight": g("wpe.weight")}
    for i in range(cfg.n_layer):
        p = f"h.{i}."
        for ln in ("ln_1", "ln_2"):
            new[p + ln + ".weight"] = g(p + ln + ".weight")
            new[p + ln + ".bias"] = g(p + ln + ".bias")
        for name in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"):
            # HF stores these as Conv1D (in, out); nn.Linear wants (out, in).
            new[p + name + ".weight"] = g(p + name + ".weight").t().contiguous()
            new[p + name + ".bias"] = g(p + name + ".bias")
    new["ln_f.weight"] = g("ln_f.weight")
    new["ln_f.bias"] = g("ln_f.bias")

    model = GPT2(cfg)
    model.load_state_dict(new)  # strict: any naming mistake fails loudly
    return model.to(device=device, dtype=dtype).eval()


def llama_config_from_hf(c) -> LlamaConfig:
    """Our config from a HuggingFace LlamaConfig. Fails loudly on features we don't implement."""
    if c.model_type != "llama":
        raise NotImplementedError(f"model_type {c.model_type!r}: only plain Llama is supported")
    rope = c.rope_parameters
    if rope.get("rope_type", "default") != "default":
        raise NotImplementedError(f"RoPE scaling {rope['rope_type']!r} is not supported")
    if getattr(c, "mlp_bias", False) or getattr(c, "attention_bias", False):
        raise NotImplementedError("MLP / attention bias is not supported")
    if c.hidden_act != "silu":
        raise NotImplementedError(f"activation {c.hidden_act!r} is not supported")
    return LlamaConfig(
        vocab_size=c.vocab_size, n_ctx=c.max_position_embeddings, n_embd=c.hidden_size,
        n_head=c.num_attention_heads, n_kv_head=c.num_key_value_heads,
        head_dim=getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads,
        n_layer=c.num_hidden_layers, intermediate_size=c.intermediate_size, rms_eps=c.rms_norm_eps,
        rope_theta=rope["rope_theta"], tie_embeddings=c.tie_word_embeddings)


def llama_from_hf(hf) -> Llama:
    """Copy a HuggingFace LlamaForCausalLM's weights into our Llama (on hf's device/dtype).
    HF Llama uses plain nn.Linear, so weights load as they are, no transposes; Q/K/V and
    gate/up are concatenated so each runs as one matmul."""
    cfg = llama_config_from_hf(hf.config)
    sd = dict(hf.state_dict())
    w = sd["model.embed_tokens.weight"]
    if cfg.tie_embeddings:
        sd.pop("lm_head.weight", None)  # the same tensor as the embedding
    new = {"embed_tokens.weight": sd.pop("model.embed_tokens.weight"), "norm.weight": sd.pop("model.norm.weight")}
    if not cfg.tie_embeddings:
        new["lm_head.weight"] = sd.pop("lm_head.weight")
    for i in range(cfg.n_layer):
        p, o = f"model.layers.{i}.", f"h.{i}."
        new[o + "norm_1.weight"] = sd.pop(p + "input_layernorm.weight")
        new[o + "norm_2.weight"] = sd.pop(p + "post_attention_layernorm.weight")
        new[o + "attn.qkv.weight"] = torch.cat([sd.pop(p + f"self_attn.{n}_proj.weight") for n in "qkv"])
        new[o + "attn.o_proj.weight"] = sd.pop(p + "self_attn.o_proj.weight")
        new[o + "mlp.gate_up.weight"] = torch.cat([sd.pop(p + "mlp.gate_proj.weight"), sd.pop(p + "mlp.up_proj.weight")])
        new[o + "mlp.down.weight"] = sd.pop(p + "mlp.down_proj.weight")
    if sd:  # a HF weight we did not use means a feature we would silently ignore
        raise NotImplementedError(f"unsupported weights: {sorted(sd)[:5]}")
    with torch.device("meta"):  # no point initialising weights that are overwritten next
        model = Llama(cfg)
    model.load_state_dict(new, strict=True, assign=True)  # strict: any naming mistake fails loudly
    model.inv_freq = Llama.inv_freq_of(cfg)  # the one made above is on the meta device
    return model.to(device=w.device, dtype=w.dtype).eval()


MODELS = {  # short names for the command line
    "gpt2": "gpt2",
    "smollm2": "HuggingFaceTB/SmolLM2-135M",
    "smollm2-360m": "HuggingFaceTB/SmolLM2-360M",
    "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
}


def cli_settings(argv=None):
    """Model and dtype from the command line: --model NAME (default gpt2), --fp16 / --bf16
    (default fp32). Returns (HF model id, dtype, tag for printing)."""
    import sys

    argv = sys.argv[1:] if argv is None else argv
    name = argv[argv.index("--model") + 1] if "--model" in argv else "gpt2"
    dtype = torch.float16 if "--fp16" in argv else torch.bfloat16 if "--bf16" in argv else torch.float32
    tag = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}[dtype]
    hf_id = MODELS.get(name, name)
    return hf_id, dtype, tag if hf_id == "gpt2" else f"{name} {tag}"


def load_model(name: str = "gpt2", device: str = "cuda", dtype: torch.dtype = torch.float32) -> CausalLM:
    """Our model with pretrained weights: a short name from MODELS or a HF Llama model id."""
    hf_id = MODELS.get(name, name)
    if hf_id == "gpt2":
        return load_gpt2(device, dtype)
    from transformers import AutoModelForCausalLM

    hf = AutoModelForCausalLM.from_pretrained(hf_id, dtype=torch.float32)  # fp32 copy, cast after
    model = llama_from_hf(hf)
    del hf
    return model.to(device=device, dtype=dtype)
