"""Batching engine: continuous or static scheduling over a fixed pool of slots.

On CUDA with Triton installed, every step is a fused pass (see "Fused steps"
below); otherwise the engine falls back to the separate-pass design described
first. A fixed pool of `max_slots` sequence slots. Every step decodes ALL slots in one
forward pass. With policy="continuous", a finished request frees its slot at
once and the next waiting request is prefilled into it, so the batch never
idles waiting for its longest member. policy="static" only admits a new group
when every slot is free, which is what classic static batching does. Both
policies run exactly the same kernels, so comparing them isolates scheduling.

On CUDA the decode step is captured in CUDA graphs (one per attention-length
bucket), which removes the per-kernel launch overhead that dominates small batches.

Chunked prefill (max_batched_tokens): every step spends a token budget, decodes
first (one token per running request), then prompt chunks fill what is left, as
in Sarathi-Serve and vLLM V1. A long prompt is prefilled over several steps and
running requests keep decoding in between, instead of stalling for the whole prompt.

Paged KV cache (kv_blocks): keys/values live in a shared pool of fixed-size
blocks. A request reserves only the blocks it will use, so more requests fit
in the same memory than with one max_len buffer per slot.

Fused steps (the default on CUDA with Triton; fused=True/False to choose): every
step is ONE forward pass over a flat batch of tokens, one per decoding request
plus that step's prompt chunks, as in vLLM V1. Only running requests are in the
batch, so idle slots cost nothing.
Attention runs in a Triton kernel that reads keys/values straight from either
cache (paged_attention.py), so it needs no per-step attention-length buckets and
no gather. Passes are captured in CUDA graphs per token-count bucket, so prefill
work no longer pays its own launch overhead.
"""
import math
import time
from collections import deque
from dataclasses import dataclass, field

import torch

from model import FlatMeta, PagedKVCache, SlotKVCache
from paged_attention import BLOCK_M, HAS_TRITON


@dataclass
class Request:
    rid: int
    prompt_ids: list
    max_new_tokens: int
    arrival: float = 0.0  # seconds after the run starts
    tokens: list = field(default_factory=list)  # generated tokens
    t_first: float = None  # time the first token was produced (seconds after run start)
    t_done: float = None
    t_last: float = None  # time of the latest token (for inter-token latency)


class Engine:
    def __init__(self, model, max_slots: int, max_len: int, policy: str = "continuous",
                 cuda_graph: bool = None, bucket: int = 64, max_batched_tokens: int = None,
                 kv_blocks: int = None, block_size: int = 16, fused: bool = None,
                 attn_backend: str = None):
        """max_batched_tokens: token budget per step (decodes + prefill chunks); None = no
        chunking, every admitted prompt is prefilled whole. kv_blocks: use a paged KV
        cache with this many blocks of block_size positions; None = one max_len buffer
        per slot. fused: run each step as one flat pass (decodes + chunks together); None =
        fused on CUDA when Triton is installed, else separate passes. attn_backend (fused
        only): "triton" or "torch"; default triton on CUDA when installed."""
        cfg = model.cfg
        if max_len > cfg.n_ctx:
            raise ValueError(f"max_len={max_len} exceeds the model's context window ({cfg.n_ctx})")
        if policy not in ("continuous", "static"):
            raise ValueError(f"unknown policy {policy!r}")
        if max_batched_tokens is not None and max_batched_tokens <= max_slots:
            # decodes alone may use max_slots tokens; prefill must always get some of the budget
            raise ValueError(f"max_batched_tokens={max_batched_tokens} must exceed max_slots={max_slots}")
        if kv_blocks is not None and (kv_blocks < 1 or block_size < 1):
            raise ValueError("kv_blocks and block_size must be >= 1")
        self.model = model
        self.S = max_slots
        self.max_len = max_len
        self.policy = policy
        self.max_batched_tokens = max_batched_tokens
        self.paged = kv_blocks is not None
        self.block_size = block_size
        p = next(model.parameters())
        self.device, self.dtype = p.device, p.dtype
        # caches hold the key/value heads only: with grouped-query attention fewer than the query heads
        dims = (cfg.n_layer, max_slots, cfg.n_kv_head, max_len, cfg.head_dim, self.device, self.dtype)
        if self.paged:
            self.cache = PagedKVCache(*dims, num_blocks=kv_blocks, block_size=block_size)
        else:
            self.cache = SlotKVCache(*dims)
        self.cur = torch.zeros(max_slots, 1, dtype=torch.long, device=self.device)  # last token per slot
        self.act = torch.zeros(max_slots, dtype=torch.long, device=self.device)  # 1 = slot is generating
        self.bucket = bucket
        self.graphs = {}  # kv_len bucket -> (CUDAGraph, next-token output tensor)
        if cuda_graph is None:
            cuda_graph = self.device.type == "cuda"
        if fused is None:
            fused = self.device.type == "cuda" and HAS_TRITON
        self.fused = fused
        if fused:
            if attn_backend is None:
                attn_backend = "triton" if self.device.type == "cuda" and HAS_TRITON else "torch"
            if attn_backend not in ("triton", "torch"):
                raise ValueError(f"unknown attn_backend {attn_backend!r}")
            if attn_backend == "triton" and (self.device.type != "cuda" or not HAS_TRITON):
                raise ValueError("attn_backend='triton' needs a CUDA device and triton installed")
            self.backend = attn_backend
            self.cur_flat = torch.zeros(max_slots + 1, dtype=torch.long, device=self.device)  # +1: padding sink
            self.flat_graphs = {}  # token bucket -> (CUDAGraph, input buffer, output tensor)
            # the torch backend loops over sequences in Python, which a graph cannot capture
            if cuda_graph and self.backend == "triton":
                self._capture_flat_graphs()
        elif cuda_graph:
            self._capture_graphs()

    # ---- decode step -----------------------------------------------------------------
    def _step(self, kv_len: int) -> torch.Tensor:
        """Decode every slot once, then advance active slots. Returns next tokens (S,)."""
        nxt = self.model.decode_slots(self.cur, self.cache, kv_len).argmax(dim=-1)
        self.cur.copy_(nxt[:, None])
        self.cache.lens.add_(self.act)
        return nxt

    def _bucket_of(self, kv_len: int) -> int:
        return min(self.max_len, math.ceil(kv_len / self.bucket) * self.bucket)

    @torch.no_grad()
    def _capture_graphs(self):
        """Capture one CUDA graph per kv_len bucket. Run with every slot idle (lens = 0)."""
        self.cache.lens.zero_()
        self.act.zero_()
        sizes = sorted({self._bucket_of(n) for n in range(1, self.max_len + 1)})
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # warm up kernels/cuBLAS outside of capture
            for n in sizes:
                self._step(n)
        torch.cuda.current_stream().wait_stream(side)
        pool = None
        for n in sizes:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                out = self._step(n)
            pool = g.pool()
            self.graphs[n] = (g, out)
        torch.cuda.synchronize()

    def _decode(self, kv_len: int) -> torch.Tensor:
        if self.graphs:
            g, out = self.graphs[self._bucket_of(kv_len)]
            g.replay()
            return out
        return self._step(kv_len)

    # ---- fused step: one flat pass over decodes + prompt chunks ------------------------
    def _flat_buckets(self):
        """Token counts a graph is captured for: powers of two up to 256, then every 128 up
        to the step budget (or 1024 tokens without one). A step is padded to the smallest
        bucket that fits: by at most 2x when small, by < 128 tokens when large. Buckets
        depend on tokens, not on max_slots, so a step costs what its running requests
        need however many slots sit idle. Larger steps run eagerly."""
        cap = self.max_batched_tokens or 1024
        sizes, n = {cap}, 1
        while n < min(cap, 256):
            sizes.add(n)
            n *= 2
        sizes.update(range(256, cap, 128))
        return sorted(sizes)

    def _bucket_shape(self, T):
        """(query blocks, logit rows) a bucket of T tokens may need. A step holds at most
        min(T, slots) sequences; each adds at most one partial query block."""
        n_seq = min(T, self.S)
        return -(-T // BLOCK_M) + n_seq, n_seq

    def _flat_body(self, buf, T, nqb, L, seqs=None):
        """The pass itself. buf holds every per-step input (graph-static when captured):
        ids (-1 = take the slot's last generated token), pos, slot, query blocks, logit rows."""
        ids_in, pos, tok_slot, qb_slot, qb_start, qb_len, logit_idx, logit_slot = torch.split(
            buf, [T, T, T, nqb, nqb, nqb, L, L])
        ids = torch.where(ids_in >= 0, ids_in, self.cur_flat[tok_slot])
        meta = FlatMeta(pos, tok_slot, qb_slot, qb_start, qb_len, logit_idx, self.backend, seqs)
        nxt = self.model.forward_flat(ids, self.cache, meta).argmax(dim=-1)
        self.cur_flat[logit_slot] = nxt  # unused logit rows write to the sink row S
        return nxt

    def _flat_inputs(self, seqs, T, nqb, L):
        """seqs: list of (slot, ids or None for a decode token, first position, n, wants logits).
        Returns the packed CPU input vector (padded to T tokens, nqb blocks, L logit rows),
        the torch-backend sequence list and the number of logit rows used."""
        S = self.S
        pad_slot, pad_pos = self.cache.pad_target(S)
        ids, pos, tslot = [0] * T, [pad_pos] * T, [pad_slot] * T
        qb_slot, qb_start, qb_len = [0] * nqb, [0] * nqb, [0] * nqb
        logit_idx, logit_slot = [0] * L, [S] * L
        ref, t, b, n_out = [], 0, 0, 0
        for slot, tok_ids, p0, n, want in seqs:
            ids[t : t + n] = [-1] if tok_ids is None else tok_ids
            pos[t : t + n] = range(p0, p0 + n)
            tslot[t : t + n] = [slot] * n
            for o in range(0, n, BLOCK_M):
                qb_slot[b], qb_start[b], qb_len[b] = slot, t + o, min(BLOCK_M, n - o)
                b += 1
            if want:
                logit_idx[n_out], logit_slot[n_out] = t + n - 1, slot
                n_out += 1
            ref.append((slot, t, n, p0))
            t += n
        buf = torch.tensor(ids + pos + tslot + qb_slot + qb_start + qb_len + logit_idx + logit_slot)
        return buf, ref, n_out

    def _flat_step(self, seqs):
        """Run one fused pass; returns the next token of every sequence that wants logits."""
        T = sum(s[3] for s in seqs)
        for Tb in self.flat_graphs:
            if Tb >= T:
                g, gbuf, out = self.flat_graphs[Tb]
                buf, _, n_out = self._flat_inputs(seqs, Tb, *self._bucket_shape(Tb))
                gbuf.copy_(buf)
                g.replay()
                return out[:n_out].tolist()  # one GPU->CPU sync per step
        nqb, L = -(-T // BLOCK_M) + len(seqs), len(seqs)
        buf, ref, n_out = self._flat_inputs(seqs, T, nqb, L)
        return self._flat_body(buf.to(self.device), T, nqb, L, ref)[:n_out].tolist()

    @torch.no_grad()
    def _capture_flat_graphs(self):
        """One CUDA graph per token bucket, captured on all-padding inputs (writes go to
        the cache's padding target, logits to the sink row)."""
        buckets = self._flat_buckets()
        bufs = {}
        for T in buckets:
            buf, _, _ = self._flat_inputs([], T, *self._bucket_shape(T))
            bufs[T] = buf.to(self.device)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):  # compile the Triton kernel, warm up cuBLAS
            for T in buckets:
                self._flat_body(bufs[T], T, *self._bucket_shape(T))
        torch.cuda.current_stream().wait_stream(side)
        pool = None
        for T in reversed(buckets):  # largest first, so smaller graphs reuse its memory pool
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                out = self._flat_body(bufs[T], T, *self._bucket_shape(T))
            pool = g.pool()
            self.flat_graphs[T] = (g, bufs[T], out)
        self.flat_graphs = dict(sorted(self.flat_graphs.items()))  # smallest bucket first
        torch.cuda.synchronize()

    # ---- prefill ---------------------------------------------------------------------
    def _prefill(self, batch, slots):
        """batch: list of (slot, start, n): prefill prompt tokens start..start+n-1 of the
        request in each slot, all in one forward pass.

        Returns {slot: first generated token} for the requests whose prompt is now complete.
        """
        lens = [n for _, _, n in batch]
        T = max(lens)
        ids = torch.zeros(len(batch), T, dtype=torch.long)  # right padding (pad id is irrelevant)
        for i, (s, st, n) in enumerate(batch):
            ids[i, :n] = torch.tensor(slots[s].prompt_ids[st : st + n])
        ids = ids.to(self.device, non_blocking=True)
        slot_t = torch.tensor([s for s, _, _ in batch], device=self.device)
        lens_t = torch.tensor(lens, device=self.device)
        if any(st for _, st, _ in batch):  # continuing chunks attend to what is already cached
            starts = torch.tensor([st for _, st, _ in batch], device=self.device)
            kv_len = max(st + n for _, st, n in batch)
            logits = self.model.prefill_slots(ids, lens_t, self.cache, slot_t, starts, kv_len)
        else:
            logits = self.model.prefill_slots(ids, lens_t, self.cache, slot_t)
        fin = [i for i, (s, st, n) in enumerate(batch) if st + n == len(slots[s].prompt_ids)]
        if not fin:
            return {}
        fin_t = torch.tensor(fin, device=self.device)
        first = logits[fin_t].argmax(dim=-1)
        self.cur[slot_t[fin_t], 0] = first
        self.act[slot_t[fin_t]] = 1
        return dict(zip((batch[i][0] for i in fin), first.tolist()))  # one GPU->CPU sync

    # ---- paged KV blocks -------------------------------------------------------------
    def _blocks_needed(self, r: Request) -> int:
        # positions written: the prompt plus every generated token except the last
        return -(-(len(r.prompt_ids) + r.max_new_tokens - 1) // self.block_size)

    def _assign_blocks(self, assigned):
        """assigned: list of (slot, block ids). Writes them into the GPU block table."""
        if not assigned:
            return
        rows = torch.zeros(len(assigned), self.cache.max_blocks, dtype=torch.long)
        for i, (_, blocks) in enumerate(assigned):
            rows[i, : len(blocks)] = torch.tensor(blocks)
        idx = torch.tensor([s for s, _ in assigned], device=self.device)
        self.cache.block_table[idx] = rows.to(self.device)

    # ---- main loop -------------------------------------------------------------------
    def _validate(self, r: Request):
        if len(r.prompt_ids) == 0:
            raise ValueError(f"request {r.rid}: empty prompt")
        if r.max_new_tokens < 1:
            raise ValueError(f"request {r.rid}: max_new_tokens must be >= 1, got {r.max_new_tokens}")
        if len(r.prompt_ids) + r.max_new_tokens > self.max_len:
            raise ValueError(
                f"request {r.rid}: prompt ({len(r.prompt_ids)}) + max_new_tokens ({r.max_new_tokens}) "
                f"exceeds max_len ({self.max_len})"
            )
        if self.paged and self._blocks_needed(r) > self.cache.num_blocks:
            raise ValueError(f"request {r.rid} needs {self._blocks_needed(r)} KV blocks, "
                             f"the pool has {self.cache.num_blocks}")

    @torch.no_grad()
    def run(self, requests, on_step=None):
        """Serve all requests; returns stats. Requests are mutated in place.

        on_step, if given, is called as on_step(t, kind, slots) after every prefill
        ("prefill") and decode ("decode"), before finished requests are retired.
        `slots` is the live slot -> Request list (None = free; a request still being
        prefilled has no tokens yet); it is for tracing (demo_record.py) and adds a
        little Python overhead per step.
        """
        for r in requests:
            self._validate(r)
        S = self.S
        waiting = deque(sorted(requests, key=lambda r: r.arrival))
        slots = [None] * S  # slot -> Request
        decoding = [False] * S  # prompt fully prefilled, generating tokens
        lens_py = [0] * S  # python mirror of cache.lens for decoding slots (avoids GPU syncs)
        prefilled = [0] * S  # prompt tokens already in the cache
        prefilling = []  # slots still prefilling, in admission order
        n_active = 0  # decoding slots
        free_blocks = list(range(1, self.cache.num_blocks + 1)) if self.paged else None  # 0 = null block
        owned = [[] for _ in range(S)]
        self.cache.lens.zero_()
        self.act.zero_()
        if self.paged:
            self.cache.block_table.zero_()
        steps, prefill_passes, peak, gaps = 0, 0, 0, []

        def retire(done, t):
            nonlocal n_active
            for s in done:
                slots[s].t_done = t
                slots[s], decoding[s], lens_py[s] = None, False, 0
                if self.paged:
                    free_blocks.extend(owned[s])
                    owned[s] = []
            n_active -= len(done)
            idx = torch.tensor(done, device=self.device)
            self.act[idx] = 0
            self.cache.lens[idx] = 0
            if self.paged:
                self.cache.block_table[idx] = 0

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        while waiting or n_active or prefilling:
            now = time.perf_counter() - t0
            # 1) admit arrived requests into free slots (static: only into an empty pool).
            #    Paged: a request also needs all of its KV blocks free (FIFO, no skipping).
            if self.policy == "continuous" or (n_active == 0 and not prefilling):
                assigned = []
                for s in range(S):
                    if slots[s] is not None or not waiting or waiting[0].arrival > now:
                        continue
                    if self.paged:
                        need = self._blocks_needed(waiting[0])
                        if need > len(free_blocks):
                            break
                        owned[s], free_blocks[:] = free_blocks[:need], free_blocks[need:]
                        assigned.append((s, owned[s]))
                    slots[s], prefilled[s] = waiting.popleft(), 0
                    prefilling.append(s)
                if self.paged:
                    self._assign_blocks(assigned)
            peak = max(peak, n_active + len(prefilling))

            if self.fused:
                # one pass: a token for every decoding request, then chunks up to the budget
                budget = float("inf") if self.max_batched_tokens is None else self.max_batched_tokens
                dec = [s for s in range(S) if decoding[s]]
                seqs = [(s, None, lens_py[s], 1, True) for s in dec]
                used, chunks = len(dec), []
                for s in prefilling:
                    if used >= budget:
                        break
                    ids, st = slots[s].prompt_ids, prefilled[s]
                    n = int(min(len(ids) - st, budget - used))
                    fin = st + n == len(ids)
                    seqs.append((s, ids[st : st + n], st, n, fin))
                    chunks.append((s, n, fin))
                    used += n
                if not seqs:
                    if waiting:
                        time.sleep(0.0005)  # nothing running, next request not here yet
                    continue
                out = iter(self._flat_step(seqs))
                t = time.perf_counter() - t0
                steps += bool(dec)
                prefill_passes += bool(chunks)
                done = []
                for s in dec:
                    r = slots[s]
                    lens_py[s] += 1
                    r.tokens.append(next(out))
                    gaps.append(t - r.t_last)
                    r.t_last = t
                    if len(r.tokens) >= r.max_new_tokens:
                        done.append(s)
                for s, n, fin in chunks:
                    prefilled[s] += n
                    if fin:
                        r = slots[s]
                        r.tokens, r.t_first, r.t_last = [next(out)], t, t
                        prefilling.remove(s)
                        decoding[s], lens_py[s] = True, len(r.prompt_ids)
                        n_active += 1
                        if r.max_new_tokens == 1:
                            done.append(s)
                if on_step:
                    on_step(t, "prefill" if chunks else "decode", slots)
                if done:
                    retire(done, t)
                continue

            # 2) prefill: whole prompts, or chunks filling the step's token budget after decodes
            if prefilling:
                budget = float("inf") if self.max_batched_tokens is None else self.max_batched_tokens - n_active
                batch = []
                for s in prefilling:
                    n = min(len(slots[s].prompt_ids) - prefilled[s], budget)
                    batch.append((s, prefilled[s], n))
                    budget -= n
                    if budget <= 0:
                        break
                first = self._prefill(batch, slots)
                prefill_passes += 1
                t = time.perf_counter() - t0
                for s, _, n in batch:
                    prefilled[s] += n
                done = []
                for s, tok in first.items():
                    r = slots[s]
                    r.tokens, r.t_first, r.t_last = [tok], t, t
                    prefilling.remove(s)
                    decoding[s], lens_py[s] = True, len(r.prompt_ids)
                    n_active += 1
                    if r.max_new_tokens == 1:
                        done.append(s)
                if on_step:
                    on_step(t, "prefill", slots)
                if done:
                    retire(done, t)
            if n_active == 0:
                if waiting and not prefilling:
                    time.sleep(0.0005)  # nothing running, next request not here yet
                continue

            # 3) one decode step for all slots (only decoding slots' outputs are used)
            kv_len = max(lens_py[s] for s in range(S) if decoding[s]) + 1
            out = self._decode(kv_len).tolist()  # one GPU->CPU sync per step
            steps += 1
            t = time.perf_counter() - t0

            # 4) record tokens, free finished slots
            done = []
            for s in range(S):
                if not decoding[s]:
                    continue
                r = slots[s]
                lens_py[s] += 1
                r.tokens.append(out[s])
                gaps.append(t - r.t_last)
                r.t_last = t
                if len(r.tokens) >= r.max_new_tokens:
                    done.append(s)
            if on_step:
                on_step(t, "decode", slots)
            if done:
                retire(done, t)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        total = time.perf_counter() - t0
        n_tok = sum(len(r.tokens) for r in requests)
        return {"seconds": total, "tokens": n_tok, "tok_per_s": n_tok / total, "steps": steps,
                "prefill_passes": prefill_passes, "peak_running": peak,
                **latency_stats(requests, gaps)}

    def generate(self, prompts, max_new_tokens: int):
        """Greedy-generate max_new_tokens for each prompt (list of token-id lists)."""
        reqs = [Request(i, p, max_new_tokens) for i, p in enumerate(prompts)]
        self.run(reqs)
        return [r.tokens for r in reqs]


def _pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))]


def latency_stats(requests, gaps=None):
    """Per-request latency, measured from each request's arrival.

    TTFT = time to first token. TPOT = time per output token after the first
    (a per-request average). ITL = every gap between consecutive tokens of a
    request (inter-token latency); its p99/max show stalls that TPOT averages away.
    """
    ttft = [r.t_first - r.arrival for r in requests]
    e2e = [r.t_done - r.arrival for r in requests]
    tpot = [(r.t_done - r.t_first) / (len(r.tokens) - 1) for r in requests if len(r.tokens) > 1]
    out = {}
    for name, xs in (("ttft", ttft), ("tpot", tpot), ("e2e", e2e), ("itl", gaps or [])):
        if xs:
            out[name + "_p50"], out[name + "_p99"] = _pct(xs, 50), _pct(xs, 99)
            out[name + "_mean"] = sum(xs) / len(xs)
    if gaps:
        out["itl_max"] = max(gaps)
    return out
