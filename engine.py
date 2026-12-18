"""Batching engine: continuous or static scheduling over a fixed pool of slots.

A fixed pool of `max_slots` sequence slots. Every step decodes ALL slots in one
forward pass. With policy="continuous", a finished request frees its slot at
once and the next waiting request is prefilled into it, so the batch never
idles waiting for its longest member. policy="static" only admits a new group
when every slot is free, which is what classic static batching does. Both
policies run exactly the same kernels, so comparing them isolates scheduling.

On CUDA the decode step is captured in CUDA graphs (one per attention-length
bucket), which removes the per-kernel launch overhead that dominates small batches.
"""
import math
import time
from collections import deque
from dataclasses import dataclass, field

import torch

from model import SlotKVCache


@dataclass
class Request:
    rid: int
    prompt_ids: list
    max_new_tokens: int
    arrival: float = 0.0  # seconds after the run starts
    tokens: list = field(default_factory=list)  # generated tokens
    t_first: float = None  # time the first token was produced (seconds after run start)
    t_done: float = None


class Engine:
    def __init__(self, model, max_slots: int, max_len: int, policy: str = "continuous",
                 cuda_graph: bool = None, bucket: int = 64):
        cfg = model.cfg
        if max_len > cfg.n_ctx:
            raise ValueError(f"max_len={max_len} exceeds the model's context window ({cfg.n_ctx})")
        if policy not in ("continuous", "static"):
            raise ValueError(f"unknown policy {policy!r}")
        self.model = model
        self.S = max_slots
        self.max_len = max_len
        self.policy = policy
        p = next(model.parameters())
        self.device, self.dtype = p.device, p.dtype
        self.cache = SlotKVCache(
            cfg.n_layer, max_slots, cfg.n_head, max_len, cfg.n_embd // cfg.n_head, self.device, self.dtype
        )
        self.cur = torch.zeros(max_slots, 1, dtype=torch.long, device=self.device)  # last token per slot
        self.act = torch.zeros(max_slots, dtype=torch.long, device=self.device)  # 1 = slot is generating
        self.bucket = bucket
        self.graphs = {}  # kv_len bucket -> (CUDAGraph, next-token output tensor)
        if cuda_graph is None:
            cuda_graph = self.device.type == "cuda"
        if cuda_graph:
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

    # ---- prefill ---------------------------------------------------------------------
    def _prefill(self, batch):
        """batch: list of (slot, Request). Prefills all prompts in one forward pass.

        Returns the first generated token of each request.
        """
        lens = [len(r.prompt_ids) for _, r in batch]
        T = max(lens)
        ids = torch.zeros(len(batch), T, dtype=torch.long)  # right padding (pad id is irrelevant)
        for i, (_, r) in enumerate(batch):
            ids[i, : lens[i]] = torch.tensor(r.prompt_ids)
        ids = ids.to(self.device, non_blocking=True)
        slot_t = torch.tensor([s for s, _ in batch], device=self.device)
        lens_t = torch.tensor(lens, device=self.device)
        first = self.model.prefill_slots(ids, lens_t, self.cache, slot_t).argmax(dim=-1)
        self.cur[slot_t, 0] = first
        self.act[slot_t] = 1
        return first.tolist()  # one GPU->CPU sync per admission round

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

    @torch.no_grad()
    def run(self, requests, on_step=None):
        """Serve all requests; returns stats. Requests are mutated in place.

        on_step, if given, is called as on_step(t, kind, slots) after every prefill
        ("prefill") and decode ("decode"), before finished requests are retired.
        `slots` is the live slot -> Request list (None = free); it is for tracing
        (demo_record.py) and adds a little Python overhead per step.
        """
        for r in requests:
            self._validate(r)
        S = self.S
        waiting = deque(sorted(requests, key=lambda r: r.arrival))
        slots = [None] * S  # slot -> Request
        lens_py = [0] * S  # python mirror of cache.lens (avoids GPU syncs)
        n_active = 0
        self.cache.lens.zero_()
        self.act.zero_()
        steps = 0

        def retire(done, t):
            nonlocal n_active
            for s in done:
                slots[s].t_done = t
                slots[s], lens_py[s] = None, 0
            n_active -= len(done)
            idx = torch.tensor(done, device=self.device)
            self.act[idx] = 0
            self.cache.lens[idx] = 0

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        while waiting or n_active:
            now = time.perf_counter() - t0
            # 1) admit waiting requests into free slots (static: only into an empty pool)
            if self.policy == "continuous" or n_active == 0:
                batch = []
                for s in range(S):
                    if slots[s] is None and waiting and waiting[0].arrival <= now:
                        batch.append((s, waiting.popleft()))
                if batch:
                    first = self._prefill(batch)
                    t = time.perf_counter() - t0
                    done = []
                    for (s, r), tok in zip(batch, first):
                        r.tokens, r.t_first = [tok], t
                        slots[s], lens_py[s] = r, len(r.prompt_ids)
                        n_active += 1
                        if r.max_new_tokens == 1:
                            done.append(s)
                    if on_step:
                        on_step(t, "prefill", slots)
                    if done:
                        retire(done, t)
            if n_active == 0:
                if waiting:
                    time.sleep(0.0005)  # nothing running, next request not here yet
                continue

            # 2) one decode step for all slots
            kv_len = max(lens_py[s] for s in range(S) if slots[s] is not None) + 1
            out = self._decode(kv_len).tolist()  # one GPU->CPU sync per step
            steps += 1
            t = time.perf_counter() - t0

            # 3) record tokens, free finished slots
            done = []
            for s in range(S):
                r = slots[s]
                if r is None:
                    continue
                lens_py[s] += 1
                r.tokens.append(out[s])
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
                **latency_stats(requests)}

    def generate(self, prompts, max_new_tokens: int):
        """Greedy-generate max_new_tokens for each prompt (list of token-id lists)."""
        reqs = [Request(i, p, max_new_tokens) for i, p in enumerate(prompts)]
        self.run(reqs)
        return [r.tokens for r in reqs]


def _pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q / 100 * (len(xs) - 1))))]


def latency_stats(requests):
    """Per-request latency, measured from each request's arrival.

    TTFT = time to first token. TPOT = time per output token after the first.
    """
    ttft = [r.t_first - r.arrival for r in requests]
    e2e = [r.t_done - r.arrival for r in requests]
    tpot = [(r.t_done - r.t_first) / (len(r.tokens) - 1) for r in requests if len(r.tokens) > 1]
    out = {}
    for name, xs in (("ttft", ttft), ("tpot", tpot), ("e2e", e2e)):
        if xs:
            out[name + "_p50"], out[name + "_p99"] = _pct(xs, 50), _pct(xs, 99)
            out[name + "_mean"] = sum(xs) / len(xs)
    return out
