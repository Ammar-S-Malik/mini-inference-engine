# Moving MiniInfer from GPT-2 to a Llama-style model: research

Research done before any code changes. It covers what a Llama-style model needs
that GPT-2 doesn't, which model to target on an 8 GB RTX 5060, exactly what the
HuggingFace reference does (so we can match it token for token), how other
engines handle grouped-query attention, and what has to change in each of our files.

Sources are the HuggingFace `transformers` 5.24.1 code installed on this machine,
the models' published `config.json` files, vLLM's Triton attention kernel, and
small reference engines (nano-vLLM, gpt-fast). Links are at the end.

---

## 1. Summary

- **Recommended target: TinyLlama 1.1B** (`TinyLlama/TinyLlama-1.1B-Chat-v1.0`).
  It is the plain Llama 2 architecture with no extras, Apache-2.0 licensed and not gated.
  It is 9× the size of GPT-2 small, and with 8 query heads per KV head it gives
  grouped-query attention a real workout. Its fp32 weights (4.1 GB) still fit on
  the card, so the exact token-for-token check against HuggingFace keeps working.
- **Develop on SmolLM2-135M first.** Same architecture family, GPT-2 sized (135M),
  so every test and benchmark runs as fast as today. Bugs show up in minutes, not hours.
- **One config-driven model class covers almost all candidates.** Llama, SmolLM2 and
  TinyLlama need nothing beyond the core changes. Qwen2.5 adds one flag (bias on
  the Q/K/V projections); Qwen3 adds a per-head RMSNorm on Q and K; Llama 3.2 adds a
  RoPE frequency rescale. Each is a few lines.
- **Five things change in the model:** RMSNorm replaces LayerNorm, rotary position
  embeddings replace the learned position table, SwiGLU replaces the GELU MLP, keys
  and values have fewer heads than queries (grouped-query attention), and there are
  no biases. Everything in the engine above the model (scheduler, fused steps, CUDA
  graphs, paged cache) carries over almost unchanged.
- **The Triton kernel needs grouped-query support.** The one-line version maps query
  head `h` to KV head `h // group`. The better version (what vLLM does) packs a KV
  group's query heads into one program, so each key block is read once per group
  instead of once per query head.
- **Add bf16.** These models were trained in bf16. fp16 risks overflow on some
  models (reported for Qwen-family models, not confirmed for TinyLlama). The GPU
  supports bf16 (checked).

---

## 2. GPT-2 vs a Llama-style block

| | GPT-2 (ours today) | Llama-style |
|---|---|---|
| Position information | Learned table `wpe`, added to the embeddings | Rotary embeddings (RoPE) applied to Q and K in every layer; no position table |
| Normalisation | LayerNorm (mean and variance, weight and bias) | RMSNorm (root mean square only, weight, no bias) |
| MLP | `c_proj(gelu(c_fc(x)))`, 4× width | SwiGLU: `down(silu(gate(x)) * up(x))`, three matrices, width from config |
| Attention heads | Q, K, V all have 12 heads | Q has `num_attention_heads`; K and V have fewer: `num_key_value_heads` (GQA) |
| Projections | One fused `c_attn` (3 × 768), with bias | Separate `q_proj`, `k_proj`, `v_proj`, `o_proj`; no bias (Qwen2.5: bias on Q/K/V only) |
| Head size | `n_embd / n_head` | Usually the same, but some configs set `head_dim` explicitly (Qwen3: 128 with hidden 1024) |
| Output head | Tied to `wte` | Tied or separate: `tie_word_embeddings` (TinyLlama: separate) |
| Weight layout in HF | `Conv1D`, needs a transpose | Plain `nn.Linear`, loads as is |
| Context | 1024 | 2k (TinyLlama) to 128k (Llama 3.2); our cache sets the practical limit |

The block structure itself is the same pre-norm residual layout:
`x = x + attn(norm1(x))`, then `x = x + mlp(norm2(x))`, then a final norm and the output head.

---

## 3. What the HuggingFace reference does exactly

Matching HF token for token in fp32 depends on these details. All are from the
installed `transformers` 5.24.1 (`models/llama/modeling_llama.py`, `modeling_rope_utils.py`).

### RMSNorm

```python
input_dtype = x.dtype
x = x.to(torch.float32)
x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
return weight * x.to(input_dtype)
```

- Computed in fp32 even when the model is fp16 or bf16, then cast back **before**
  multiplying by the weight. Copy this order exactly; multiplying in fp32 first gives
  slightly different fp16 results.
- `eps` comes from the config: 1e-5 for Llama, TinyLlama and SmolLM2, 1e-6 for Qwen.

### Rotary embeddings (RoPE)

- Inverse frequencies: `1 / theta ** (arange(0, head_dim, 2) / head_dim)`, in fp32.
  `theta` (`rope_theta`) differs per model: 10,000 (TinyLlama), 100,000 (SmolLM2),
  500,000 (Llama 3.2), 1,000,000 (Qwen).
- Angles are `position * inv_freq` in fp32, duplicated to the full head size with
  `cat((freqs, freqs))`; cos and sin are computed in fp32 and **then** cast to the
  model dtype.
- Rotation uses the **"rotate half"** layout, not interleaved pairs:

  ```python
  def rotate_half(x):  # pairs dimension i with i + head_dim/2
      x1, x2 = x[..., : d // 2], x[..., d // 2 :]
      return torch.cat((-x2, x1), dim=-1)
  q = q * cos + rotate_half(q) * sin
  k = k * cos + rotate_half(k) * sin
  ```

  HF checkpoints are already permuted for this layout (Meta's original checkpoints use
  interleaved pairs; HF's conversion script reorders Q/K rows). Loading HF weights and
  using rotate-half is correct; mixing conventions produces fluent-looking garbage.
- RoPE is applied to Q and K only, **before** K is written to the cache. Cached keys
  are already rotated, so nothing is re-rotated at decode time.
- **Llama 3.x scaling** (`rope_type: "llama3"`): low frequencies are divided by
  `factor` (32), high ones kept, the band between smoothly interpolated, using
  `low_freq_factor`, `high_freq_factor` and `original_max_position_embeddings`. It
  only changes `inv_freq` once at load time, about 10 lines. TinyLlama, SmolLM2 and
  Qwen don't use it.

### Grouped-query attention

- HF's `repeat_kv` expands each KV head to `group = n_heads / n_kv_heads` copies,
  laid out **contiguously**: query heads `0..group-1` use KV head 0, the next `group`
  use KV head 1, and so on. So query head `h` uses KV head `h // group`.
- PyTorch SDPA does this itself with `enable_gqa=True` (checked on this machine:
  identical to `repeat_interleave`, max difference 0.0).
- Score scale is `1 / sqrt(head_dim)`, as today.

### MLP and the rest

- `down_proj(silu(gate_proj(x)) * up_proj(x))`, no bias (`mlp_bias` false everywhere).
- Qwen3 only: `q_norm` and `k_norm` are RMSNorms over each head's `head_dim`, applied
  after the projection and **before** RoPE.
- Qwen2.5 only: `q_proj`, `k_proj`, `v_proj` have bias; `o_proj` doesn't.
- Output: `lm_head(norm(x))`; if `tie_word_embeddings`, `lm_head.weight` is
  `embed_tokens.weight`.

---

## 4. Candidate models

Configs fetched from each model's `config.json`; parameter counts and memory computed
from them (they match the published sizes). "KV/token" is the cache cost of one token
across all layers in fp16.

| Model | Params | Layers | Hidden | Q heads / KV heads | Head dim | MLP width | Vocab | Tied head | RoPE θ | fp16 weights | fp32 weights | KV/token (fp16) | License |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GPT-2 small (today) | 124M | 12 | 768 | 12 / 12 | 64 | 3072 | 50,257 | yes | none | 0.25 GB | 0.5 GB | 36 KiB | MIT |
| SmolLM2-135M | 135M | 30 | 576 | 9 / 3 | 64 | 1536 | 49,152 | yes | 100k | 0.25 GB | 0.5 GB | 22.5 KiB | Apache-2.0 |
| SmolLM2-360M | 362M | 32 | 960 | 15 / 5 | 64 | 2560 | 49,152 | yes | 100k | 0.67 GB | 1.35 GB | 40 KiB | Apache-2.0 |
| Qwen2.5-0.5B | 494M | 24 | 896 | 14 / 2 | 64 | 4864 | 151,936 | yes | 1M | 0.92 GB | 1.84 GB | 12 KiB | Apache-2.0 |
| Qwen3-0.6B | 596M | 28 | 1024 | 16 / 8 | 128 | 3072 | 151,936 | yes | 1M | 1.11 GB | 2.22 GB | 112 KiB | Apache-2.0 |
| TinyLlama-1.1B | 1.10B | 22 | 2048 | 32 / 4 | 64 | 5632 | 32,000 | **no** | 10k | 2.05 GB | 4.10 GB | 22 KiB | Apache-2.0 |
| Llama-3.2-1B | 1.24B | 16 | 2048 | 32 / 8 | 64 | 8192 | 128,256 | yes | 500k + llama3 scaling | 2.30 GB | 4.60 GB | 32 KiB | Llama 3.2 licence, **gated** |

What each one adds beyond the core Llama changes:

- **SmolLM2 (135M, 360M):** nothing. Pure `LlamaForCausalLM`. Note 135M uses 9 query
  heads, an odd count; fine for our kernel, which doesn't need powers of two.
- **TinyLlama:** nothing, except an untied output head (one extra weight to load).
- **Qwen2.5-0.5B:** Q/K/V bias. Its 152k vocabulary makes the output head 136M of the
  494M parameters, so at small batch sizes the final matmul is a large share of each
  decode step. Its tiny KV cost (12 KiB per token, 7 query heads per KV head) makes
  it the best showcase for paging capacity.
- **Qwen3-0.6B:** per-head Q/K norms and `head_dim` 128 set independently of the hidden
  size. Heaviest KV cache of the group (112 KiB per token). This is the model nano-vLLM targets.
- **Llama 3.2-1B:** llama3 RoPE scaling, and access requires accepting Meta's licence
  on HuggingFace (manual approval), which makes it awkward for anyone cloning the repo.

### Recommendation

1. **SmolLM2-135M for development.** Same speed class as GPT-2, so the whole test and
   benchmark suite stays quick while the architecture changes land.
2. **TinyLlama-1.1B as the headline model.** Plain Llama, ungated, a real step up in
   size, strong GQA (8:1), and fp32 still fits for exact verification. HF baseline is
   `LlamaForCausalLM`, so benchmark comparisons stay apples to apples.
3. **Optional extras once the core works:** Qwen2.5-0.5B (one bias flag; best paging
   showcase) and Qwen3-0.6B (Q/K norms; lets us compare directly with nano-vLLM).
   Skip Llama 3.2 unless gating stops being a problem.

### Memory on the 8 GB card

- TinyLlama fp16: 2.05 GB of weights leaves roughly 4–5 GB for cache, CUDA graphs and
  activations. At 22 KiB per token that is about 200k cached tokens, far more than the
  benchmarks need. As with GPT-2, the paging benchmark will cap the cache budget
  deliberately so memory is the limiting resource.
- TinyLlama fp32: 4.1 GB of weights leaves about 2–3 GB, enough for the verification
  runs (a few slots, short sequences) but not for large fp32 benchmarks. Expect fp32
  benchmark tables to use fewer slots than fp16.
- Windows can silently page GPU memory to system RAM when the card overflows, which
  made an earlier benchmark 10–100× too slow. Keep one engine alive at a time (already
  the rule) and check `torch.cuda.max_memory_allocated` against the card's size.

### What to expect for speed

At this size, decoding a small batch is limited by reading the weights from memory
every step. TinyLlama fp16 reads 2.05 GB per step; at the RTX 5060's spec-sheet
448 GB/s that is at least about 4.6 ms per step, so roughly 200 tokens/s for one
request, rising almost linearly with batch size until compute takes over. That is a
rough ceiling from the spec sheet, not a measurement. It means batching, fused steps
and paging should show **larger** relative gains than on GPT-2 small, where fixed
per-step overheads (kernel launches, Python) dominated.

---

## 5. How other engines handle this

### vLLM's Triton attention (the design our kernel already follows)

- Grid is (query block, **KV head**), not (query block, query head). Each program
  loads the `group` query heads that share a KV head into the rows of one `BLOCK_M`
  tile: row `r` is query token `r // group` and query head `kv_head * group + r % group`.
  So `BLOCK_M = BLOCK_Q × group`; each program covers `BLOCK_Q` tokens.
- Each key/value block is then loaded once and used for all `group` query heads,
  instead of being loaded `group` times by separate programs. With TinyLlama's 8:1
  ratio this cuts KV reads by 8×, and KV reads are the attention kernel's main cost at decode.
- The causal loop bound uses the same packing: the longest position a tile needs is
  from its last token, `(BLOCK_M - 1) // group` rows in.
- `BLOCK_M` defaults to 16 for 16-bit types; vLLM tunes it per model. A third-party
  benchmark (anecdotal) found that this GQA packing was the single largest gain.

### nano-vLLM (~1,200-line reimplementation of vLLM)

- Targets Qwen3-0.6B. Uses FlashAttention's variable-length kernel for prefill and
  its paged KV kernel for decode, plus a small Triton kernel that writes new K/V into
  the cache by slot. Block size 256, prefix caching by chained block hashes.
- Useful as a reference for model code layout and benchmark numbers on a similar
  model, but its attention depends on `flash-attn`, which has no official Windows
  builds; our own Triton kernel avoids that.

### gpt-fast (PyTorch team)

- A ~1,000-line Llama in plain PyTorch with a static KV cache sized by the **KV** head
  count (`n_local_heads`), precomputed RoPE tables indexed by position, and
  `torch.compile`. A good reference for keeping the model readable while supporting
  GQA, and for later work (int8/int4 quantization, speculative decoding).

---

## 6. What changes in our code

### `model.py`

- **New `LlamaConfig`**: `vocab_size, hidden_size, n_layer, n_head, n_kv_head,
  head_dim, intermediate_size, rms_eps, rope_theta, rope_scaling, tie_embeddings,
  qkv_bias, qk_norm, max_position`. Built from the HF `config.json`.
- **New modules**: `RMSNorm` (HF order of casts, §3), `RotaryEmbedding` (precompute
  cos/sin for `max_len` positions once, in fp32, cast to model dtype; index by
  position). Precomputing a table is CUDA-graph friendly: the step just gathers rows
  by `meta.pos`, which is already on the GPU.
- **Attention**: separate (or fused into one matmul at load time) Q, K, V
  projections with output sizes `n_head × head_dim`, `n_kv_head × head_dim` ×2.
  Apply RoPE to Q and K, then `write_flat` K and V. Fusing the three projections into
  one weight at load time keeps today's single-matmul speed.
- **MLP**: SwiGLU. Fusing `gate` and `up` into one weight at load time saves a kernel
  launch per layer.
- **Model**: no `wpe`; positions only feed RoPE. Output head is tied or separate.
- **Shared interface**: keep `GPT2` working and give both models the same methods
  (`forward_flat`, `prefill_slots`, `decode_slots`, `forward`) plus a small common
  config view (`n_layer`, `n_kv_head`, `head_dim`, `max_position`) the engine reads.
  The separate-pass path (`fused=False`) needs RoPE too; positions are already
  computed there for `wpe`, so the change is local.
- **Loader**: read HF safetensors (`safetensors` 0.8 is installed) or use
  `AutoModelForCausalLM` like `load_gpt2` does today, map names
  (`model.layers.N.self_attn.q_proj.weight` → ours), no transposes. Load strictly so a
  naming mistake fails loudly, as today.

### KV caches (`SlotKVCache`, `PagedKVCache`)

- Size by **`n_kv_head`** and **`head_dim`**, not `n_head` and `n_embd / n_head`. This
  is where GQA saves memory: TinyLlama stores 4 heads per layer, not 32.
- No other change: they store whatever K and V they are given.

### `paged_attention.py`

- **Minimum**: pass `group`; inside the kernel use `kv_h = h // group` for the K/V
  address. Correct, small change, but each KV block is read `group` times.
- **Better (vLLM style)**: grid `(query block, kv head)`; tile rows hold `BLOCK_Q`
  tokens × `group` heads. Changes the Q load/store addressing, the row-to-position
  mapping and the query-block bookkeeping in the engine (`ceil(n / BLOCK_Q)` blocks
  per sequence instead of `ceil(n / 16)`). With `group` 8 and `BLOCK_M` 16, `BLOCK_Q`
  is 2 tokens, so decode (1 token) wastes half the rows; vLLM handles this by tuning
  `BLOCK_M` per model. Worth benchmarking 16 vs 32 vs 64.
- `head_dim` 128 (Qwen3) already works (`D_PAD` is computed); check register pressure.
- **Torch reference** (`flat_attention_torch`): add `enable_gqa=True` to the SDPA call.

### `engine.py`

- Read model shape from the common config view instead of `cfg.n_head`,
  `cfg.n_embd`, `cfg.n_ctx` (lines 68 and 86 today).
- Logits buffers scale with vocabulary: 32k (TinyLlama) is smaller than GPT-2; 152k
  (Qwen) is 3× larger. Logit rows are only allocated per finished-prompt token, so
  this stays modest.
- Tokenizer differences belong in the callers, not the engine: Llama tokenizers add a
  BOS token by default (TinyLlama id 1); Qwen's doesn't; GPT-2's doesn't. The HF
  comparison must tokenise identically on both sides.

### dtype

- Add `torch.bfloat16` alongside fp16 and fp32 in the engine, benchmarks and
  verifier. The Triton kernel's `tl.dot` handles bf16 inputs.
- Keep fp16 as an option but check it: watch for inf/NaN logits in the verifier.

### Tests and verification

- **Tests without downloads**: build a tiny random `LlamaConfig` (2 layers, 4 query
  heads, 2 KV heads, head_dim 16), and a matching HF `LlamaForCausalLM` from the same
  random weights. Compare logits at every step in fp32. Covers RoPE, RMSNorm, SwiGLU,
  GQA and the loader's name mapping, and runs on CPU in CI.
- **Kernel tests**: GQA cases (groups 1, 2, 3, 7, 8), odd head counts (9, 14, 15),
  head_dim 64 and 128, against the torch reference.
- **`verify_engine.py`**: add a `--model` option; same 20 modes against HF for
  SmolLM2-135M and TinyLlama in fp32 (token for token) and fp16/bf16 (near-ties
  allowed, as today).
- **Benchmarks**: generalise `bench_common.py` (`load_hf`, `tokenizer`) to the chosen
  model; the HF baseline becomes `AutoModelForCausalLM`.

---

## 7. Suggested order of work

1. `LlamaConfig`, `RMSNorm`, RoPE, SwiGLU, GQA attention, loader; tiny random-weight
   tests against HF on CPU. Separate-pass path and torch attention reference only.
2. SmolLM2-135M end to end: `verify_engine.py` in fp32, then fp16 and bf16.
3. GQA in the Triton kernel, simple version (`h // group`); kernel tests; fused path
   verified on SmolLM2.
4. TinyLlama-1.1B: verify, then re-run the benchmark suite with bf16 added.
5. vLLM-style head packing in the kernel; benchmark `BLOCK_M` choices on TinyLlama.
6. Optional: Qwen2.5-0.5B (bias flag), Qwen3-0.6B (Q/K norm), Llama 3.2 (RoPE scaling).
7. Docs: architecture section in `DESIGN.md`, new results in `BENCHMARKS.md` and README.

## 8. Risks and open questions

- **fp16 overflow**: reported for Qwen-family models in fp16 (NaN/inf logits); not
  confirmed for TinyLlama or SmolLM2. bf16 sidesteps it but agrees with HF less
  exactly than fp16 does. Decide after the verifier runs.
- **Batch-dependent results in bf16**: users report HF Qwen2.5 giving slightly
  different logits batched vs single in bf16. Our own fused and separate paths may
  disagree the same way; the verifier's near-tie allowance needs to account for it.
- **fp32 headroom for TinyLlama**: verification fits; full fp32 benchmarks will need
  fewer slots or a smaller cache.
- **Output-head cost**: with large vocabularies the final matmul is a big share of each
  decode step; only computing logits for needed rows (already done) matters more.
- **Download sizes**: TinyLlama is a 2.2 GB download, Qwen2.5-0.5B about 1 GB, SmolLM2-135M
  about 270 MB. CI should keep using random tiny models, not downloads.

---

## Sources

- HuggingFace `transformers` 5.24.1 as installed: `models/llama/modeling_llama.py`,
  `models/qwen2/modeling_qwen2.py`, `models/qwen3/modeling_qwen3.py`, `modeling_rope_utils.py`
- Model configs and licences: [TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0),
  [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M), [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M),
  [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B), [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B),
  [Llama-3.2-1B](https://huggingface.co/meta-llama/Llama-3.2-1B) (gated; config read from the [unsloth mirror](https://huggingface.co/unsloth/Llama-3.2-1B))
- vLLM Triton unified attention: [docs (v0.16)](https://docs.vllm.ai/en/v0.16.0/api/vllm/v1/attention/ops/triton_unified_attention/),
  [docs (v0.31)](https://docs.vllm.ai/en/v0.31.0/api/vllm/v1/attention/ops/triton_unified_attention/)
- GQA packing benchmark (third-party, anecdotal): [cnblogs post](https://www.cnblogs.com/alphainf/p/22715995)
- nano-vLLM: [explainer](https://www.morphllm.com/nano-vllm), [walkthrough](https://dongwang218.github.io/2026/04/11/nanovllm),
  [mirror README](https://github.com/HIT-Felix/Nano-vllm), [minivllm](https://github.com/withlin/minivllm)
- gpt-fast `model.py`: [PyTorch benchmarks copy](https://sources.debian.org/src/pytorch/2.6.0%2Bdfsg-8/benchmarks/gpt_fast/model.py)
- fp16/bf16 behaviour: [Qwen2-VL fp16 thread](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct/discussions/20),
  [HF forum: batched vs single Qwen2.5](https://discuss.huggingface.co/t/ask-for-help-output-inconsistency-when-using-llm-batch-inference-compared-to-single-input/146303),
  [numerical instability paper](https://arxiv.org/pdf/2606.21023)
