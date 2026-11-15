# PR 5a: KV cache for generation

Branch: `baseline/05a-kv-cache` · Depends on: PR 3 (merged) · Before: PR 5 (training) · Roadmap: [00-roadmap.md](00-roadmap.md)

## Goal
Make `MermaidSeq2Seq.generate()` fast without changing what it produces.

Today every decoding step re-runs the decoder over the **whole prefix**, so generating T tokens costs roughly T² work. With a **KV cache**, each step processes only the new token and reuses the stored attention keys/values from earlier steps. PR 5's periodic generation check and PR 6's test-set generation (934 examples, possibly several samples each) both depend on this.

## Scope
**In**
- An incremental (one-token-at-a-time) decoder forward that reuses the **same weights** as the existing `nn.TransformerDecoder`
- `generate(..., use_cache=True)` as the default, with `use_cache=False` keeping the current path, for tests and as a fallback
- Equivalence tests and a timing note

**Out**
- Any change to training or `forward()`: the training path is untouched
- Beam search, batching tricks such as dropping finished rows, and `torch.compile`

## Facts this plan relies on
Prototyped on 2026-11-15 (a throwaway script, not in the repo):
- **The weights are reusable.** `nn.TransformerDecoderLayer` (pre-norm) exposes everything needed: `self_attn` / `multihead_attn` with packed `in_proj_weight` (3d × d) and `out_proj`, plus `linear1`/`linear2`, `norm1`–`norm3` and `activation`. Its forward pass is `x += SA(norm1(x)); x += CrossAttn(norm2(x), memory); x += FF(norm3(x))`, which is straightforward to rewrite for one token at a time.
- **Outputs match.** Greedy outputs from the prototype were **identical** to the current `generate()`, both on the tiny test model (with source padding) and on the real model (batch of 32, 64 and 256 tokens).
- **Speed on MPS, real model, batch of 32:**

  | New tokens | Current | KV cache | Speedup |
  |---|---|---|---|
  | 64 | 2.8 s | 1.4 s | 2.0× |
  | 256 | 21.6 s | 4.5 s | 4.8× |

  The speedup grows with length, as expected for T² vs T work, so it's larger still near the 512 cap and on long diagrams. GPU timings will be measured in PR 5.

## Design decisions to review
1. **Hand-written incremental step, same parameters.** `MermaidDecoder.step(token_ids, pos, memory_kv, cache)` runs one position through every layer using the existing submodules' weights:
   - self-attention: compute q/k/v for the new token from `in_proj_weight`, append k/v to the cache, attend over the cache
   - cross-attention against the precomputed memory K/V
   - the feed-forward block
   - the final norm

   It adds no new parameters, so checkpoints, `state_dict` keys and training are unchanged.
2. **Cross-attention K/V are computed once per `generate()` call.** The encoder memory doesn't change during decoding, so each layer's memory keys/values are projected once at the start, not at every step. Source padding is masked with the same `src_mask` as in training.
3. **Attention uses `F.scaled_dot_product_attention`.** No causal mask is needed in the incremental step, because the new token attends only to the cache (all earlier positions plus itself). In eval mode there's no dropout, which `generate()` already guarantees (PR 3).
4. **`use_cache=True` is the default, and the old path stays.** `use_cache=False` runs exactly today's code. It's the reference in the tests, and an escape hatch if a numerical issue ever shows up. Everything else is shared, including sampling (`_pick`), EOS handling, padding finished rows, the `max_positions` cap and generator seeding. So for a given seed, sampled outputs match as well.
5. **Equality is tested, not just closeness of numbers.** The logits from the two paths differ only by float rounding (≤ 1e-5 in fp32). Tests check that the logits match at every position, and that greedy and seeded-sampling outputs are identical token for token.

## Files
```
deep_mermaid/modeling/decoder.py     (+ step(), precompute_memory_kv())
deep_mermaid/modeling/seq2seq.py     (generate(use_cache=True) uses them)
tests/test_kv_cache.py
```

## Interfaces
```python
class MermaidDecoder:
    def precompute_memory_kv(self, memory) -> list[tuple[Tensor, Tensor]]    # per layer (B, h, S, d_h)
    def step(self, token_ids, pos: int, memory_kv, memory_mask, cache) -> Tensor
        # token_ids (B,), cache: per-layer [k, v], appended in place -> hidden (B, D)

class MermaidSeq2Seq:
    def generate(self, src_ids, src_mask, *, temperature=1.0, top_p=None, max_new_tokens=512,
                 generator=None, use_cache: bool = True) -> list[list[int]]   # unchanged otherwise
```

## Tests (`tests/test_kv_cache.py`, CPU, tiny model)
- **Logits:** for random prefixes, `step()`'s logits at each position match the full `forward()` logits at that position (atol 1e-5), including rows with source padding.
- **Greedy:** `use_cache=True` and `False` give identical outputs on the PR 3 overfit fixture and on random batches.
- **Sampling:** with the same seed, `temperature=1.0` (with and without `top_p`) gives identical outputs from both paths.
- **Edge cases:**
  - batch size 1
  - all rows finishing at different steps
  - hitting `max_new_tokens`
  - hitting the `max_positions` cap
- **Unchanged parts:** `generate()` still restores train mode, and checkpoints/`state_dict` keys are unchanged.
- All existing PR 3 generation tests keep passing, now on the cached path by default.

## Acceptance criteria
- `pytest` passes.
- On the real model, cached and uncached greedy outputs are identical for a batch of real val prompts, and the PR description records the speedup on the dev machine.

## Review checklist
- [ ] OK with a hand-written incremental step reusing `nn.TransformerDecoder`'s weights (decision 1)
- [ ] OK with `use_cache=True` as the default, keeping the old path behind `use_cache=False` (decision 4)
