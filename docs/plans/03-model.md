# PR 3: Model

Branch: `baseline/03-model` · Depends on: PR 1, PR 2 (merged) · Roadmap: [00-roadmap.md](00-roadmap.md)

## Goal
Build the baseline model: a **frozen Qwen3-Embedding-0.6B encoder**, a small trainable **bridge**, and a **Transformer decoder trained from scratch** that cross-attends to the encoder's hidden states. The model provides:
- a loss for training (PR 5)
- a `generate()` method for evaluation (PRs 5 and 6)
- a way to save and load only the trainable weights, for checkpoints and W&B artifacts

## Scope
**In**
- `modeling/encoder.py`, `modeling/decoder.py`, `modeling/seq2seq.py`
- Loss (cross-entropy with label smoothing), sampling/greedy `generate()`
- Trainable-only `state_dict` helpers
- Unit tests on a **tiny randomly initialized Qwen3 encoder**, so no 1.2 GB download is needed. One opt-in test (`-m slow`) uses the real model.

**Out**
- Training loop, optimizer, checkpoint files, W&B (PR 5)
- Metrics (PR 4), the evaluation script (PR 6)
- KV caching for faster generation; it can be added later if eval is too slow
- `train.gradient_checkpointing`: not needed. The frozen encoder runs under `no_grad`, so it stores no activations, and the decoder is small. The config flag stays but this PR ignores it.

## Facts this plan relies on
Checked on 2026-11-14 from the model's `config.json`:
- **Architecture:** `model_type: qwen3`, 28 layers, `hidden_size` **1024**, 16 attention heads (8 KV heads)
- **Vocab:** `vocab_size` **151,669**, the same as `len(tokenizer)`, so the decoder vocab matches the tokenizer exactly
- **Weights:** stored in bf16, about 1.2 GB
- **Attention is causal** (decoder-only LM). Each token's hidden state only covers the tokens *before* it, and only the last token (the trailing `<|endoftext|>`, which is what Qwen3-Embedding pools) has seen the whole prompt. Cross-attention over *all* positions still works: the decoder can learn to rely on the later positions. Right padding (PR 2) is safe because real tokens never attend to the pads after them.

## Design decisions to review
1. **Encoder runs in bf16 on GPU and fp32 on CPU, always in eval mode with `no_grad`.** Calling `model.train()` (which PR 5 does) won't switch the encoder to train mode, because `FrozenQwenEncoder.train()` is overridden to stay in eval. Its outputs are cast to fp32 before the bridge, so the trainable path is unaffected by encoder precision.
2. **Bridge = `Linear(1024 → d_model)` + `LayerNorm`.** This is the only connection between the encoder and decoder. Its LayerNorm keeps the scale of the encoder outputs (which come from Qwen's final norm) from destabilizing cross-attention early in training.
3. **Decoder = standard PyTorch `nn.TransformerDecoder`**, so there's no custom attention code to review:
   - **Shape:** pre-norm (`norm_first=True`), `batch_first=True`, GELU activation, a final LayerNorm
   - **Size:** `d_model=512`, 6 layers, 8 heads, `ff=2048`, dropout 0.1, all set in config
   - **Embeddings:** learned positional embeddings (`max_tgt_positions=512`). The output projection is **tied** to the token embedding: logits are computed as `F.linear(h, token_emb.weight)`, with **no separate output-head module**. Only one parameter and one `state_dict` key exist, which keeps safetensors happy (it refuses to save shared tensors). Init is normal(0, 0.02).
4. **Masks:**
   - **Causal mask** on decoder self-attention.
   - **`memory_key_padding_mask`** = `src_mask == 0` on cross-attention, so the decoder never attends to source padding.
   - **No target padding mask.** Target padding only comes *after* the real tokens, so the causal mask already hides it from real positions, and the loss ignores pad positions (`-100`). Skipping it also avoids a PyTorch edge case where fully masked rows produce NaNs.
5. **Loss is computed only on real target positions.**
   - **What changes:** the decoder's hidden states are gathered at `labels != -100` *before* the vocab projection, so logits are `(N_real, V)` rather than `(B, T, V)`. Then `loss = cross_entropy(logits, labels[real], label_smoothing=cfg.train.label_smoothing)`.
   - **Why:** the loss is identical, but memory is about 4× lower. Batches are padded to their longest target (~260–300 tokens) while the median target is 62, so full logits would be ~3 GB fp32 at batch 16 versus ~0.7 GB this way.
   - **What `forward()` returns:** loss only, unless `return_logits=True`, which tests use to get full `(B, T, V)` logits.
   - **Config change: `train.label_smoothing` defaults to `0.0`** (it was 0.1). Label smoothing trains the model to spread 10% of its probability across all 151,669 tokens. Under our T=1.0 sampling, each generated token would then have about a 10% chance of being a random vocab token, which would break nearly every diagram (≈0.9^61 ≈ 0.2% clean at the median length). The setting stays available for later experiments that decode greedily.
6. **`generate()`:**
   - **How it works:** the source is encoded **once** per batch, then the decoder re-runs on the growing prefix at each step (no KV cache). Only the **last position** is projected to the vocab at each step.
   - **Eval mode:** `generate()` switches the model to `eval()` (dropout off) and **restores the previous mode** when done, even on error. PR 5 calls it mid-training, so this can't be left to the caller.
   - **Decoding modes:** `temperature=0` → greedy (argmax). `temperature>0` → sampling from `softmax(logits / T)`, optionally with `top_p` nucleus filtering.
   - **Randomness:** uses a caller-provided `torch.Generator`, so seeded sampling is reproducible.
   - **Stopping:** each sequence stops at its first EOS. The loop ends when all sequences are done or after `min(max_new_tokens, max_tgt_positions)` tokens.
   - **Returns** token ids without BOS/EOS. Callers decode them with the tokenizer.

   `n_samples` is handled by the caller (PR 6 calls `generate` n times), which keeps this method simple.
7. **Only trainable weights are saved.** `trainable_state_dict()` returns the bridge and decoder weights (about 100M params, roughly 400 MB in fp32) and skips `encoder.*`. `load_trainable_state_dict()` loads them back and errors on missing or unexpected keys. The encoder is always re-loaded from HF by name.

**Parameter count** at the default config:

| Part | Params | Trainable |
|---|---|---|
| Encoder (Qwen3-Embedding-0.6B) | ~0.6B | no |
| Token embedding (151,669 × 512, tied with the output head) | ~77.7M | yes |
| 6 decoder layers (self-attention + cross-attention + feed-forward) | ~25M | yes |
| Bridge | ~0.5M | yes |
| **Trainable total** | **~103M** | |

## Files
```
deep_mermaid/modeling/encoder.py     FrozenQwenEncoder
deep_mermaid/modeling/decoder.py     MermaidDecoder
deep_mermaid/modeling/seq2seq.py     MermaidSeq2Seq, Seq2SeqOutput, build_model()
deep_mermaid/modeling/__init__.py    exports
deep_mermaid/config.py               (train.label_smoothing default 0.1 -> 0.0)
configs/baseline.yaml                (label_smoothing: 0.0)
tests/test_model.py
tests/conftest.py                    (+ tiny_model fixture)
pytest.ini                           (+ "slow" marker, deselected by default)
```

## Interfaces provided

### `encoder.py`
```python
class FrozenQwenEncoder(nn.Module):
    def __init__(self, model: PreTrainedModel): ...            # wraps any HF base model; freezes it
    @classmethod
    def from_pretrained(cls, name: str, dtype: torch.dtype | None = None) -> "FrozenQwenEncoder"
                                                               # dtype None -> bf16 if CUDA else fp32
    hidden_size: int                                           # 1024 for Qwen3-Embedding-0.6B
    def forward(self, src_ids, src_mask) -> Tensor             # (B, S, H) fp32, computed under no_grad
    def train(self, mode=True) -> "FrozenQwenEncoder"          # always stays in eval mode
```

### `decoder.py`
```python
class MermaidDecoder(nn.Module):
    def __init__(self, vocab_size: int, model_cfg: ModelConfig): ...
    def forward(self, tgt_in, memory, memory_mask) -> Tensor   # (B, T) ids, (B, S, D), (B, S) -> hidden (B, T, D)
    def logits(self, hidden) -> Tensor                         # (..., D) -> (..., V) via F.linear(hidden, token_emb.weight)
```
`memory_mask` uses 1 for real tokens and 0 for padding, the same convention as `Batch.src_mask`. It's inverted internally.

### `seq2seq.py`
```python
@dataclass
class Seq2SeqOutput: loss: Tensor; logits: Tensor | None

class MermaidSeq2Seq(nn.Module):
    def __init__(self, encoder: FrozenQwenEncoder, model_cfg: ModelConfig, vocab_size: int,
                 specials: SpecialTokens, label_smoothing: float = 0.0): ...
    def forward(self, batch: Batch, return_logits: bool = False) -> Seq2SeqOutput   # logits=None unless asked
    @torch.no_grad()
    def generate(self, src_ids, src_mask, *, temperature: float = 1.0, top_p: float | None = None,
                 max_new_tokens: int = 512, generator: torch.Generator | None = None) -> list[list[int]]
    def trainable_state_dict(self) -> dict[str, Tensor]
    def load_trainable_state_dict(self, sd: dict[str, Tensor]) -> None
    def num_parameters(self, trainable_only: bool = False) -> int

def build_model(cfg: Config, tokenizer) -> MermaidSeq2Seq
    # loads the encoder from cfg.model.encoder_name; vocab_size = len(tokenizer)
```
Every argument to `generate()` maps one-to-one to a `GenerationConfig` field, so PRs 5 and 6 can pass `cfg.generation` straight through.

## Tests (`tests/test_model.py`)
Tests use a tiny random Qwen3 encoder built from `Qwen3Config` (hidden 32, 2 layers, vocab 64) and a tiny decoder (`d_model=32`, 2 layers). They run on CPU in a few seconds.

- **Frozen encoder:**
  - it has 0 trainable parameters
  - it stays in eval mode after `model.train()`
  - after `loss.backward()`, the encoder has no gradients, while the bridge and decoder do
- **Forward:** the loss is finite with the right logits shape, and a `Batch` from PR 2's `Collator` works as input
- **Masking:**
  - **causal:** changing `tgt_in[:, t+1:]` doesn't change logits at positions `≤ t`
  - **source padding:** changing the token ids at padded source positions doesn't change the logits
  - **target padding:** changing the ids at padded target positions doesn't change the loss
- **Tied weights:**
  - `logits()` uses the token-embedding weight
  - the `state_dict` has exactly one key for it
  - `safetensors.torch.save_file(model.trainable_state_dict(), ...)` succeeds
- **Loss on real positions only:** it matches a reference `cross_entropy` over full `(B, T, V)` logits with `ignore_index=-100`, with and without label smoothing
- **Overfitting:** on a 4-example batch, about 300 Adam steps drive the loss near zero, and greedy `generate()` reproduces all 4 targets exactly. This is the key end-to-end correctness check.
- **`generate()`:**
  - it stops at EOS and never returns BOS/EOS
  - it respects `max_new_tokens` and the position cap
  - `temperature=0` is deterministic
  - the same seed gives the same samples, and different seeds give different ones
  - `top_p` very small behaves like greedy
  - called while the model is in train mode, it runs with dropout off (the same output as in eval mode) and leaves the model in train mode afterwards
- **State dict:** `trainable_state_dict()` has no `encoder.*` keys, and loading it into a fresh model gives identical logits. Missing keys raise an error.
- **`@pytest.mark.slow`** (opt-in, downloads 1.2 GB, run with `pytest -m slow`): the real encoder loads with `hidden_size == 1024`, and a forward pass on one real `Batch` gives a finite loss.

## Acceptance criteria
- `pytest` passes, with the slow test deselected by default.
- `pytest -m slow` passes on a machine with network access.
- `build_model(load_config("configs/baseline.yaml"), tokenizer)` reports about 103M trainable params and about 0.7B total.

## Review checklist
- [ ] OK with the standard `nn.TransformerDecoder` (pre-norm, GELU, learned positions, tied embeddings), decision 3
- [ ] OK with no target padding mask, relying on the causal mask + `-100` labels (decision 4)
- [ ] OK with no KV cache in `generate()` for now (decision 6)
- [ ] OK with checkpoints holding only the bridge + decoder weights (decision 7)
- [ ] OK with changing the `train.label_smoothing` default to `0.0` because of T=1.0 sampling (decision 5)
