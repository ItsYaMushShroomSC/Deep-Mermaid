"""Autoregressive decoding over encoder memory, shared by the baseline and the renderer (plan 006).

Moved out of ``MermaidSeq2Seq.generate`` unchanged; tests/test_kv_cache.py and
tests/test_model.py check the baseline still decodes the same.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

from deep_mermaid.data.dataset import SpecialTokens
from deep_mermaid.modeling.decoder import MermaidDecoder


@torch.no_grad()
def decode(decoder: MermaidDecoder, memory: torch.Tensor, memory_mask: torch.Tensor, specials: SpecialTokens, *,
           temperature: float = 1.0, top_p: Optional[float] = None, max_new_tokens: int = 512,
           generator: Optional[torch.Generator] = None, use_cache: bool = True,
           logits_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None) -> list[list[int]]:
    """Generated token ids per example, without BOS/EOS. The caller sets eval mode.

    temperature=0 -> greedy. use_cache=True decodes incrementally with a KV cache
    (same outputs, much faster). ``logits_fn`` maps hidden states to logits
    (default: the decoder's tied output layer).
    """
    logits_fn = logits_fn or decoder.logits
    B, device = memory.shape[0], memory.device
    sp = specials
    seq = torch.full((B, 1), sp.bos_id, dtype=torch.long, device=device)
    done = torch.zeros(B, dtype=torch.bool, device=device)
    if use_cache:
        memory_kv = decoder.precompute_memory_kv(memory)
        cache = decoder.empty_cache()
    for pos in range(min(max_new_tokens, decoder.max_positions)):
        if use_cache:
            hidden = decoder.step(seq[:, -1], pos, memory_kv, memory_mask, cache)
        else:
            hidden = decoder(seq, memory, memory_mask)[:, -1]
        logits = logits_fn(hidden).float()
        nxt = pick(logits, temperature, top_p, generator)
        nxt = torch.where(done, torch.full_like(nxt, sp.pad_id), nxt)
        seq = torch.cat([seq, nxt[:, None]], dim=1)
        done |= nxt == sp.eos_id
        if bool(done.all()):
            break

    out = []
    for row in seq[:, 1:].tolist():
        out.append(row[: row.index(sp.eos_id)] if sp.eos_id in row else row)
    return out


def pick(logits: torch.Tensor, temperature: float, top_p: Optional[float],
         generator: Optional[torch.Generator]) -> torch.Tensor:
    if temperature <= 0:
        return logits.argmax(dim=-1)
    probs = torch.softmax(logits / temperature, dim=-1)
    if top_p is not None and top_p < 1.0:
        sorted_p, idx = probs.sort(dim=-1, descending=True)
        # Drop tokens once the mass *before* them already exceeds top_p
        # (always keeps the most likely token).
        drop = (sorted_p.cumsum(dim=-1) - sorted_p) > top_p
        sorted_p = sorted_p.masked_fill(drop, 0.0)
        probs = torch.zeros_like(probs).scatter(-1, idx, sorted_p)
    if generator is not None and generator.device != probs.device:
        return torch.multinomial(probs.cpu(), 1, generator=generator).squeeze(-1).to(probs.device)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)
