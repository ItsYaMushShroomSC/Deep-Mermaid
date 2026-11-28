"""Frozen encoder + bridge + decoder: loss for training, generate() for eval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from deep_mermaid.config import Config, ModelConfig
from deep_mermaid.contracts import IGNORE_INDEX, Batch
from deep_mermaid.data.dataset import SpecialTokens, special_tokens
from deep_mermaid.modeling.decoder import MermaidDecoder
from deep_mermaid.modeling.encoder import FrozenQwenEncoder
from deep_mermaid.modeling.generation import decode, pick


@dataclass
class Seq2SeqOutput:
    loss: torch.Tensor
    logits: Optional[torch.Tensor] = None  # (B, T, V), only when return_logits=True


class MermaidSeq2Seq(nn.Module):
    def __init__(self, encoder: FrozenQwenEncoder, model_cfg: ModelConfig, vocab_size: int,
                 specials: SpecialTokens, label_smoothing: float = 0.0):
        super().__init__()
        self.encoder = encoder
        self.bridge = nn.Sequential(nn.Linear(encoder.hidden_size, model_cfg.d_model),
                                    nn.LayerNorm(model_cfg.d_model))
        self.decoder = MermaidDecoder(vocab_size, model_cfg)
        self.specials = specials
        self.label_smoothing = label_smoothing

    # ------------------------------------------------------------------ core

    def encode(self, src_ids: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
        return self.bridge(self.encoder(src_ids, src_mask))

    def forward(self, batch: Batch, return_logits: bool = False) -> Seq2SeqOutput:
        if batch.memory is not None:  # cached frozen-encoder states (PR 5): skip the encoder
            memory = self.bridge(batch.memory.float())
        else:
            memory = self.encode(batch.src_ids, batch.src_mask)
        hidden = self.decoder(batch.tgt_in, memory, batch.src_mask)
        # Project to the vocab only at real target positions: same loss, far
        # less memory than (B, T, V) logits over mostly-padding rows.
        real = batch.labels != IGNORE_INDEX
        logits_real = self.decoder.logits(hidden[real])
        loss = F.cross_entropy(logits_real.float(), batch.labels[real],
                               label_smoothing=self.label_smoothing)
        return Seq2SeqOutput(loss=loss, logits=self.decoder.logits(hidden) if return_logits else None)

    # ------------------------------------------------------------ generation

    @torch.no_grad()
    def generate(self, src_ids: torch.Tensor, src_mask: torch.Tensor, *, temperature: float = 1.0,
                 top_p: Optional[float] = None, max_new_tokens: int = 512,
                 generator: Optional[torch.Generator] = None, use_cache: bool = True) -> list[list[int]]:
        """Return generated token ids per example, without BOS/EOS.

        temperature=0 -> greedy. Runs in eval mode and restores the previous
        mode afterwards (PR 5 calls this mid-training). use_cache=True decodes
        incrementally with a KV cache (same outputs, much faster);
        use_cache=False re-runs the decoder on the whole prefix each step.
        """
        was_training = self.training
        self.eval()
        try:
            return decode(self.decoder, self.encode(src_ids, src_mask), src_mask, self.specials,
                          temperature=temperature, top_p=top_p, max_new_tokens=max_new_tokens,
                          generator=generator, use_cache=use_cache)
        finally:
            self.train(was_training)

    _pick = staticmethod(pick)

    # ----------------------------------------------------------- checkpoints

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Bridge + decoder weights only; the frozen encoder is re-loaded by name."""
        return {k: v for k, v in self.state_dict().items() if not k.startswith("encoder.")}

    def load_trainable_state_dict(self, sd: dict[str, torch.Tensor]) -> None:
        bad = [k for k in sd if k.startswith("encoder.")]
        if bad:
            raise KeyError(f"checkpoint unexpectedly contains encoder weights: {bad[:3]}")
        result = self.load_state_dict(sd, strict=False)
        missing = [k for k in result.missing_keys if not k.startswith("encoder.")]
        if missing or result.unexpected_keys:
            raise KeyError(f"checkpoint mismatch: missing={missing}, unexpected={result.unexpected_keys}")

    def num_parameters(self, trainable_only: bool = False) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)


def build_model(cfg: Config, tokenizer) -> MermaidSeq2Seq:
    if not cfg.model.freeze_encoder:
        raise NotImplementedError("the baseline only supports a frozen encoder (model.freeze_encoder=true)")
    encoder = FrozenQwenEncoder.from_pretrained(cfg.model.encoder_name)
    return MermaidSeq2Seq(encoder, cfg.model, len(tokenizer), special_tokens(tokenizer),
                          label_smoothing=cfg.train.label_smoothing)
