"""Tokenizer setup, special token ids and the tokenized Dataset."""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass

import torch

from deep_mermaid.config import DataConfig, ModelConfig
from deep_mermaid.contracts import Example

log = logging.getLogger(__name__)

BOS_TOKEN = "<|im_start|>"
EOS_TOKEN = "<|im_end|>"
PAD_TOKEN = "<|endoftext|>"


@dataclass(frozen=True)
class SpecialTokens:
    pad_id: int
    bos_id: int
    eos_id: int


def load_tokenizer(model_cfg: ModelConfig):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_cfg.encoder_name)
    tok.padding_side = "right"
    return tok


def special_tokens(tokenizer) -> SpecialTokens:
    """Decoder start/end/pad ids, reusing existing Qwen tokens (no vocab resize)."""
    ids = {}
    for name, tok in (("bos", BOS_TOKEN), ("eos", EOS_TOKEN), ("pad", PAD_TOKEN)):
        i = tokenizer.convert_tokens_to_ids(tok)
        if i is None or i == getattr(tokenizer, "unk_token_id", None):
            raise ValueError(f"tokenizer has no {tok!r} token (needed as {name})")
        ids[name] = i
    if len(set(ids.values())) != 3:
        raise ValueError(f"special tokens must be distinct, got {ids}")
    return SpecialTokens(pad_id=ids["pad"], bos_id=ids["bos"], eos_id=ids["eos"])


def encode_source(tokenizer, data_cfg: DataConfig, text: str) -> list[int]:
    """Instruct prefix + text, with Qwen's trailing <|endoftext|> kept."""
    return tokenizer(data_cfg.instruct_prefix + text)["input_ids"]


def encode_target(tokenizer, code: str) -> list[int]:
    """Code tokens only; collate adds BOS/EOS."""
    return tokenizer(code, add_special_tokens=False)["input_ids"]


class MermaidDataset(torch.utils.data.Dataset):
    """Tokenizes eagerly and drops pairs over the length limits.

    ``examples[i]`` is the Example behind item ``i``; val/test loaders do not
    shuffle, so eval can match generations to examples by position.
    """

    def __init__(self, examples: list[Example], tokenizer, data_cfg: DataConfig,
                 specials: SpecialTokens, split: str):
        self.split = split
        self.specials = specials
        self.examples: list[Example] = []
        self._items: list[dict] = []
        n_src = n_tgt = 0
        for ex in examples:
            src = encode_source(tokenizer, data_cfg, ex["text"])
            tgt = encode_target(tokenizer, ex["code"])
            if len(src) > data_cfg.max_src_len:
                n_src += 1
                continue
            if len(tgt) + 1 > data_cfg.max_tgt_len:  # +1 for the EOS collate appends
                n_tgt += 1
                continue
            self.examples.append(ex)
            self._items.append({"src_ids": src, "tgt_ids": tgt, "diagram_type": ex["diagram_type"]})
        self.n_dropped = n_src + n_tgt
        self.drops = {"overlong_src": n_src, "overlong_tgt": n_tgt}
        if self.n_dropped and split in ("val", "test"):
            log.warning(
                "dropped %d/%d %s examples longer than max_src_len=%d / max_tgt_len=%d "
                "(src=%d, tgt=%d); eval set is smaller than the full split",
                self.n_dropped, len(examples), split, data_cfg.max_src_len,
                data_cfg.max_tgt_len, n_src, n_tgt,
            )
        elif self.n_dropped:
            log.info("%s: dropped %d overlong pairs (src=%d, tgt=%d)", split, self.n_dropped, n_src, n_tgt)

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, i: int) -> dict:
        return self._items[i]

    def subset(self, indices: list[int]) -> "MermaidDataset":
        """A dataset holding items ``indices`` (in that order), without re-tokenizing."""
        sub = copy.copy(self)
        sub.examples = [self.examples[i] for i in indices]
        sub._items = [self._items[i] for i in indices]
        sub.n_dropped, sub.drops = 0, {"overlong_src": 0, "overlong_tgt": 0}
        return sub
