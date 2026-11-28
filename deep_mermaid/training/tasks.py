"""What the training loop needs to know about each model (plan 005, decision 3).

The loop in loop.py is model-agnostic: data preparation, the loss call,
validation, the periodic generation check, extra checkpoint files and the
--overfit verdict come from a task. ``BaselineTask`` is exactly the baseline's
behaviour before PR 5b; ``Part1Task`` is the structural predictor.
"""

from __future__ import annotations

import logging
from typing import Optional

import yaml

from deep_mermaid.config import Config

log = logging.getLogger(__name__)

VOCAB_FILE = "graph_vocab.yaml"


class BaselineTask:
    name = "baseline"

    def __init__(self, cfg: Config, tokenizer):
        self.cfg, self.tokenizer = cfg, tokenizer

    def prepare(self, model, datasets: dict, accelerator) -> tuple:
        """(train items, val items, collate fn); also sets ``self.gen_dataset``."""
        from deep_mermaid.data.collate import Collator
        from deep_mermaid.training.encoder_cache import CachedDataset, build_or_load

        train_ds, val_ds = datasets["train"], datasets["val"]
        self.gen_dataset = val_ds  # uncached: generate() runs the real encoder
        if self.cfg.train.cache_encoder:
            with accelerator.main_process_first():
                cache = build_or_load(model.encoder, {"train": train_ds, "val": val_ds}, self.cfg,
                                      _tok_name(self.tokenizer), accelerator.device)
            return (CachedDataset(train_ds, cache["train"]), CachedDataset(val_ds, cache["val"]),
                    Collator(train_ds.specials))
        return train_ds, val_ds, Collator(train_ds.specials)

    def loss(self, model, batch):
        return model(batch).loss, {}

    def val_metrics(self, model, loader, accelerator) -> dict:
        from deep_mermaid.training.evaluation import val_loss

        v = val_loss(model, loader, accelerator)
        return {"loss": v["loss"], "ppl": v["ppl"]}

    def gen_check(self, model, idx: list[int], overfit: bool, device) -> tuple[dict, list[dict]]:
        from deep_mermaid.training.evaluation import gen_eval

        return gen_eval(model, self.gen_dataset, idx, self.tokenizer, self.cfg.generation,
                        temperature=0.0 if overfit else None, validator_dir=self.cfg.eval.validator_dir,
                        device=device)

    def format(self, metrics: dict) -> str:
        from deep_mermaid.eval.metrics import format_table

        return format_table(metrics)

    def best_files(self, model) -> dict[str, str]:
        return {}

    def overfit_verdict(self, result) -> tuple[bool, str]:
        """Pass criteria of plan 05-train.md, decision 10."""
        m = result.gen_metrics["overall"] if result.gen_metrics else {}
        train_loss = result.val_history[-1][1] if result.val_history else float("inf")  # val set == train set
        em, valid = m.get("exact_match", 0.0), m.get("validity")
        ok = train_loss < 0.05 and em >= 0.95 and (valid is None or valid == 1.0)
        return ok, (f"loss {train_loss:.4f} (< 0.05), exact match {em:.1%} (>= 95%), "
                    f"validity {'n/a' if valid is None else f'{valid:.1%}'} (100%)")


class Part1Task:
    """Structural predictor: graph targets, label-embedding cache, Hungarian losses, graph check."""

    name = "part1"

    def __init__(self, cfg: Config, tokenizer, hv=None):
        from deep_mermaid.graph.head_vocab import HeadVocab
        from deep_mermaid.training.part1_loss import Part1Criterion

        self.cfg, self.tokenizer = cfg, tokenizer
        self.hv = hv or HeadVocab.load(cfg.part1.vocab_path)
        self.crit = Part1Criterion(cfg.part1)

    def prepare(self, model, datasets: dict, accelerator) -> tuple:
        from deep_mermaid.data.graph_targets import GraphCollator, GraphDataset, qwen_tokenize
        from deep_mermaid.training import label_cache
        from deep_mermaid.training.encoder_cache import CachedDataset, build_or_load

        self.hv = model.hv  # targets must use the model's own head vocab (it may come from a checkpoint)
        train_ds, val_ds = datasets["train"], datasets["val"]
        if self.cfg.train.cache_encoder:
            if model.encoder is None:
                raise ValueError("train.cache_encoder=true needs the frozen encoder; build Part 1 with "
                                 "load_encoder=True or set train.cache_encoder=false")
            with accelerator.main_process_first():
                cache = build_or_load(model.encoder, {"train": train_ds, "val": val_ds}, self.cfg,
                                      _tok_name(self.tokenizer), accelerator.device)
            train_ds, val_ds = CachedDataset(train_ds, cache["train"]), CachedDataset(val_ds, cache["val"])
        tok = qwen_tokenize(self.tokenizer)
        train_g, val_g = GraphDataset(train_ds, self.hv, tok), GraphDataset(val_ds, self.hv, tok)
        table = index = None
        if model.encoder is not None:
            labels = sorted(set(train_g.all_labels()) | set(val_g.all_labels()))
            with accelerator.main_process_first():
                table, index = label_cache.build_or_load(model.encoder, self.tokenizer, labels,
                                                         self.cfg.model.encoder_name, self.cfg.part1.label_cache_dir,
                                                         accelerator.device)
        else:
            log.warning("model has no encoder: training without the label-embedding cost and loss")
        self.gen_dataset = val_g  # cached memory, so the graph check skips the encoder
        return train_g, val_g, GraphCollator(train_g.specials, table, index)

    def loss(self, model, batch):
        out = model(batch, type_ids=batch.type_ids, criterion=self.crit)
        return out.loss, out.parts

    def val_metrics(self, model, loader, accelerator) -> dict:
        from deep_mermaid.training.part1_eval import part1_val_loss

        return part1_val_loss(model, loader, self.crit, accelerator)

    def gen_check(self, model, idx: list[int], overfit: bool, device) -> tuple[dict, list[dict]]:
        from deep_mermaid.training.part1_eval import graph_check

        return graph_check(model, self.gen_dataset, idx, self.tokenizer, self.cfg.part1.exist_threshold, device)

    def format(self, metrics: dict) -> str:
        from deep_mermaid.training.part1_eval import format_graph_table

        return format_graph_table(metrics)

    def best_files(self, model) -> dict[str, str]:
        """The model's vocab travels with best/ and last/, so head indices keep their meaning (architecture §3)."""
        return {VOCAB_FILE: yaml.safe_dump(model.hv.raw, sort_keys=False, allow_unicode=True)}

    def overfit_verdict(self, result) -> tuple[bool, str]:
        m = result.gen_metrics["overall"] if result.gen_metrics else {}
        exact = m.get("graph_exact", 0.0)
        return exact >= 0.95, (f"graph exact match {exact:.1%} (>= 95%), entity F1 {m.get('entity_f1', 0):.1%}, "
                               f"relation F1 {m.get('relation_f1', 0):.1%}")


def make_task(cfg: Config, tokenizer, hv=None):
    if cfg.model.arch == "part1":
        return Part1Task(cfg, tokenizer, hv)
    return BaselineTask(cfg, tokenizer)


def _tok_name(tokenizer) -> str:
    return getattr(tokenizer, "name_or_path", type(tokenizer).__name__)


def load_head_vocab(ckpt_dir) -> Optional[object]:
    """The HeadVocab saved in a Part 1 checkpoint (best/ or last/), or None if it has none."""
    from pathlib import Path

    from deep_mermaid.graph.head_vocab import HeadVocab

    p = Path(ckpt_dir) / VOCAB_FILE
    return HeadVocab.load(p) if p.exists() else None
