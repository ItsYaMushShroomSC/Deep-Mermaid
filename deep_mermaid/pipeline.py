"""The full structure-aware model: Part 1 (description -> graph) then Part 2 (graph -> code).

docs/plans/structured/007-pipeline-eval.md. ``StructuredPipeline.generate`` gives one record per
(example, sample) in the same shape as ``evaluation.generate_predictions`` gives for the baseline,
so both go through the same scoring (``evaluation.score_records``).

Nothing is dropped: a graph longer than ``part2.max_graph_len`` is cut there ("cut"), and a graph
the renderer can't serialize (say, a type its vocab doesn't know) renders as empty code
("unserializable"), which scores as an invalid diagram.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

from deep_mermaid.config import Config, GenerationConfig
from deep_mermaid.graph.schema import Graph

log = logging.getLogger(__name__)

OK, CUT, UNSERIALIZABLE = "ok", "cut", "unserializable"
GRAPH_STATUSES = (OK, CUT, UNSERIALIZABLE)


class PipelineError(ValueError):
    """The two checkpoints can't be joined (different graph vocab or tokenizer)."""


# ------------------------------------------------------------------ Part 2 on any graphs

def serialize_graphs(model, graphs: list[Graph], tokenize, max_len: int) -> tuple[list[dict], list[str]]:
    """Renderer inputs for ``graphs`` plus each graph's status (ok / cut / unserializable)."""
    from deep_mermaid.graph.serialize import SerializeError

    items, status = [], []
    for k, g in enumerate(graphs):
        try:
            ids, slots = model.gt.serialize(g, tokenize)
            st = OK
        except SerializeError as e:
            log.warning("graph %d can't be serialized: %s", k, e)
            ids, slots, st = [model.gt.id("type", model.hv.types[0])], [0], UNSERIALIZABLE
        if len(ids) > max_len:
            ids, slots, st = ids[:max_len], slots[:max_len], CUT
        items.append({"src_ids": ids, "src_slots": slots})
        status.append(st)
    return items, status


@torch.no_grad()
def render_graphs(model, graphs: list[Graph], tokenizer, *, max_len: int, temperature: float,
                  top_p: Optional[float], max_new_tokens: int, generator: Optional[torch.Generator] = None,
                  device=None, batch_size: int = 32, items: Optional[tuple[list[dict], list[str]]] = None,
                  ) -> tuple[list[str], list[str]]:
    """Code for each graph with a Part 2 renderer, in order. Returns (codes, statuses).

    ``items``: serialize_graphs() output to reuse (e.g. several samples of the same graphs).
    """
    from deep_mermaid.data.graph_inputs import qwen_tokenize
    from deep_mermaid.training.part2_eval import render_texts

    device = device or next(model.parameters()).device
    inputs, status = items or serialize_graphs(model, graphs, qwen_tokenize(tokenizer), max_len)

    class Items:  # what render_texts needs from a dataset
        specials = model.specials

        def __getitem__(self, i):
            return inputs[i]

    codes = render_texts(model, Items(), list(range(len(inputs))), tokenizer, temperature=temperature, top_p=top_p,
                         max_new_tokens=max_new_tokens, generator=generator, device=device, batch_size=batch_size)
    return [("" if st == UNSERIALIZABLE else c) for c, st in zip(codes, status)], status


# ------------------------------------------------------------------ the pipeline

@dataclass
class StructuredPipeline:
    part1: torch.nn.Module
    part2: torch.nn.Module
    cfg1: Config
    cfg2: Config
    meta1: dict
    meta2: dict
    dir1: Path
    dir2: Path

    @classmethod
    def load(cls, part1_ckpt: str | Path, part2_ckpt: str | Path, device=None, api=None) -> "StructuredPipeline":
        """Each checkpoint: a best/ folder, its run folder, or a W&B artifact reference
        ("<entity>/<project>/model-<run_id>:best", downloaded first)."""
        from deep_mermaid.evaluation import resolve_checkpoint
        from deep_mermaid.training.checkpoint import load_best

        dirs = [resolve_checkpoint(str(p), api=api) for p in (part1_ckpt, part2_ckpt)]
        m1, c1, meta1 = load_best(dirs[0], device=device)
        m2, c2, meta2 = load_best(dirs[1], device=device)
        return cls.join(m1, m2, c1, c2, meta1, meta2, dirs[0], dirs[1])

    @classmethod
    def join(cls, m1, m2, c1: Config, c2: Config, meta1: Optional[dict] = None, meta2: Optional[dict] = None,
             dir1: Path = Path("."), dir2: Path = Path(".")) -> "StructuredPipeline":
        """Check the two parts fit together, then wrap them."""
        if c1.model.arch != "part1":
            raise PipelineError(f"{dir1} is a {c1.model.arch} checkpoint, not Part 1")
        if c2.model.arch != "part2":
            raise PipelineError(f"{dir2} is a {c2.model.arch} checkpoint, not Part 2")
        if m1.hv.raw != m2.hv.raw:  # the renderer must read the graphs Part 1 writes
            raise PipelineError("Part 1 and Part 2 were trained with different graph vocabularies "
                                f"({dir1}/graph_vocab.yaml vs {dir2}/graph_vocab.yaml)")
        if c1.model.encoder_name != c2.model.encoder_name:
            raise PipelineError(f"different tokenizers: {c1.model.encoder_name} vs {c2.model.encoder_name}")
        return cls(m1.eval(), m2.eval(), c1, c2, meta1 or {}, meta2 or {}, Path(dir1), Path(dir2))

    def eval_config(self, overrides: Optional[list[str]] = None) -> Config:
        """Part 1's config (its data: same rows as the baseline, with gold graphs), with the renderer's
        decoding (``part2.temperature``, greedy by default) as ``generation``, then ``overrides``."""
        from deep_mermaid.config import config_from_dict, config_to_dict

        d = config_to_dict(self.cfg1)
        d["generation"] = {**config_to_dict(self.cfg2)["generation"], "temperature": self.cfg2.part2.temperature}
        return config_from_dict(d, overrides or [])

    @torch.no_grad()
    def generate(self, dataset, tokenizer, gen_cfg: GenerationConfig, *, threshold: Optional[float] = None,
                 gold_type: bool = False, batch_size: int = 32, device=None) -> list[dict]:
        """One record per (example, sample) in dataset order: the baseline's record fields plus
        ``graph`` (predicted graph JSON), ``graph_type`` (Part 1's type) and ``graph_status``.

        Part 1 is deterministic, so its graphs are predicted once and rendered ``n_samples`` times;
        sample k renders with a CPU generator seeded ``gen_cfg.seed + k``, as the baseline does.
        """
        from deep_mermaid.data.graph_inputs import qwen_tokenize
        from deep_mermaid.modeling.part1_decode import predict_dataset

        device = device or next(self.part1.parameters()).device
        thr = self.cfg1.part1.exist_threshold if threshold is None else threshold
        preds = predict_dataset(self.part1, dataset, tokenizer, threshold=thr, gold_type=gold_type,
                                batch_size=batch_size, device=device, log_every=10,
                                link_threshold=self.cfg1.part1.link_threshold,
                                merge_duplicates=self.cfg1.part1.merge_duplicates,
                                link_floor=self.cfg1.part1.link_floor)
        graphs = [p.graph for p in preds]
        log.info("Part 1: %d graphs", len(graphs))
        items = serialize_graphs(self.part2, graphs, qwen_tokenize(tokenizer), self.cfg2.part2.max_graph_len)
        records = []
        for k in range(gen_cfg.n_samples):
            gen = torch.Generator().manual_seed(gen_cfg.seed + k)
            codes, status = render_graphs(self.part2, graphs, tokenizer, max_len=self.cfg2.part2.max_graph_len,
                                          temperature=gen_cfg.temperature, top_p=gen_cfg.top_p,
                                          max_new_tokens=gen_cfg.max_new_tokens, generator=gen, device=device,
                                          batch_size=batch_size, items=items)
            for ex, g, code, st in zip(dataset.examples, graphs, codes, status):
                records.append({"id": ex["id"], "sample": k, "text": ex["text"], "ref": ex["code"], "pred": code,
                                "diagram_type": ex["diagram_type"], "source": ex["source"],
                                "graph": g.to_json(), "graph_type": g.diagram_type, "graph_status": st})
        return records

    def meta(self) -> dict:
        """What metrics.json and W&B record about the two checkpoints."""
        def part(meta: dict, d: Path) -> dict:
            return {k: meta.get(k) for k in ("step", "val_loss", "run_id")} | {"path": str(d)}

        return {"pipeline": True, "part1": part(self.meta1, self.dir1), "part2": part(self.meta2, self.dir2)}


def pipeline_health(records: list[dict]) -> dict:
    """Graph statuses and Part 1's type accuracy, overall and per gold type (sample 0 only:
    Part 1's graphs are the same for every sample)."""
    rows = [r for r in records if r.get("sample", 0) == 0]

    def block(rs: list[dict]) -> dict:
        n = len(rs)
        out = {"n": n, "graph_type_acc": sum(r["graph_type"] == r["diagram_type"] for r in rs) / max(n, 1)}
        out.update({st: sum(r["graph_status"] == st for r in rs) for st in GRAPH_STATUSES})
        return out

    types = sorted({r["diagram_type"] for r in rows})
    return {"overall": block(rows), "per_type": {t: block([r for r in rows if r["diagram_type"] == t]) for t in types}}
