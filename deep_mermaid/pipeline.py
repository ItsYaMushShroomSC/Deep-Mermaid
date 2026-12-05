"""The full structure-aware model: Part 1 (description -> graph) then Part 2 (graph -> code).

docs/plans/structured/007-pipeline-eval.md. ``StructuredPipeline.generate`` gives one record per
(example, sample) in the same shape as ``evaluation.generate_predictions`` gives for the baseline,
so both go through the same scoring (``evaluation.score_records``).

Nothing is dropped: a graph longer than ``part2.max_graph_len`` is cut there ("cut"), and a graph
the renderer can't serialize (say, a type its vocab doesn't know) renders as empty code
("unserializable"), which scores as an invalid diagram.

Ablations (plan 008):
- ``part2=None`` (``--renderer rule``, A2): graphs are drawn by the rule-based ``graph/render.py``.
  A graph it can't draw becomes empty code ("unserializable").
- ``graphs="gold"`` renders each row's gold graph instead of Part 1's (A2's upper bound), and
  ``graphs="empty"`` renders a graph with only the diagram type (A1's ignores-the-graph check).
- A renderer trained with ``part2.drop_relations`` gets its graphs without relations, and one with
  ``part2.use_description`` also gets each row's description.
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
GRAPH_SOURCES = ("predicted", "gold", "empty")
RULE = "rule"  # the rule-based renderer, in place of a Part 2 checkpoint


class PipelineError(ValueError):
    """The two checkpoints can't be joined (different graph vocab or tokenizer)."""


# ------------------------------------------------------------------ Part 2 on any graphs

def serialize_graphs(model, graphs: list[Graph], tokenize, max_len: int) -> tuple[list[dict], list[str]]:
    """Renderer inputs for ``graphs`` plus each graph's status (ok / cut / unserializable)."""
    from deep_mermaid.graph.serialize import SerializeError

    items, status = [], []
    for k, g in enumerate(graphs):
        try:
            ids, slots = model.gt.serialize(model.input_graph(g), tokenize)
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


def rule_render(graphs: list[Graph]) -> tuple[list[str], list[str]]:
    """Code for each graph from the rule-based renderer (A2). Returns (codes, statuses)."""
    from deep_mermaid.graph.render import render

    codes, status = [], []
    for k, g in enumerate(graphs):
        try:
            codes.append(render(g))
            status.append(OK)
        except Exception as e:  # noqa: BLE001 - a predicted graph can be anything
            log.warning("graph %d can't be drawn by the rule-based renderer: %s", k, e)
            codes.append("")
            status.append(UNSERIALIZABLE)
    return codes, status


def source_graphs(dataset, preds: list[Graph], graphs: str) -> list[Graph]:
    """The graphs to render: Part 1's (``predicted``), the gold ones, or type-only ``empty`` graphs."""
    if graphs == "predicted":
        return preds
    if graphs == "gold":
        missing = [ex["id"] for ex in dataset.examples if not ex.get("graph")]
        if missing:
            raise PipelineError(f"--graphs gold needs the dataset's graph column ({len(missing)} rows have none)")
        return [Graph.from_json(ex["graph"]) for ex in dataset.examples]
    if graphs == "empty":
        return [Graph(g.diagram_type) for g in preds]
    raise ValueError(f"graphs must be one of {GRAPH_SOURCES}, got {graphs!r}")


# ------------------------------------------------------------------ the pipeline

@dataclass
class StructuredPipeline:
    part1: torch.nn.Module
    part2: Optional[torch.nn.Module]  # None: the rule-based renderer (A2)
    cfg1: Config
    cfg2: Optional[Config]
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

        if str(part2_ckpt) == RULE:  # A2: rule-based renderer, no Part 2
            d1 = resolve_checkpoint(str(part1_ckpt), api=api)
            m1, c1, meta1 = load_best(d1, device=device)
            return cls.join(m1, None, c1, None, meta1, None, d1, Path(RULE))
        dirs = [resolve_checkpoint(str(p), api=api) for p in (part1_ckpt, part2_ckpt)]
        m1, c1, meta1 = load_best(dirs[0], device=device)
        m2, c2, meta2 = load_best(dirs[1], device=device)
        return cls.join(m1, m2, c1, c2, meta1, meta2, dirs[0], dirs[1])

    @classmethod
    def join(cls, m1, m2, c1: Config, c2: Config, meta1: Optional[dict] = None, meta2: Optional[dict] = None,
             dir1: Path = Path("."), dir2: Path = Path(".")) -> "StructuredPipeline":
        """Check the two parts fit together, then wrap them. ``m2=None``: the rule-based renderer (A2)."""
        if c1.model.arch != "part1":
            raise PipelineError(f"{dir1} is a {c1.model.arch} checkpoint, not Part 1")
        if m2 is None:
            return cls(m1.eval(), None, c1, None, meta1 or {}, {}, Path(dir1), Path(dir2))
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
        if self.cfg2 is not None:
            d["generation"] = {**config_to_dict(self.cfg2)["generation"], "temperature": self.cfg2.part2.temperature}
        else:  # rule-based renderer: deterministic, so tag the run as greedy
            d["generation"] = {**d["generation"], "temperature": 0.0, "n_samples": 1}
        return config_from_dict(d, overrides or [])

    @torch.no_grad()
    def generate(self, dataset, tokenizer, gen_cfg: GenerationConfig, *, threshold: Optional[float] = None,
                 gold_type: bool = False, batch_size: int = 32, device=None, graphs: str = "predicted") -> list[dict]:
        """One record per (example, sample) in dataset order: the baseline's record fields plus
        ``graph`` (predicted graph JSON), ``graph_type`` (Part 1's type) and ``graph_status``.

        Part 1 is deterministic, so its graphs are predicted once and rendered ``n_samples`` times;
        sample k renders with a CPU generator seeded ``gen_cfg.seed + k``, as the baseline does.
        ``graphs``: what gets rendered, see ``source_graphs`` (``graph`` in each record is what was rendered).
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
        pred_types = [p.graph.diagram_type for p in preds]
        graph_list = source_graphs(dataset, [p.graph for p in preds], graphs)
        log.info("Part 1: %d graphs (rendering %s graphs)", len(graph_list), graphs)
        items = None
        if self.part2 is not None:
            items = serialize_graphs(self.part2, graph_list, qwen_tokenize(tokenizer), self.cfg2.part2.max_graph_len)
            if self.part2.use_description:  # A1/A3: the renderer also reads the description
                for it, row in zip(items[0], (dataset[i] for i in range(len(dataset)))):
                    it["desc_ids"] = row["src_ids"]
        records = []
        for k in range(gen_cfg.n_samples):
            if self.part2 is None:
                codes, status = rule_render(graph_list)
            else:
                gen = torch.Generator().manual_seed(gen_cfg.seed + k)
                codes, status = render_graphs(self.part2, graph_list, tokenizer,
                                              max_len=self.cfg2.part2.max_graph_len,
                                              temperature=gen_cfg.temperature, top_p=gen_cfg.top_p,
                                              max_new_tokens=gen_cfg.max_new_tokens, generator=gen, device=device,
                                              batch_size=batch_size, items=items)
            for ex, g, t, code, st in zip(dataset.examples, graph_list, pred_types, codes, status):
                records.append({"id": ex["id"], "sample": k, "text": ex["text"], "ref": ex["code"], "pred": code,
                                "diagram_type": ex["diagram_type"], "source": ex["source"],
                                "graph": g.to_json(), "graph_type": t, "graph_status": st})
        return records

    def meta(self) -> dict:
        """What metrics.json and W&B record about the two checkpoints."""
        def part(meta: dict, d: Path) -> dict:
            return {k: meta.get(k) for k in ("step", "val_loss", "run_id")} | {"path": str(d)}

        p2 = {"renderer": RULE} if self.part2 is None else part(self.meta2, self.dir2)
        return {"pipeline": True, "part1": part(self.meta1, self.dir1), "part2": p2}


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
