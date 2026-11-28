"""Part 1 validation: loss over all of val, and the graph check on a val subset (plan 005, step 7).

The graph check is for monitoring during training. The full graph metrics on
both models belong to issue #21.
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict

import torch

from deep_mermaid.graph.schema import Graph, graphs_equal, normalize_label
from deep_mermaid.graph.vocab import apply_vocab
from deep_mermaid.training.part1_loss import PART_KEYS

log = logging.getLogger(__name__)

GRAPH_KEYS = ("graph_exact", "type_acc", "entity_f1", "relation_f1")
PRED_BATCH_SIZE = 32
N_SAMPLE_ROWS = 10


@torch.no_grad()
def part1_val_loss(model, loader, crit, accelerator=None) -> dict:
    """Example-weighted mean loss (and loss parts) over the whole loader, conditioned on the gold type.

    Each part is averaged over the examples of the batches that reported it. Every process reduces
    the same fixed key list, so multi-GPU runs can't disagree on the tensor size.
    """
    keys = ("loss", *PART_KEYS)
    sums = dict.fromkeys(keys, 0.0)
    counts = dict.fromkeys(keys, 0)
    was = model.training
    model.eval()
    try:
        for batch in loader:
            out = model(batch, type_ids=batch.type_ids, criterion=crit)
            k = len(batch)
            for name, v in {"loss": out.loss, **out.parts}.items():
                sums[name] += v.item() * k
                counts[name] += k
    finally:
        model.train(was)
    if accelerator is not None and accelerator.num_processes > 1:
        vec = torch.tensor([sums[k] for k in keys] + [float(counts[k]) for k in keys], device=accelerator.device)
        t = accelerator.reduce(vec, reduction="sum").tolist()
        sums, counts = dict(zip(keys, t[: len(keys)])), dict(zip(keys, (int(x) for x in t[len(keys):])))
    return {k: sums[k] / counts[k] for k in keys if counts[k]}


def _ent_key(g: Graph, i: int) -> tuple:
    e = g.entities[i]
    return e.kind, normalize_label(e.label)


def graph_counts(pred: Graph, gold: Graph) -> dict[str, int]:
    """Multiset matches of entities (kind + label) and relations (kind + both ends' keys)."""
    pe = Counter(_ent_key(pred, i) for i in range(len(pred.entities)))
    ge = Counter(_ent_key(gold, i) for i in range(len(gold.entities)))
    pr = Counter((r.kind, _ent_key(pred, r.src), _ent_key(pred, r.tgt)) for r in pred.relations)
    gr = Counter((r.kind, _ent_key(gold, r.src), _ent_key(gold, r.tgt)) for r in gold.relations)
    return {"ent_tp": sum((pe & ge).values()), "ent_pred": sum(pe.values()), "ent_gold": sum(ge.values()),
            "rel_tp": sum((pr & gr).values()), "rel_pred": sum(pr.values()), "rel_gold": sum(gr.values())}


def _f1(tp: int, n_pred: int, n_gold: int) -> float:
    return 1.0 if n_pred == n_gold == 0 else 2 * tp / max(n_pred + n_gold, 1)


def graph_metrics(preds: list[Graph], golds: list[Graph], vocab: dict) -> dict:
    """{"overall": {...}, "per_type": {type: {...}}} with ``GRAPH_KEYS`` and ``n``. Types are the gold types."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(golds):
        groups[g.diagram_type].append(i)
    golds = [apply_vocab(g, vocab) for g in golds]  # the model can only say "other" for rare values

    def score(idx: list[int]) -> dict:
        c = Counter()
        exact = typ = 0
        for i in idx:
            c.update(graph_counts(preds[i], golds[i]))
            typ += preds[i].diagram_type == golds[i].diagram_type
            exact += graphs_equal(preds[i], golds[i])[0]
        n = len(idx)
        return {"n": n, "graph_exact": exact / max(n, 1), "type_acc": typ / max(n, 1),
                "entity_f1": _f1(c["ent_tp"], c["ent_pred"], c["ent_gold"]),
                "relation_f1": _f1(c["rel_tp"], c["rel_pred"], c["rel_gold"])}

    return {"overall": score(list(range(len(golds)))),
            "per_type": {t: score(idx) for t, idx in sorted(groups.items())}}


def format_graph_table(metrics: dict) -> str:
    header = f"{'type':18s}{'n':>6s}" + "".join(f"{k:>14s}" for k in GRAPH_KEYS)
    rows = [header, "-" * len(header)]

    def row(name, m):
        return f"{name:18s}{m['n']:6d}" + "".join(f"{100 * m[k]:13.1f}%" for k in GRAPH_KEYS)

    rows += [row(t, m) for t, m in metrics["per_type"].items()]
    rows += ["-" * len(header), row("overall", metrics["overall"])]
    return "\n".join(rows)


@torch.no_grad()
def graph_check(model, dataset, idx: list[int], tokenizer, threshold: float, device,
                batch_size: int = PRED_BATCH_SIZE) -> tuple[dict, list[dict]]:
    """Predict graphs for ``dataset[idx]`` (a GraphDataset, cached or not) and score them against gold."""
    from deep_mermaid.graph.render import render
    from deep_mermaid.modeling.part1_decode import predict, source_batch

    sp = dataset.specials
    preds: list[Graph] = []
    for start in range(0, len(idx), batch_size):
        items = [dataset[i] for i in idx[start:start + batch_size]]
        batch = source_batch(items, sp.pad_id).to(device)
        preds += [p.graph for p in predict(model, batch, tokenizer, sp.eos_id, sp.pad_id, threshold)]
    examples = [dataset.examples[i] for i in idx]
    golds = [Graph.from_json(ex["graph"]) for ex in examples]
    metrics = graph_metrics(preds, golds, model.hv.raw)

    def drawn(g: Graph) -> str:
        try:
            return render(g)
        except Exception as e:  # a predicted graph can be anything; the sample table shouldn't crash
            return f"<render failed: {type(e).__name__}: {e}>"

    step = max(1, len(idx) // N_SAMPLE_ROWS)
    samples = [{"type": ex["diagram_type"], "prompt": ex["text"], "reference": drawn(golds[j]),
                "prediction": drawn(preds[j]), "exact": graphs_equal(preds[j], apply_vocab(golds[j], model.hv.raw))[0]}
               for j, ex in list(enumerate(examples))[::step][:N_SAMPLE_ROWS]]
    return metrics, samples
