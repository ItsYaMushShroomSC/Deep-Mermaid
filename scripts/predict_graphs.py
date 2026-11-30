"""Predict a graph for every row of a split with a trained Part 1 checkpoint (plan 005, step 9).

    python scripts/predict_graphs.py --ckpt outputs/part1/<run>/best [--split test] [--out PATH]
    python scripts/predict_graphs.py --ckpt ... --gold-type      # condition on the gold type, not the type head's
    python scripts/predict_graphs.py --ckpt ... --limit 50       # quick check

Writes JSONL, one row per example in dataset order: id, diagram_type (gold), pred_type,
graph (JSON string, canonical order) and exist_probs (kept slots). Default output:
<run dir>/predictions/<split>-graphs.jsonl. Prints the graph check against gold when the
split has gold graphs. PR 7 and issue #21 read this file.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_mermaid.config import config_from_dict, config_to_dict  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True, help="a Part 1 best/ folder, or its run folder")
    ap.add_argument("--split", choices=["train", "val", "test"], default="test")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="only the first N examples")
    ap.add_argument("--gold-type", action="store_true", help="condition on the gold diagram type")
    ap.add_argument("overrides", nargs="*", help="dotted overrides on the checkpoint's config, e.g. part1.exist_threshold=0.4")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    import torch

    from deep_mermaid.data import build_datasets, load_tokenizer
    from deep_mermaid.graph.schema import Graph
    from deep_mermaid.modeling.part1_decode import predict, source_batch
    from deep_mermaid.training.checkpoint import load_best
    from deep_mermaid.training.part1_eval import format_graph_table, graph_metrics
    from scripts.evaluate import pick_device

    best = args.ckpt / "best" if (args.ckpt / "best").is_dir() else args.ckpt
    device = pick_device()
    model, cfg, meta = load_best(best, device=device)
    if cfg.model.arch != "part1":
        raise SystemExit(f"{best} is a {cfg.model.arch} checkpoint, not Part 1")
    if args.overrides:  # the model is already built from the checkpoint: only these can still change anything
        decode_keys = {"part1.exist_threshold", "part1.link_threshold", "part1.merge_duplicates", "part1.link_floor"}
        bad = [o for o in args.overrides if not (o.startswith("data.") or o.split("=", 1)[0] in decode_keys)]
        if bad:
            raise SystemExit(f"overrides {bad} would be ignored: the model comes from {best}; "
                             f"only data.* and {', '.join(sorted(decode_keys))} can be overridden")
        cfg = config_from_dict(config_to_dict(cfg), args.overrides)
    tok = load_tokenizer(cfg.model)
    ds = build_datasets(cfg, tok)[args.split]
    n = len(ds) if args.limit is None else min(args.limit, len(ds))
    sp, hv = ds.specials, model.hv

    rows, preds = [], []
    for start in range(0, n, args.batch_size):
        idx = list(range(start, min(start + args.batch_size, n)))
        batch = source_batch([ds[i] for i in idx], sp.pad_id).to(device)
        type_ids = None
        if args.gold_type:
            unknown = {ds.examples[i]["diagram_type"] for i in idx} - set(hv.types)
            if unknown:
                raise SystemExit(f"--gold-type: {sorted(unknown)} not in the checkpoint's vocab {hv.types}")
            type_ids = torch.tensor([hv.type_id(ds.examples[i]["diagram_type"]) for i in idx], device=device)
        for i, p in zip(idx, predict(model, batch, tok, sp.eos_id, sp.pad_id, cfg.part1.exist_threshold, type_ids,
                                     link_threshold=cfg.part1.link_threshold,
                                     merge_duplicates=cfg.part1.merge_duplicates,
                                     link_floor=cfg.part1.link_floor)):
            ex = ds.examples[i]
            preds.append(p.graph)
            rows.append({"id": ex["id"], "diagram_type": ex["diagram_type"], "pred_type": p.graph.diagram_type,
                         "graph": p.graph.to_json(), "exist_probs": [round(x, 4) for x in p.exist_probs]})
        logging.info("predicted %d / %d", len(rows), n)

    out = args.out or best.parent / "predictions" / f"{args.split}-graphs{'-goldtype' if args.gold_type else ''}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} graphs to {out}")

    golds = [ds.examples[i].get("graph") for i in range(n)]
    if all(golds):
        print(format_graph_table(graph_metrics(preds, [Graph.from_json(g) for g in golds], hv.raw)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
