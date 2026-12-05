"""Turn graphs into Mermaid code with a trained renderer (Part 2) checkpoint (plan 006, step 6).

    python scripts/render_graphs.py --ckpt outputs/part2/<run>/best [--split test]   # gold graphs of a split
    python scripts/render_graphs.py --ckpt ... --graphs outputs/part1/<run>/predictions/test-graphs.jsonl
    python scripts/render_graphs.py --ckpt ... --limit 50                          # quick check

Writes JSONL, one row per input graph in input order: id, diagram_type (gold), graph_type
(the rendered graph's type) and code. Default output: <run dir>/renders/<split>-gold.jsonl,
or <run dir>/renders/<graphs file stem>.jsonl. On gold graphs this is "gold graph + learned
renderer" (issue #21), and it prints the renderer check against the renamed references.
Nothing is dropped: graphs over part2.max_graph_len are cut there and counted.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True, help="a Part 2 best/ folder, or its run folder")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--split", choices=["train", "val", "test"], default="test")
    src.add_argument("--graphs", type=Path, help="graphs JSONL from predict_graphs.py (id, diagram_type, graph)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="only the first N graphs")
    ap.add_argument("--temperature", type=float, default=None, help="default: the checkpoint's part2.temperature")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    import torch

    from deep_mermaid.data import build_datasets, load_tokenizer
    from deep_mermaid.graph.schema import Graph
    from deep_mermaid.pipeline import CUT, UNSERIALIZABLE, render_graphs
    from deep_mermaid.training.checkpoint import load_best
    from deep_mermaid.training.part2_eval import format_render_table, merge_rule, rule_reference, score
    from scripts.evaluate import pick_device

    best = args.ckpt / "best" if (args.ckpt / "best").is_dir() else args.ckpt
    device = pick_device()
    model, cfg, _ = load_best(best, device=device)
    if cfg.model.arch != "part2":
        raise SystemExit(f"{best} is a {cfg.model.arch} checkpoint, not Part 2")
    if cfg.part2.use_description:
        raise SystemExit(f"{best} also reads the description; evaluate it with "
                         "scripts/evaluate.py --part1 <ckpt> --part2 <this ckpt> [--graphs gold]")
    tok = load_tokenizer(cfg.model)

    if args.graphs:
        rows = [json.loads(line) for line in args.graphs.read_text(encoding="utf-8").splitlines() if line.strip()]
        inputs = [(r["id"], r["diagram_type"], Graph.from_json(r["graph"])) for r in rows]
        refs = None
    else:
        ds = build_datasets(cfg, tok)[args.split]
        inputs = [(ex["id"], ex["diagram_type"], Graph.from_json(ex["graph"])) for ex in ds.examples]
        refs = [ex["code_renamed"] for ex in ds.examples]
    if args.limit is not None:
        inputs, refs = inputs[: args.limit], (refs[: args.limit] if refs else None)

    temp = cfg.part2.temperature if args.temperature is None else args.temperature
    cap = cfg.part2.max_graph_len
    graphs = [g for _, _, g in inputs]
    codes, status = render_graphs(model, graphs, tok, max_len=cap, temperature=temp, top_p=cfg.generation.top_p,
                                  max_new_tokens=cfg.generation.max_new_tokens,
                                  generator=torch.Generator().manual_seed(cfg.generation.seed), device=device,
                                  batch_size=args.batch_size)
    failed, cut = status.count(UNSERIALIZABLE), status.count(CUT)

    stem = args.graphs.stem if args.graphs else f"{args.split}-gold"
    out = args.out or best.parent / "renders" / f"{stem}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for (id_, t, g), code in zip(inputs, codes):
            f.write(json.dumps({"id": id_, "diagram_type": t, "graph_type": g.diagram_type, "code": code},
                               ensure_ascii=False) + "\n")
    print(f"wrote {len(codes)} renders to {out} ({failed} not serializable, {cut} cut at {cap} tokens)")

    if refs is not None:
        types, golds = [t for _, t, _ in inputs], [g for _, _, g in inputs]
        vdir, vocab = cfg.eval.validator_dir, model.hv.raw
        metrics = score(codes, refs, types, golds, vocab, vdir)[0]
        merge_rule(metrics, rule_reference(golds, refs, types, vocab, vdir))
        print(format_render_table(metrics))
    return 0


if __name__ == "__main__":
    sys.exit(main())
