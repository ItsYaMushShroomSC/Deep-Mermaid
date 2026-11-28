"""Round-trip check for the graph tools (plan 002): for every reference diagram,
extract -> render -> validate -> extract again, plus ID renaming, then print a
per-type report and what the graph loses.

    python scripts/graph_roundtrip.py [--types flowchart stateDiagram mindmap]
        [--splits train val test] [--limit N] [--out outputs/graph_roundtrip] [--no-tokenizer]

Writes <out>/roundtrip.json (all numbers) and <out>/failures.jsonl (every failure).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_mermaid.config import load_config  # noqa: E402
from deep_mermaid.data import load_examples  # noqa: E402
from deep_mermaid.eval.mermaid_validity import validate_mermaid  # noqa: E402
from deep_mermaid.graph import canonicalize_ids, extract_graphs, graphs_equal, render  # noqa: E402
from deep_mermaid.graph.extract import MIN_PER_WORKER, default_workers  # noqa: E402
from deep_mermaid.graph.caps import FREE_TEXT_CAP, LABEL_CAP, MAX_ENTITIES  # noqa: E402
from deep_mermaid.graph.vocab import FREE_TEXT  # noqa: E402

TYPES = ("flowchart", "stateDiagram", "mindmap", "sequenceDiagram", "classDiagram", "erDiagram", "gantt")


def validate_parallel(codes: list[str]) -> list:
    """validate_mermaid split across parallel Node processes, like run_extractor."""
    n = max(1, min(default_workers(), len(codes) // MIN_PER_WORKER))
    size = -(-len(codes) // n) if codes else 1
    chunks = [codes[i:i + size] for i in range(0, len(codes), size)]
    with ThreadPoolExecutor(max(1, len(chunks))) as pool:
        return [v for part in pool.map(validate_mermaid, chunks) for v in part]


def pct(values: list[int], q: float) -> int:
    v = sorted(values)
    return v[min(len(v) - 1, int(q * len(v)))] if v else 0


def spread(values: list[int]) -> str:
    return f"{pct(values, 0.5)} / {pct(values, 0.99)} / {max(values, default=0)}"


def structure_flags(t: str, raw: dict | None, graph) -> Counter:
    """Per-diagram structural features from the 'To measure first' table."""
    f: Counter = Counter()
    if graph is None:
        return f
    if any(r.src == r.tgt for r in graph.relations):
        f["self_loop"] += 1
    if len(graph.entities) > MAX_ENTITIES:
        f[f"over_{MAX_ENTITIES}_entities"] += 1
    kinds = {e.kind for e in graph.entities}
    rel_kinds = {r.kind for r in graph.relations}
    if t == "sequenceDiagram":
        f["self_message"] += "self" in rel_kinds
        f["alias"] += any(e.kind in ("participant", "actor") and e.label != e.id for e in graph.entities)
        for bt in ("loop", "alt", "else", "opt", "par", "critical", "break", "rect"):
            f[bt] += any(e.attrs.get("block_type") == bt for e in graph.entities)
        f["autonumber"] += bool(graph.attrs.get("autonumber"))
    if t == "classDiagram":
        f["annotation"] += any(e.attrs.get("annotation") not in (None, "none") for e in graph.entities)
        f["members"] += any(e.attrs.get("members") for e in graph.entities)
        f["cardinality"] += any(r.attrs.get("card_src") != "none" or r.attrs.get("card_tgt") != "none"
                                for r in graph.relations)
        f["relation_label"] += any(r.label for r in graph.relations)
    if t == "erDiagram":
        f["attributes"] += any(e.attrs.get("attributes") for e in graph.entities)
        f["non_identifying"] += any(r.attrs.get("identifying") is False for r in graph.relations)
    if t == "gantt":
        f["after_dep"] += "after" in rel_kinds
        f["task_ids"] += any(e.kind == "task" and e.id for e in graph.entities)
        f["milestone"] += any(e.attrs.get("milestone") for e in graph.entities)
        f["no_section"] += "section" not in kinds or any(
            e.kind == "task" and not any(r.kind == "contains" and r.tgt == i for r in graph.relations)
            for i, e in enumerate(graph.entities))
    if t == "flowchart" and raw:
        sg = {s["id"]: s for s in raw["subgraphs"]}
        if any(v["type"] is None and v["text"] == v["id"] for v in raw["vertices"] if v["id"] not in sg):
            f["bare_node"] += 1
        if any(s["title"] == s["id"] for s in sg.values()):
            f["untitled_subgraph"] += 1
        if any(re.fullmatch(r"subGraph\d+", s["id"]) for s in sg.values()):
            f["auto_id_subgraph"] += 1
        if any(child in sg for s in sg.values() for child in s["nodes"]):
            f["nested_subgraph"] += 1
        if any(r.kind != "contains" and graph.entities[x].kind == "subgraph"
               for r in graph.relations for x in (r.src, r.tgt)):
            f["edge_to_subgraph"] += 1
        if any(v["type"] not in (None, "square") for v in raw["vertices"]):
            f["non_rect_shape"] += 1
    if t == "stateDiagram":
        if any(e.kind in ("state", "composite") and e.label and e.label != e.id for e in graph.entities):
            f["described_state"] += 1
        if any(e.kind == "composite" for e in graph.entities):
            f["composite"] += 1
        if any(e.kind == "region" for e in graph.entities):
            f["concurrency_region"] += 1
        if any(e.attrs.get("shape") in ("choice", "fork", "join") for e in graph.entities):
            f["choice_fork_join"] += 1
    return f


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--types", nargs="+", default=list(TYPES))
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--limit", type=int, default=None, help="at most N diagrams per type (quick runs)")
    ap.add_argument("--out", default="outputs/graph_roundtrip")
    ap.add_argument("--no-tokenizer", action="store_true", help="skip label lengths in Qwen tokens")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    splits, _ = load_examples(cfg.data)
    rows, per_type = [], Counter()
    for s in args.splits:
        for ex in splits[s]:
            t = ex["diagram_type"]
            if t in args.types and (args.limit is None or per_type[t] < args.limit):
                per_type[t] += 1
                rows.append((s, ex))
    codes = [ex["code"] for _, ex in rows]
    print(f"{len(codes)} diagrams: {dict(per_type)}")

    t0 = time.time()
    first = extract_graphs(codes, keep_raw=True)
    has_graph = [i for i, r in enumerate(first) if r.graph is not None]
    rendered = {i: render(first[i].graph) for i in has_graph}
    valid = dict(zip(has_graph, validate_parallel([rendered[i] for i in has_graph])))
    second = dict(zip(has_graph, extract_graphs([rendered[i] for i in has_graph])))
    renamed = canonicalize_ids(codes, originals=first)
    print(f"Node passes took {time.time() - t0:.0f}s")

    tok = None
    if not args.no_tokenizer:
        from deep_mermaid.data import load_tokenizer
        tok = load_tokenizer(cfg.model)

    stats: dict[str, dict] = defaultdict(lambda: defaultdict(int))
    features: dict[str, Counter] = defaultdict(Counter)
    sizes: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    groups: dict[str, Counter] = defaultdict(Counter)
    labels: dict[str, list[str]] = defaultdict(list)
    free_text: dict[str, list[str]] = defaultdict(list)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "failures.jsonl", "w", encoding="utf-8") as fail:
        def failed(t: str, stage: str, reason: str, i: int, **extra) -> None:
            key = re.sub(r"\d+", "#", reason or "")[:90]
            groups[t][f"{stage}: {key}"] += 1
            fail.write(json.dumps({"type": t, "stage": stage, "reason": reason, "split": rows[i][0],
                                   "id": rows[i][1]["id"], "code": codes[i], **extra}, ensure_ascii=False) + "\n")

        for i, (_, ex) in enumerate(rows):
            t = ex["diagram_type"]
            st = stats[t]
            st["n"] += 1
            r = first[i]
            if r.graph is None:
                failed(t, "extract", r.error, i)
                continue
            st["parsed"] += 1
            g = r.graph
            features[t].update({k: 1 for k, v in r.dropped.items() if v})
            features[t].update(structure_flags(t, r.raw, g))
            sizes[t]["entities"].append(len(g.entities))
            sizes[t]["relations"].append(len(g.relations))
            labels[t].extend(x for x in [e.label for e in g.entities] + [r.label for r in g.relations] if x)
            ft = FREE_TEXT.get(t, {})
            free_text[t].extend(v for e in g.entities for k in ft.get("entity", []) if (v := e.attrs.get(k)))
            free_text[t].extend(v for k in ft.get("graph", []) if (v := g.attrs.get(k)))
            if not valid[i].valid:
                failed(t, "render_valid", valid[i].error, i, rendered=rendered[i])
            else:
                st["render_valid"] += 1
            r2 = second[i]
            ok, diff = graphs_equal(g, r2.graph) if r2.graph is not None else (False, r2.error)
            if ok:
                st["roundtrip"] += 1
            else:
                failed(t, "roundtrip", diff, i, rendered=rendered[i])
            if renamed[i].ok:
                st["rename_ok"] += 1
            else:
                failed(t, "rename", renamed[i].error, i)

    over_cap: dict[str, dict[str, int]] = defaultdict(dict)
    if tok is not None:
        for key, store, cap in (("label_tokens", labels, LABEL_CAP), ("free_text_tokens", free_text, FREE_TEXT_CAP)):
            for t, items in store.items():
                if items:
                    sizes[t][key] = [len(ids) for ids in tok(items, add_special_tokens=False)["input_ids"]]
                    over_cap[t][f"{key}>{cap}"] = sum(v > cap for v in sizes[t][key])

    types = [t for t in args.types if t in stats]
    print(f"\n{'type':14s}{'n':>7s}{'parsed':>9s}{'render ok':>11s}{'roundtrip':>11s}{'rename':>9s}")
    for t in types:
        st = stats[t]
        n = st["n"]
        print(f"{t:14s}{n:7d}" + "".join(f"{st[k] / n:{w}.1%}" for k, w in
                                          (("parsed", 9), ("render_valid", 11), ("roundtrip", 11), ("rename_ok", 9))))
    print("\nDiagrams with each feature (% of parsed):")
    for t in types:
        p = max(stats[t]["parsed"], 1)
        items = ", ".join(f"{k} {v / p:.1%}" for k, v in features[t].most_common())
        print(f"  {t}: {items or '-'}")
    print("\nSizes p50 / p99 / max:")
    for t in types:
        print(f"  {t}: " + "; ".join(f"{k} {spread(v)}" for k, v in sizes[t].items()))
    if over_cap:
        print("\nOver the length caps (count of labels / free-text attrs that get cut):")
        for t in types:
            print(f"  {t}: " + ", ".join(f"{k} {v}" for k, v in over_cap[t].items()))
    print("\nTop failure groups:")
    for t in types:
        for k, v in groups[t].most_common(8):
            print(f"  {t}: {v:5d}  {k}")

    report = {
        "splits": args.splits,
        "stats": {t: dict(stats[t]) for t in types},
        "features": {t: dict(features[t]) for t in types},
        "sizes": {t: {k: {"p50": pct(v, 0.5), "p99": pct(v, 0.99), "max": max(v, default=0)}
                      for k, v in sizes[t].items()} for t in types},
        "over_cap": {t: over_cap.get(t, {}) for t in types},
        "failure_groups": {t: dict(groups[t].most_common()) for t in types},
    }
    (out_dir / "roundtrip.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nwrote {out_dir / 'roundtrip.json'} and {out_dir / 'failures.jsonl'}")


if __name__ == "__main__":
    main()
