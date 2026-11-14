"""Print dataset stats for a config: drops, per-split x per-type counts,
token-length percentiles and a few samples.

    python scripts/inspect_data.py --config configs/baseline.yaml [overrides...] [--samples N]
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_mermaid.config import load_config  # noqa: E402
from deep_mermaid.data import MermaidDataset, load_examples, load_tokenizer, special_tokens  # noqa: E402
from deep_mermaid.data.dataset import encode_source, encode_target  # noqa: E402

SPLITS = ("train", "val", "test")


def pct(values: list[int], q: float) -> int:
    v = sorted(values)
    return v[min(len(v) - 1, int(q * len(v)))] if v else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--samples", type=int, default=1, help="random samples to print per type")
    ap.add_argument("overrides", nargs="*", help="dotted overrides, e.g. data.max_tgt_len=256")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config, args.overrides)
    splits, drops = load_examples(cfg.data)
    tok = load_tokenizer(cfg.model)
    specials = special_tokens(tok)
    datasets = {s: MermaidDataset(splits[s], tok, cfg.data, specials, s) for s in SPLITS}

    print("\n== Drops ==")
    for k, v in sorted(drops.items()):
        if v:
            print(f"  {k:45s} {v:6d}")
    for s in SPLITS:
        for k, v in datasets[s].drops.items():
            print(f"  {s + '/' + k:45s} {v:6d}")

    print("\n== Counts (after length filter) ==")
    counts = {s: Counter(ex["diagram_type"] for ex in datasets[s].examples) for s in SPLITS}
    types = sorted(set().union(*counts.values()), key=lambda t: -sum(c[t] for c in counts.values()))
    print(f"  {'type':20s}" + "".join(f"{s:>8s}" for s in SPLITS) + f"{'total':>8s}")
    for t in types:
        row = [counts[s][t] for s in SPLITS]
        print(f"  {t:20s}" + "".join(f"{n:8d}" for n in row) + f"{sum(row):8d}")
    tot = [len(datasets[s]) for s in SPLITS]
    print(f"  {'TOTAL':20s}" + "".join(f"{n:8d}" for n in tot) + f"{sum(tot):8d}")

    print(f"\n== Token lengths, all splits (limits: src {cfg.data.max_src_len}, tgt {cfg.data.max_tgt_len}) ==")
    src_len, tgt_len = defaultdict(list), defaultdict(list)
    all_examples = [ex for s in SPLITS for ex in splits[s]]
    for ex in all_examples:
        src_len[ex["diagram_type"]].append(len(encode_source(tok, cfg.data, ex["text"])))
        tgt_len[ex["diagram_type"]].append(len(encode_target(tok, ex["code"])) + 1)
    print(f"  {'type':20s}{'src p50':>9s}{'p95':>6s}{'max':>6s}{'tgt p50':>9s}{'p95':>6s}{'max':>6s}")
    for t in types + ["ALL"]:
        s_ = [x for v in src_len.values() for x in v] if t == "ALL" else src_len[t]
        t_ = [x for v in tgt_len.values() for x in v] if t == "ALL" else tgt_len[t]
        print(f"  {t:20s}{pct(s_, .5):9d}{pct(s_, .95):6d}{max(s_, default=0):6d}"
              f"{pct(t_, .5):9d}{pct(t_, .95):6d}{max(t_, default=0):6d}")

    if args.samples > 0:
        print("\n== Samples (train) ==")
        rng = random.Random(0)
        by_type = defaultdict(list)
        for ex in datasets["train"].examples:
            by_type[ex["diagram_type"]].append(ex)
        for t in types:
            for ex in rng.sample(by_type[t], min(args.samples, len(by_type[t]))):
                print(f"\n--- [{t}] id={ex['id']}\nTEXT: {ex['text']}\nCODE:\n{ex['code']}")


if __name__ == "__main__":
    main()
