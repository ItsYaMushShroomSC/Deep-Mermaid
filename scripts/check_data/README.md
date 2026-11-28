# Data checks

`check.py` runs [`deep_mermaid/graph/checks.py`](../../deep_mermaid/graph/checks.py) on every row of a dataset revision. It finds diagrams that **Mermaid accepts but reads differently from what the author meant**, such as `Idle --> Select Product`, where Mermaid makes a state `Select`. These parse, render and round-trip, so the other checks miss them.

```bash
python scripts/check_data/check.py                          # the revision pinned in configs/baseline.yaml
python scripts/check_data/check.py --revision v8 --strict   # exit 1 if any row has an issue
python scripts/check_data/check.py --parquet data/mermaid-v8/train.parquet
```

It also reports `over_caps`: rows whose graph breaks a Part 1 size cap ([`caps.py`](../../deep_mermaid/graph/caps.py)), which Part 1 won't train on (2 rows on v9, 0 on v10).

It prints the rows per issue, type and split, and writes every hit to `outputs/check_data/issues.jsonl`. **Run it on every new dataset version.** v7 had ~600 rows with an issue, and v8 has 0 ([scripts/fix_data_v8/](../fix_data_v8/)).

`lost_words` is the general check: words of the code that reach no part of the graph. It ignores Mermaid keywords and arrow syntax, and rows where the extractor counted a dropped feature. For example, two edges between the same pair are an accepted limit (124 rows on v8, reported but not an issue).
