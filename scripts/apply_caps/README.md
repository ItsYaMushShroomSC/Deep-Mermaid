# Datasets v6 and v10: drop rows over Part 1's caps

[`Deep-Mermaid-SCJ/MermaidDatasetFixed`](https://huggingface.co/datasets/Deep-Mermaid-SCJ/MermaidDatasetFixed) **v6** (commit `aa3162fbc3745422787f6782331e675f8dd83b20`) is v5 (`9f59c6a`, [scripts/fix_graph_issues/](../fix_graph_issues/)) without the **44 rows** whose graph breaks a size cap of the structure-aware model ([plan 003b](../../docs/plans/structured/003b-dataset-v6.md), caps in [`deep_mermaid/graph/caps.py`](../../deep_mermaid/graph/caps.py)). Rows are dropped from every split. Every other row and its frozen `split` value is unchanged.

| Cap | Rows (train / val / test) | Types |
|---|---|---|
| more than 48 entities | 20 (20 / 0 / 0) | mindmap (49–77 entities) |
| a label over 16 Qwen tokens | 22 (15 / 5 / 2) | sequence 15, ER 4, state 2, flowchart 1 |
| a free-text attr over 64 Qwen tokens | 2 (1 / 1 / 0) | class members 1, gantt title 1 |

v6 split sizes: 14,556 / 1,744 / 1,750 (18,050 rows).

- **Checks:** every row extracts a graph, exactly 44 rows break a cap (otherwise the extractor or caps changed), and the written `train.parquet` equals v5's table minus those rows, schema included. `--upload` also checks that `train.parquet` on the HF head is still v5's.
- **Traceability:** every dropped row, with its prompt, code and reasons, is in `dropped_over_caps.jsonl` in the dataset repo.

## v10

**v10** (commit `b46b187aef7e91f78573c97b6b40bc9ce0d3abbb`) is v9 (`47dd93e`) without **2 train rows**: class diagrams whose `members` block is 66 and 70 Qwen tokens, over the 64-token free-text cap. v8's `List<Item>` → `List~Item~` fix made these blocks longer after v6 had applied the caps, and Part 1 refuses to train on them. Every other row is unchanged, including val and test. v7+ bases have a `graph` column, which the script uses as is instead of re-extracting. v10 split sizes: 14,541 / 1,744 / 1,750 (18,035 rows). The drops are in `dropped_over_caps_v10.jsonl`.

`scripts/check_data/check.py` now also reports `over_caps`, so a later version can't break the caps without anyone noticing.

```bash
(cd tools/mermaid_validator && npm ci)                                       # v6 only (extracts graphs)
python scripts/apply_caps/drop.py --version v6 --out data/mermaid-v6         # rebuild v6 from v5 and check
python scripts/apply_caps/drop.py --version v10 --out data/mermaid-v10       # rebuild v10 from v9 and check
python scripts/apply_caps/drop.py --version v10 --out data/mermaid-v10 --upload   # publish (done once)
```
