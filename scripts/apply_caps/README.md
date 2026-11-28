# Dataset v6: drop rows over Part 1's caps

[`Deep-Mermaid-SCJ/MermaidDatasetFixed`](https://huggingface.co/datasets/Deep-Mermaid-SCJ/MermaidDatasetFixed) **v6** (commit `aa3162fbc3745422787f6782331e675f8dd83b20`) is v5 (`9f59c6a`, [scripts/fix_graph_issues/](../fix_graph_issues/)) without the **44 rows** whose graph breaks a size cap of the structure-aware model ([plan 003b](../../docs/plans/structured/003b-dataset-v6.md), caps in [`deep_mermaid/graph/caps.py`](../../deep_mermaid/graph/caps.py)). Rows are dropped from every split. Every other row and its frozen `split` value is unchanged.

| Cap | Rows (train / val / test) | Types |
|---|---|---|
| more than 48 entities | 20 (20 / 0 / 0) | mindmap (49–77 entities) |
| a label over 16 Qwen tokens | 22 (15 / 5 / 2) | sequence 15, ER 4, state 2, flowchart 1 |
| a free-text attr over 64 Qwen tokens | 2 (1 / 1 / 0) | class members 1, gantt title 1 |

v6 split sizes: 14,556 / 1,744 / 1,750 (18,050 rows).

- **Checks:** every row extracts a graph, exactly 44 rows break a cap (otherwise the extractor or caps changed), and the written `train.parquet` equals v5's table minus those rows, schema included. `--upload` also checks that `train.parquet` on the HF head is still v5's.
- **Traceability:** every dropped row, with its prompt, code and reasons, is in `dropped_over_caps.jsonl` in the dataset repo.

```bash
(cd tools/mermaid_validator && npm ci)
python scripts/apply_caps/drop.py --out data/mermaid-v6            # rebuild from v5 and check
python scripts/apply_caps/drop.py --out data/mermaid-v6 --upload   # publish (done once, as v6)
```
