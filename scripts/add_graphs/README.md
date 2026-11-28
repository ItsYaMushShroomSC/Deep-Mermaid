# Dataset v7: gold graphs and renamed target code

[`Deep-Mermaid-SCJ/MermaidDatasetFixed`](https://huggingface.co/datasets/Deep-Mermaid-SCJ/MermaidDatasetFixed) **v7** is v6 (`aa3162f`, [scripts/apply_caps/](../apply_caps/)) with two new columns for the structure-aware model ([plan 004](../../docs/plans/structured/004-dataset-graphs.md), Part A). The rows and every other column are unchanged.

| Column | Contents |
|---|---|
| `graph` | The gold graph as JSON (`Graph.to_json()`, load with `Graph.from_json`). Entities are in **canonical order** (architecture §4), so entity `i` is `n{i}` in `output_renamed`. `Entity.id` keeps the original Mermaid ID, for debugging only. |
| `output_renamed` | The target code for Part 2 and for BLEU/chrF (architecture §6): hidden IDs renamed to `n0, n1, …`, with styling, notes and comments removed. 9,377 of 18,050 rows differ from `output`. |

**Loading:** set `graph_field: graph` and `renamed_code_field: output_renamed` on the dataset spec. Each `Example` then has `graph` (the JSON string) and `code_renamed`. The baseline config doesn't set them.

**Checks (the script stops if any fails):**
- every row extracts a graph
- each stored graph is already in canonical order and survives the JSON round trip
- every row is renamed, the renamed code passes the validator, and it extracts to the same graph
- the written parquet equals v6 plus the two columns

```bash
(cd tools/mermaid_validator && npm ci)
python scripts/add_graphs/build.py --out data/mermaid-v7            # rebuild from v6 and check (~8 min)
python scripts/add_graphs/build.py --out data/mermaid-v7 --verify   # also compare with the published v7
python scripts/add_graphs/build.py --out data/mermaid-v7 --upload   # publish (done once, as v7)
```
