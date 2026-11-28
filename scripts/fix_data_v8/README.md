# Dataset v8: fix code that Mermaid reads differently from what the author meant

[`Deep-Mermaid-SCJ/MermaidDatasetFixed`](https://huggingface.co/datasets/Deep-Mermaid-SCJ/MermaidDatasetFixed) **v8** is v7 (`54dcf49`, [scripts/add_graphs/](../add_graphs/)) with the code of **594 rows** fixed and **8 rows** dropped ([plan 004b](../../docs/plans/structured/004b-data-checks.md)). These diagrams parse, render and round-trip, so no earlier check caught them, but Mermaid builds a different diagram from the one the author wrote. Every other row is byte-identical to v7.

The checks are in [`deep_mermaid/graph/checks.py`](../../deep_mermaid/graph/checks.py); [scripts/check_data/](../check_data/) runs them on any revision.

| Issue | What Mermaid does | Fix | Rows (train / val / test) |
|---|---|---|---|
| `List<Item>` in class members | drops `<Item>` as an HTML tag | `List~Item~` (Mermaid's generic syntax, nested too) | 406 (346 / 45 / 15) |
| state name with spaces: `Idle --> Select Product` | makes a state `Select` and treats the rest as other text | `state "Select Product" as SelectProduct`, declared before its first use | 148 (133 / 15 / 0) |
| `Class X` with a capital C | ignores the line | `class X` | 11 (7 / 3 / 1) |
| flowchart edge label in a state diagram: `A -->\|Approve\| B` | puts the label into B's name | `A --> B : Approve` | 9 (8 / 1 / 0) |
| `;` after state statements, or a whole diagram on one line | makes `;` part of the name | one statement per line, no `;` | 11 (11 / 0 / 0) |
| class name with spaces: `Librarian -- Manage Inventory` | joins the words | `ManageInventory` (the graph doesn't change) | 10 (9 / 1 / 0) |
| a lone `end` line in a class diagram | ignores it | removed | 2 (2 / 0 / 0) |

Some rows have several issues, so the rule counts add up to more than 594.

**Dropped (8, all train):** 2 flowcharts that give one ID two labels (`A[Protons]` … `A[Neutrons]`), 2 state diagrams with an edge that has both a `|label|` and a `: label`, 1 sequence diagram with `"Participant"` and `Participant`, 1 ER diagram with `GUARDIAN` and `guardian`, and 2 class diagrams whose remaining problem has no rule (`title` in a class diagram; `class Car extends Vehicle`).

**Checks:**
- every fixed diagram passes the validator and every check (including no lost words)
- the state fix keeps each full name as a state label
- the `graph` and `output_renamed` columns of fixed rows are rebuilt with `add_graphs.build_columns` and pass its checks
- every row that wasn't fixed or dropped is byte-identical to v7
- `scripts/check_data/check.py --strict` reports 0 issues on v8

**Kept as an accepted limit** (plan 004b, decision 1): 124 rows with two edges between the same pair, where the graph keeps one.

**Traceability:** `data_fixes_v8.jsonl` (issues, code before and after) and `dropped_v8.jsonl` in the dataset repo. Changed rows get `fix_method = "rules"` (if they were `orig`). `original_output` keeps the code from before any repair: the v7 code for rows that were `orig`, and the older source code for rows fixed in v2 or v5. The v7 code of every changed row is in `data_fixes_v8.jsonl`.

```bash
(cd tools/mermaid_validator && npm ci)
python scripts/fix_data_v8/fix.py --out data/mermaid-v8            # rebuild from v7 and check
python scripts/fix_data_v8/fix.py --out data/mermaid-v8 --upload   # publish (done once, as v8; see below)
python scripts/check_data/check.py --revision v8 --strict          # 0 issues
```

**History:** the first v8 (`bc021a9`) merged the two labels of 2 state edges into one made-up label (`Task completed : Complete`). The review of PR #36 found it, those 2 rows are now dropped, and the tag `v8` was moved to the corrected commit `a5a542c` before anything used it.
