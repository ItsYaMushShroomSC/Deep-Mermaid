# Dataset v5: code fixes found by the graph tools

[`Deep-Mermaid-SCJ/MermaidDatasetFixed`](https://huggingface.co/datasets/Deep-Mermaid-SCJ/MermaidDatasetFixed) **v5** (commit `9f59c6a1efc6edc368eaf1591a63d7b46cf52b83`) is v4 (`3de5c9c`, built by [scripts/expand_dataset/](../expand_dataset/)) with the code of **45 rows** fixed. Rows, prompts and the frozen `split` column are unchanged, so val/test hold the same examples as before.

The graph tools (structured PRs 2–3) parse every diagram with Mermaid itself. They found three kinds of diagram that pass the validator but don't mean what their author wrote:

| Issue | Rows (train / val / test) | Fix |
|---|---|---|
| gantt `after X` where no task has ID `X`. Authors numbered tasks they never gave IDs: `Hang flyers :after t2` with only `t1` defined | 31 (21 / 5 / 5) | The task just before gets the ID `X` (`Book pub room :t2, after t1, 3d`). This was checked for all 125 references. One stray word (`after patch remed4`) was removed instead. |
| state `X <<choice>>` without `state`: Mermaid adds a state literally named "<<choice>>" | 12 (9 / 0 / 3) | `state X <<choice>>` (also fork/join). When the shape sits on a transition's target (`A --> X <<fork>>`), the declaration goes on the line before. |
| class `Class X` with a capital C: Mermaid accepts it but finds no classes | 2 (2 / 0 / 0) | `class X` |

- **Checks:** every fixed diagram passes the validator and extracts a graph without the issue, or the script stops. Only `output` and `fix_method` (`orig` → `rules`) change, in exactly those 45 rows. `original_output` still holds the source code, and the schema is unchanged.
- **Traceability:** every change, with the code before and after, is in `graph_issue_fixes.jsonl` in the dataset repo.

```bash
(cd tools/mermaid_validator && npm ci)
python scripts/fix_graph_issues/fix.py --out data/mermaid-v5            # rebuild from v4 and check
python scripts/fix_graph_issues/fix.py --out data/mermaid-v5 --upload   # publish (done once, as v5)
```

**Note for `expand_dataset`:** `build.py finalize --verify` compares a rebuild with a published revision. Run it against v4 (`3de5c9c`), since v5 adds these fixes on top.
