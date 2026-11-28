# Structured PR 4b: Data checks and rule fixes (v8)

Branch: `structured/04b-data-checks` · Depends on: PR 4a (v7, merged) · Architecture: [00-architecture.md](00-architecture.md) §4 · Previous: [004-dataset-graphs.md](004-dataset-graphs.md)

## Goal
Find and fix diagrams that **Mermaid accepts but reads differently from what the author meant**. These pass every check we have (they parse, render and round-trip), but their gold graph is wrong. For example, `Idle --> Select Product` becomes a state `Select`, with `Product` read as something else.

After this PR:
- every known kind of these is either fixed by a rule or dropped
- a check script reports them on any future dataset version
- the description review (now **PR 4c**, plan 004 Part B) runs on clean data, and estimates what's left

## Facts (measured on v7, 18,050 rows)
Found by spot checks and by scanning all rows.

| Check | Rows (train / val / test) | Example | What Mermaid does |
|---|---|---|---|
| state name with spaces | **161** (145 / 16 / 0) | `Idle --> Select Product` | splits the name: state `Select`, and the rest is read as another state's text |
| `Class X` with a capital C | **11** (7 / 3 / 1) | `Class Member` | ignores the line, so the class is lost unless a relation names it. v5 fixed only diagrams that ended up with no classes at all. |
| class name with spaces | **10** (9 / 1 / 0) | `Librarian -- Manage Inventory` | merges it into `ManageInventory` |
| same name apart from punctuation | **15** (15 / 0 / 0) | `Shipped` and `Shipped;`, `Resolved` and `\|Resolved\|` | creates a second entity with the stray characters in its name |
| flowchart ID defined twice with different labels | **3** (3 / 0 / 0) | `A[Start]` … `A[Begin]` | the last label silently wins |
| code words missing from the graph | 153 | `Dev -->\|Bug Fix\| QA` written twice | mostly the **known limit** of one relation per ordered pair (PR 2–3): the second edge's label is lost |

- **Rejected check:** labels one typo apart. It hit 56 rows, but the sampled hits were real, distinct words (`Packing`/`Picking`, `Anaphase I`/`Anaphase II`).
- **Not catchable by rules:** wrong nesting (for example mindmap indentation), and code that doesn't match the description. PR 4c's review covers these.

## Steps
1. **`deep_mermaid/graph/checks.py`:** one function per check above, `check_row(code, graph) -> list[str]` (issue names). The "missing words" check ignores Mermaid keywords and words lost to a duplicate relation the extractor counted, so a hit means an unexplained loss.
2. **`scripts/check_data/check.py`:** runs every check on a dataset revision and prints a per-type, per-split table. It writes `issues.jsonl` (row, issue, the lines involved). Run it on every new version from now on.
3. **`scripts/fix_data_v8/fix.py`** (same layout as `scripts/fix_graph_issues/`). It fixes the code in every split, like v5:

   | Issue | Fix |
   |---|---|
   | state name with spaces | `state "Select Product" as SelectProduct` declared once, then `SelectProduct` used in transitions |
   | `Class X` | `class X` |
   | class name with spaces | `ManageInventory`, the name Mermaid already uses, so only the code changes, not the graph |
   | stray `;` after a state name | removed |
   | anything else (e.g. `\|Resolved\|`, quoted participant, flowchart ID relabelled) | **row dropped**, about 5 rows |

   - **Checks:** every changed diagram passes the validator, the issue is gone, and every other row is byte-identical. The state fix must also produce a state whose label is the full name (`Select Product`).
   - Each change (before and after) goes in `data_fixes_v8.jsonl`, and each drop in `dropped_v8.jsonl`.
4. **Rebuild the graph columns** with `scripts/add_graphs/build.py`, which gets a `--base` option instead of the hard-coded v6. Publish as **v8**, update the card, and bump `revision:` in the config.
5. **Re-run `check.py` on v8.** Every check must report 0, apart from the duplicate-relation limit.
6. **Plan 004 update:**
   - the review becomes **PR 4c** and publishes v9
   - Claude sees the description and **`render(graph)`**, the code re-drawn from what Mermaid parsed, instead of the raw code. On the raw code, Claude reads `Select Product` the way the author meant it and would miss the problem.

**Size:** ~450 lines (checks ~150, fix script ~200, tests ~100).

## Out of scope
- The description review (PR 4c)
- Re-running the baseline. v8 changes the code of ~200 rows, 1 of them in test.

## Open questions for review
1. **Duplicate edges between the same pair** (the known limit, ~150 rows): keep them as an accepted, counted limit, or drop those rows?
   - **Recommendation:** keep. Changing the schema to allow several relations per pair would affect Part 1's pair head, and the loss is one label per extra edge.
2. **Fix test rows too, or only train/val?** Only 1 test row is affected (`Class X`).
   - **Recommendation:** fix it, as v5 did. The fix makes the gold graph correct, and the baseline is retrained on new data anyway.
