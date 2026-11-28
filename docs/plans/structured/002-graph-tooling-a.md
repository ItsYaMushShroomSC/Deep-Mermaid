# Structured PR 2: Graph tooling A (flowchart, state, mindmap)

Branch: `structured/02-graph-tooling-a` · Depends on: nothing in code. The final round-trip report runs on the PR 1 dataset revision if PR 1 has landed by then · Architecture: [00-architecture.md](00-architecture.md) §3–§4, §6

## Goal
Build the tools that turn Mermaid code into our typed graph and back, for the three graph-like types: **flowchart, state, mindmap**. PR 3 adds sequence, class, ER and gantt to the same pieces, so this PR also fixes the shared design:
- **Schema:** one `Graph` / `Entity` / `Relation` format for every type, stored as JSON
- **Extractor:** code → graph with Mermaid's own parser (`extract.mjs` + a Python wrapper)
- **Rule-based renderer:** graph → code, deterministic
- **Round-trip check:** `extract(render(G)) == G` for every gold graph, plus a per-type report of what the graph loses
- **Canonical order + ID renaming:** one entity order used everywhere, and `canonicalize_ids(code)`, which renames hidden IDs to `n0, n1, …`
- **Vocab builder:** `vocab.yaml` with the kinds and categorical attribute values per type

This PR doesn't touch the dataset, the model or training. It only converts strings to graphs and back.

## Scope
**In**
- `tools/mermaid_validator/extract.mjs`: batch JSONL in/out like `validate.mjs`. It dispatches on diagram type and has one dump function each for flowchart, state and mindmap. Other types return `error: "unsupported:<type>"` until PR 3.
- `deep_mermaid/graph/schema.py`: dataclasses, JSON (de)serialization, graph equality
- `deep_mermaid/graph/extract.py`: Python wrapper plus one `from_raw_<type>()` per type, which maps Mermaid's internal names to our vocab
- `deep_mermaid/graph/render.py`: `render(graph) -> str`, one function per type
- `deep_mermaid/graph/canonical.py`: `canonical_order(graph)`, `canonicalize(graph)`, `canonicalize_ids(code)`
- `deep_mermaid/graph/vocab.yaml` (flowchart, state, mindmap only) + `scripts/build_graph_vocab.py`
- `scripts/graph_roundtrip.py`: runs extract → render → extract on a dataset split and prints the per-type report (pass rate, failures by feature, dropped-feature counts, entity-count stats)
- Tests, and a README section

**Out**
- Sequence, class, ER and gantt (PR 3)
- The `graph` dataset column, the HF upload and the description↔graph review (PR 4)
- Serializing the graph into tokens for the renderer model (PR 6). This PR only fixes the *order* that serialization will use.
- Graph metrics such as node/edge F1 (issue #21)
- `classDef`, `style`, `click`, `linkStyle`, `:::class`, notes, mindmap icons. These are counted as losses, not modelled (architecture §3).

## Facts this plan relies on
Probed on 2026-11-23 with `mermaid@12.3.0` through `mermaid.mermaidAPI.getDiagramFromText(code).db`. The probe ran on Node 20.17 with jsdom 25.0.1, because the local machine doesn't have Node ≥ 22.12 yet. The jsdom version only provides the DOM shim, but **re-run the probe on the pinned setup** (Node 22, jsdom 29.1.1) before relying on it (see Risks).

**Flowchart** (`getVertices()` → Map, `getEdges()`, `getSubGraphs()`, `getDirection()`):
- Chained edges (`A --> B --> C`) and `&` come out already expanded into separate edges.
- **An edge's style is two fields:** `type` ∈ {`arrow_point`, `arrow_open`, `arrow_circle`, `arrow_cross`, `double_arrow_point`, `double_arrow_circle`, `double_arrow_cross`} and `stroke` ∈ {`normal`, `thick`, `dotted`, `invisible`}. For example, `-.-` is `arrow_open` + `dotted`, and `~~~` is `arrow_open` + `invisible`. There is also `length` (extra dashes).
- **Shapes have Mermaid's own names:** `square` (`[ ]`), `round`, `stadium`, `circle`, `diamond`, `hexagon`, `cylinder`, `odd`, `lean_right`, … A bare node (`A`) has shape `null` and its label is its ID.
- **The new `A@{ shape: cyl }` syntax returns `cyl`, not `cylinder`.** The shape map has to merge such synonyms.
- **Duplicate edges are kept:** `A-->B` twice gives two edges. **Self-loops** (`A-->A`) occur.
- **Subgraphs:**
  - The list comes innermost first. `nodes` holds the *direct* children only, so a nested subgraph shows up as a child ID (`Outer.nodes = ["Inner", "D"]`).
  - A subgraph used as an edge endpoint (`Outer --> A`) also appears in `getVertices()`.
- **Labels are normalized by Mermaid:** `<br/>` becomes `<br>`. `labelType` is `text`, `string` (quoted) or `markdown`.
- `classDef`/`:::` show up in `classes`, and `click` adds the class `clickable`.

**State** (walk `getRootDocV2()`; `getStates()`/`getRelations()` only cover the top level):
- The doc is a tree of `state`, `relation` and `dir` statements, and composites have their own `doc`. Composites nest.
- **`[*]` becomes one start and one end node per scope**: `root_start`, `root_end`, `Comp_start`. Several `[*]` in one scope merge.
- `state "Long name" as L` and `L : text` give the ID `L` with a separate description. `descriptions` is a list and can hold several lines.
- Shapes: `type` ∈ {`default`, `choice`, `fork`, `join`, `divider`}.
- **The concurrency dividers (`--`) get random IDs** (`id-b74yaeli6j5-1`), so they must never reach the graph.
- **Duplicate transitions are kept:** `A --> B : x` and `A --> B : y` give two relations.
- Transitions can cross composite boundaries (a state inside `Outer/Inner2` → a root state) and can target a composite.
- Notes appear as `state` statements with a `note` field.

**Mindmap** (`getMindmap()`, a tree):
- Shapes are numbers: 0 default, 1 round `( )`, 2 square `[ ]`, 3 circle `(( ))`, 4 cloud `)( `, 5 bang `))((`, 6 hexagon `{{ }}`.
- `nodeId` is the text before the brackets, and `descr` is the shown label. A bare node has `nodeId == descr`.
- `::icon(...)` sets `icon`. `B:::urgent` written on the same line was *not* parsed as a class (`descr` was `"B:::urgent"`). Check how the dataset writes classes.

**Batching:** parsing diagrams one after another in one process doesn't leak state between them (counters reset and no leftover nodes), so one Node process per batch works, as in `validate.mjs`.

## To measure first (day 1, before coding the renderer)
These frequencies decide several of the decisions below. Measure them with a first version of `extract.mjs` that only dumps raw data, on all splits of the pinned dataset, and paste the table into this plan:

| Feature | Type | Why it matters |
|---|---|---|
| diagrams with ≥ 1 duplicate edge/transition (same ordered pair) | flowchart, state | one relation per pair (decision 4) |
| diagrams with self-loops | flowchart, state | pair head needs the diagonal (decision 5) |
| `classDef` / `style` / `click` / `linkStyle` / `:::` | all three | target code has things the graph can't express (decision 11) |
| `@{ shape }` syntax, markdown labels, `<br>` in labels | flowchart | shape synonyms, label normalization |
| edge `length` > 1, `~~~` invisible links | flowchart | lost or kept |
| bare nodes (`A` with no brackets), untitled subgraphs | flowchart | ID renaming changes the visible text (decision 9) |
| nested subgraphs, edges to/from subgraphs, a node in two subgraphs | flowchart | `contains` and edge collide on the same pair |
| concurrency dividers, notes, multi-line descriptions | state | lost |
| states declared as `state "x" as y` or `y : x` | state | hidden-ID renaming |
| icons, classes | mindmap | lost |
| entities per diagram: p50 / p99 / max, **including subgraphs and start/end nodes** | all three | N = 48 queries (architecture §2) |
| label length in Qwen tokens: p50 / p99 / max | all three | the label decoder's 16-token cap (architecture §5) |

### Measured (2026-11-24, dataset v4 `3de5c9c`, all splits, `scripts/graph_roundtrip.py`)
| | flowchart (5,300) | state (2,576) | mindmap (1,106) |
|---|---|---|---|
| parsed / render valid / round-trip / renamed | 100% / 100% / 100% / 100% | 100% / 100% / 100% / 100% | 100% / 100% / 100% / 100% |
| duplicate relation | 0.6% | 2.1% (decision 4) | — |
| self-loop | 0.1% | 3.5% | — |
| styling / notes / comments | 4.2% / — / 0% | 0.4% / 6.9% / 0.3% | 0% / — / 0.1% |
| bare nodes / untitled subgraphs / auto-ID subgraphs | 18.6% / 0.9% / 8.0% | — | — |
| described states / choice-fork-join / composites | — | 12.3% / 17.0% / 16.3% | — |
| concurrency regions (`--`) | — | 2.6% | — |
| `X <<choice>>` without `state` (fixed up, counted) | — | 0.5% | — |
| non-rectangle shapes | 2.2% | — | — |
| icons | — | — | 0.1% |
| entities p50 / p99 / max | 6 / 13 / 22 | 7 / 28 / 35 | 13 / **51 / 77** |
| relations p50 / p99 / max | 5 / 13 / 21 | 7 / 43 / 63 | 12 / 50 / 76 |
| label Qwen tokens p50 / p99 / max | 2 / 7 / 18 | 2 / 7 / 22 | 2 / 5 / 16 |

- **N = 48 is too small for mindmaps:** the p99 is 51 and the max is 77. Raise N to ~80, or cap mindmap size in the data. **Open, for PR 5.**
- **A few labels exceed the 16-token label cap** (max 22); p99 is 7.
- **Flowcharts are very uniform:** in train, 99% of edges are solid arrows and 99% of nodes are rectangles (`vocab.yaml`). PR 5's classifier heads will be very imbalanced.
- **Changes for v4:**
  - Concurrency regions became `region` entities (`composite → region → states`), each with its own `[*]`, instead of being flattened.
  - Start/end IDs are named after their scope (`Bid/region1_start`), so the random divider IDs never reach the graph.
  - The state renderer declares plain states first in each scope, and orders composite blocks and regions so that a block comes before any block that mentions its states.

## Design decisions to review

### Schema
1. **One JSON shape for every type.** Entities are a list. Relations refer to entities by **index** into that list, in canonical order.
   ```json
   {"diagram_type": "flowchart",
    "attrs": {"direction": "LR"},
    "entities":  [{"id": "A", "kind": "node", "label": "Start", "attrs": {"shape": "rect"}},
                  {"id": "B", "kind": "node", "label": "Check", "attrs": {"shape": "diamond"}}],
    "relations": [{"src": 0, "tgt": 1, "kind": "solid", "label": "yes", "attrs": {"head": "arrow"}}]}
   ```
   - **`id` is the original Mermaid ID.** It is kept for debugging and for `canonicalize_ids`, but the model never predicts it, and **graph equality ignores it**.
   - `attrs` values are strings (or booleans), never Mermaid's numeric codes.
   - `diagram_type` uses the canonical names from `diagram_types.py` (`flowchart`, `stateDiagram`, `mindmap`).
2. **Graph equality** (`schema.graphs_equal(a, b)`, used by the round-trip check):
   - Both graphs are canonicalized first.
   - Entity `id` is ignored.
   - Labels are compared after `normalize_label()`: trim, collapse whitespace, and `<br/>`/`<br />` → `<br>`.
   - The first difference is returned as a short string (`"entity 3 label: 'A' != 'B'"`) for the report.
3. **The extractor also returns what it dropped.** `ExtractResult.dropped` is a counter such as `{"classDef": 2, "duplicate_relation": 1}`. It is kept out of the graph and feeds the round-trip report's "lost by feature" table.

### Per-type mapping
| Type | Entities | Relations | Attrs |
|---|---|---|---|
| flowchart | `node`, `subgraph` | `solid`, `dotted`, `thick`, `invisible` (from `stroke`), `contains` (subgraph → node or subgraph) | node `shape`; edge `head` ∈ {arrow, open, circle, cross} and `both_ends` (bool); graph `direction` |
| state | `state`, `start`, `end`, `composite`, `region` | `transition` (label = event text), `contains` (composite → child or region, region → child, including their own start/end) | state `shape` ∈ {default, choice, fork, join}; graph `direction` |
| mindmap | `node` | `child` (parent → child) | node `shape` ∈ {default, round, square, circle, cloud, bang, hexagon} |

4. **Duplicate relations (same ordered pair):** the schema allows one relation per pair, so **the first one is kept, the rest are dropped and counted** (`duplicate_relation`). Revisit if the measurement shows this in more than ~3% of a type's diagrams. For state diagrams, two events between the same two states carry meaning, so if that happens often, the alternative is to merge the labels (`"x / y"`).
   - **Measured on the old dataset: over the threshold for state (5.6% of diagrams; flowchart 0.6%).** On v4 it's 2.1% of state diagrams, now under the threshold. Of the 30 duplicate state pairs, 12 repeat the same label (harmless to drop) and 18 have different events, e.g. `Payment → Idle` on "Payment Successful" and on "Payment Failed". **Open:** keep the first (current code), or merge different labels.
5. **Self-loops are kept** as relations with `src == tgt`. **PR 5 must score the diagonal `(i, i)` of the pair head.** Note this in the PR 5 plan.
6. **Flowchart edge style is a relation kind plus two attrs, not one combined kind.** The kind is the line (`stroke`), `head` is the arrowhead, and `both_ends` marks `<-->`. That keeps each classifier head small, and Mermaid's 7 × 4 combinations don't need their own kinds. Edge `length` is dropped and counted.
7. **Shape maps merge synonyms**: `square`/`rect`/`@{shape: rect}` → `rect`, `cyl`/`cylinder` → `cylinder`, bare (`null`) → `rect`. The full table lives in `extract.py` next to the renderer's reverse table, and a test checks that every vocab value has a renderer entry.
8. **State scopes:**
   - Start/end nodes are entities of kind `start`/`end`, contained in their composite (or at the root), so `[*]` inside a composite round-trips.
   - **Concurrency regions are `region` entities** (changed for v4, where 2.6% of state diagrams use them): `composite → region → states`, each region with its own `[*]`. Their IDs are deterministic (`<composite>/region1`), so Mermaid's random divider IDs never reach the graph.
   - Notes are dropped and counted.
   - Multi-line descriptions are joined with `<br>`.
   - The state label is its description if it has one, otherwise its ID.

### Canonical order and ID renaming
9. **Canonical order** (`canonical_order(graph) -> list[int]`). It must work from the graph alone, because Part 1's predicted graphs have no "order of appearance".
   - **Roots:** entities with no incoming relation of any kind (`contains`, `child` and edges all count). Ties are broken by `(label, original index)`.
   - **BFS from the roots.** Children are visited in `(relation kind, label, original index)` order.
   - **Cycles and unreached entities:** when the queue empties, BFS restarts from the unvisited entity with the lowest `(label, original index)`. Flowchart and state loops make this common, so it is tested directly.
   - `canonicalize(graph)` reorders `entities`, rewrites every relation's `src`/`tgt`, and sorts relations by `(src, tgt)`.
   - **Consequence to accept:** sibling order in the canonical graph is by label, while the renamed target code keeps the reference's own line order. `n0, n1, …` therefore don't appear in increasing order in the code. That is fine for the renderer model, but stated here so it isn't a surprise in PR 6.
10. **`canonicalize_ids(code) -> str`** renames **hidden IDs** to `n{i}` in canonical order:
    - **Hidden:** a flowchart node or subgraph with a separate label/title (`A[Start]`, `subgraph S1[Group]`), a state with a description, a choice/fork/join state (they show no text, so their label is `""`), and a mindmap node with brackets (`A[Branch]`).
    - **Shown** (bare flowchart `A`, a subgraph without a title, a plain state, a bare mindmap node): the ID *is* the label.
      - **Problem:** architecture §6 says not to rename these, but then `n0, n1, …` has gaps, and the renderer has to copy arbitrary IDs from labels.
      - **Decided:** rename them too, and write the label at the first occurrence (`A` → `n0["A"]`, `subgraph Outer` → `subgraph n2["Outer"]`). The diagram shows the same text, and every node is `n{i}`. For state, `Idle` → `state "Idle" as n0` is a bigger rewrite, so **plain state names stay unchanged**, as the architecture says.
      - **Mindmap (changed during implementation):** a default-shape node has no syntax other than its bare text, so it can't be renamed without changing its shape. Only bracketed nodes are renamed, and a bracketed node with no ID (`["text"]`) gets one inserted (`n3["text"]`).
      - This changes architecture §6 ("only hidden IDs are renamed"), so §6 is updated to match.
    - **How (changed during implementation):** instead of a hand-written lexer, ID positions come from **Mermaid's own lexer** (`extract.mjs` with `tokens: true`). It marks node references as `NODE_STRING`/`ID`/`NODE_ID` and label text as `TEXT`/`EDGE_TEXT`/`DESCR`, so text inside labels is never touched. Some state tokens (`CHOICE`, `COMPOSIT_STATE`) are positioned at the start of their statement, so the ID is searched as a whole word from there.
    - **Verified every time:** the renamed code is extracted again and must give a graph equal to the original (decision 2), with every `id` equal to its `n{i}`. If not, the original code is returned unchanged and the failure is counted. Target: **≥ 99% renamed per type**.

### Renderer
11. **`render(graph) -> str` is deterministic and simple, not pretty.**
    - **Order:** the header and direction, then entities in canonical order, then relations in `(src, tgt)` order.
    - **IDs:** always `n{i}`. Labels are always quoted (`n0["…"]`), with `"` → `#quot;`.
    - **State:** each composite's contents are written inside its `state n3 { … }` block. A transition is written in the innermost scope that contains both endpoints. Each state is declared in its own scope before any transition mentions it, so Mermaid doesn't place it at the wrong level (**test this with cross-boundary transitions**).
    - **Mindmap:** two spaces of indentation per level.
    - **Not a training target.** The renderer model learns the renamed *reference* code (architecture §6). This renderer exists for the round-trip check and for the "predicted graph + rule-based renderer" setup (open question Q3).
12. **Styling and notes are removed from the target code (decided).** The graph drops them, so if they stayed in the renamed reference code, the renderer model would learn to **invent** them, which goes against the "faithful renderer" decision (architecture §6).
    - **Removed** by `canonicalize_ids`: `classDef`, `class`, `:::name`, `style`, `linkStyle`, `click`, state notes, mindmap `::icon(...)`, and `%%` comments.
    - **Checked:** the cleaned code must still validate and extract to the same graph (the same check as decision 10).
    - **Still in the target code, so not covered:** duplicate edges/transitions and state concurrency regions. Removing them would change the structure, not just the look. Their frequency is reported in the round-trip report.
    - **Effect on metrics:** BLEU/chrF are computed on the cleaned references for every model, baseline included, the same way as the renamed IDs.

### Extractor plumbing
13. **`extract.mjs` dumps only the Mermaid fields we use, as plain JSON** (Maps and Sets converted), with tree walks done in JS. **All mapping to our vocab is done in Python**, so the mapping tables are unit-tested without Node, and Mermaid's quirks stay in one place.
    - **Protocol:** `{"id", "code"}` in, `{"id", "type", "raw", "error"}` out, in the same order. One bad diagram never stops the batch.
    - It shares `validate.mjs`'s jsdom setup. Move that setup to a small `dom.mjs` imported by both.
14. **Python API**, mirroring `validate_mermaid()`:
    ```python
    @dataclass
    class ExtractResult:
        graph: Graph | None          # None if the code doesn't parse or the type is unsupported
        error: str | None
        dropped: dict[str, int]

    def extract_graphs(codes: list[str], validator_dir=..., timeout_s=600) -> list[ExtractResult]
    ```
    Callers that need "unparseable → empty graph" (the metrics in issue #21) do that themselves.
15. **API-change guard:** a `node`-marked test parses one fixed diagram per type and compares the raw dump with a committed snapshot. If a Mermaid upgrade changes the internal `db`, this test fails before the dataset column goes stale.

### Vocab
16. `scripts/build_graph_vocab.py --split train` writes `deep_mermaid/graph/vocab.yaml`:
    - the dataset name and revision
    - per type: entity kinds, relation kinds, and each categorical attr with its values and counts
    - values seen fewer than 5 times map to `other`
    - **Problem:** the renderer can't draw `other`. Proposal: every attr has a **render default** (shape `other` → `rect`), and the round-trip report counts these cases.
    - PR 3 adds its four types to the same file.
17. **The vocab is built from train only.** Values that appear only in val/test map to `other` at extraction time, so `extract` takes the vocab as an optional argument. Without it, the raw mapped values are kept (that's how the vocab builder runs).

## Round-trip report (`scripts/graph_roundtrip.py`)
```
python scripts/graph_roundtrip.py --types flowchart stateDiagram mindmap [--split all] [--out outputs/roundtrip/]
```
Per type, it prints and writes `roundtrip.json` plus `failures.jsonl`:
- **parsed:** how many references extract at all (should be 100% on the cleaned data)
- **render valid:** `render(G)` passes `validate_mermaid` (target 100%)
- **round-trip:** `graphs_equal(extract(render(G)), G)` (target ≥ 99%)
- **rename ok:** `canonicalize_ids` verified (target ≥ 99%)
- **lost features:** how many diagrams drop each feature (`classDef`, `duplicate_relation`, …)
- **size:** entity counts p50/p99/max and label token lengths p50/p99/max (Qwen tokenizer)
- **failures:** grouped by the first-difference message, with 3 examples each

## Files
```
tools/mermaid_validator/dom.mjs              shared jsdom setup (moved out of validate.mjs)
tools/mermaid_validator/extract.mjs          stdin JSONL -> stdout JSONL raw graph dumps
tools/mermaid_validator/validate.mjs         (imports dom.mjs; no behavior change)
deep_mermaid/graph/__init__.py
deep_mermaid/graph/schema.py                 Graph, Entity, Relation, to/from JSON, graphs_equal, normalize_label
deep_mermaid/graph/extract.py                extract_graphs(), from_raw_flowchart/state/mindmap, mapping tables
deep_mermaid/graph/render.py                 render(), one function per type
deep_mermaid/graph/canonical.py              canonical_order, canonicalize, canonicalize_ids (+ per-type lexers)
deep_mermaid/graph/vocab.py                  build_vocab, load_vocab, apply_vocab (unseen values -> other)
deep_mermaid/graph/vocab.yaml                flowchart, stateDiagram, mindmap
scripts/build_graph_vocab.py
scripts/graph_roundtrip.py
tests/test_graph_schema.py
tests/test_graph_extract.py                  mapping tests on raw fixtures (pure Python) + node-marked end-to-end
tests/test_graph_render.py
tests/test_graph_canonical.py
tests/fixtures/graph_raw_snapshot.json       API-change guard (decision 15)
README.md                                    (+ graph tools section)
```
Estimated size: ~1,200 lines, about 40% of it tests.

## Tests
**Pure Python (always run):**
- **Schema:** JSON round-trip, `graphs_equal` ignores `id` and entity order (after canonicalize), `normalize_label` cases.
- **Mapping:** for each type, hand-written raw dumps → the expected graph. This covers every shape and edge type in the Facts, the shape synonyms, duplicate edges (first kept, counted), self-loops, nested subgraphs, `[*]` inside composites, dividers dropped (no random IDs anywhere in the output), and multi-line descriptions.
- **Canonical order:** a DAG, a pure cycle (no roots), two disconnected parts, duplicate labels (falls back to the original index), and a mindmap tree. Running `canonicalize` twice gives the same result as once.
- **Vocab:** every vocab value has a render entry, and `other` renders to the default.

**`node`-marked (skip without Node/`npm ci`, like `test_mermaid_validity.py`):**
- For about 10 hand-written diagrams per type, covering the cases above: the output of `render` is valid, and the round-trip holds.
- **`canonicalize_ids`:**
  - labels containing an ID as a word (`A[A is ready]`, `A -- go to B --> B`) are not touched inside the label
  - a bare node gets its label written in
  - a failed verification returns the original code
- **API snapshot** (decision 15).
- **Batch behavior:** order is kept on a mixed batch, a bad diagram doesn't stop the batch, and an unsupported type returns `unsupported:<type>`.

## Acceptance criteria
- `pytest` passes, and the `node` tests run on a machine with Node ≥ 22.12 and `npm ci`.
- On every split of the pinned dataset, `scripts/graph_roundtrip.py` shows, for each of flowchart, stateDiagram and mindmap:
  - extraction 100%
  - render validity 100%
  - round-trip ≥ 99%
  - rename ≥ 99%
- The report is pasted into the PR description. Any type under target lists its failure groups with a plan.
- The "To measure first" table above is filled in, and decisions 4, 10 and 12 are confirmed or revised from it.
- `vocab.yaml` is committed with the dataset revision it was built from.

## Risks and things to check (owner checklist)
- [ ] **Node version:** the local machine has Node 20.17, and jsdom 29 fails on it. Upgrade to Node ≥ 22.12 and re-run the probe on the pinned setup to confirm the Facts.
- [ ] **Decisions 10 and 12 change architecture §6** (renaming bare IDs; removing styling and notes from the target code). Update §6 to match both.
- [ ] **Self-loops need the pair head's diagonal** (decision 5). Add it to the PR 5 plan.
- [ ] **Label escaping** (`#quot;`, `<br>`, markdown) is the most likely cause of round-trip failures.
- [ ] **Sizes:** N = 48 and the 16-token label cap still fit once subgraphs and start/end nodes count as entities.
- [ ] **PR 1 timing:** if PR 1 lands first, re-run the round-trip report on its revision.

## Review checklist
- [ ] OK with the unified JSON schema, relations by index, and `id` ignored for equality (1, 2)
- [ ] OK with keeping the first of duplicate relations and counting the rest (4)
- [ ] OK with the canonical order definition (9)
- [ ] OK with renaming shown flowchart/mindmap IDs too (label written in), but not plain state names (10)
- [ ] OK with removing styling, notes and `%%` comments from the target code (12)
