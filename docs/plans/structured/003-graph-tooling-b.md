# Structured PR 3: Graph tooling B (sequence, class, ER, gantt)

Branch: `structured/03-graph-tooling-b` · Depends on: PR 2 (graph tooling A, commit `bbc0e12`, not merged yet) · Architecture: [00-architecture.md](00-architecture.md) §3–§4, §6 · Previous: [002-graph-tooling-a.md](002-graph-tooling-a.md)

## Goal
Extend PR 2's graph tools to the other four types: **sequence, class, ER, gantt**. After this PR, every row of the dataset can be turned into a graph, which PR 4 stores as the `graph` column.

PR 2 already built the shared pieces: schema, `extract.mjs`, the Python mapping, renderer, round-trip report, canonical order, ID renaming and vocab. This PR adds one mapping, one renderer and one renaming rule per new type. These types need things PR 2's types didn't:
- **Messages as entities** (sequence): the same two participants exchange many messages, but the schema allows one relation per pair.
- **Order** (sequence messages, gantt tasks): carried by `next` relations.
- **Free-text attrs:** class members, ER attribute blocks, gantt timing.
- **Cardinalities** (class, ER): per-end categorical attrs on relations.

## Scope
**In**
- `extract.mjs`: dumpers for the four types. Gantt captures tasks through a hook instead of `getTasks()` (see Facts).
- `extract.py`: `from_raw_sequence/class/er/gantt` + their mapping tables, and `strip_styling` rules for the four types
- `render.py`: four renderers
- `canonical.py`: renaming rules for sequence aliases and gantt task IDs
- `schema.py`: free-text attrs compared after whitespace normalization
- `vocab.py`: categorical and free-text attr keys per type; `vocab.yaml` rebuilt for all 7 types
- `graph_roundtrip.py`: structure flags for the new types; defaults to all 7 types
- Tests, plus new snapshot entries for the API-change test

**Out**
- The `graph` dataset column and its upload (PR 4)
- Model-side choices this PR only measures: the number of query slots N, and the label decoder's length cap (PR 5)
- Sequence notes, boxes and create/destroy; class notes and namespaces; gantt `axisFormat`/`tickInterval`/`todayMarker`/`click`. All counted, and removed from the target code (PR 2 decision 12).

## Facts this plan relies on
Probed on 2026-11-24 on **dataset v4** (`3de5c9c`, all splits) with mermaid 12.3.0 on Node 24, using a scratch dump of every diagram's `db`.

| Type | Rows (train / val / test) | Parsed by our dump |
|---|---|---|
| sequenceDiagram | 3,870 (3,096 / 387 / 387) | 100% |
| classDiagram | 2,891 (2,313 / 289 / 289) | 100% |
| erDiagram | 1,366 (1,092 / 137 / 137) | 100% |
| gantt | 985 (906 / 39 / 40) | **79% via `getTasks()`**; 100% via the `addTask` hook |

**Sequence** (`getActors()`, `getMessages()`):
- `getMessages()` is **one flat list**. Blocks appear as marker entries (loop 10/11, alt 12/13/14, opt 15/16, par 19/20/21, critical 27/28/29, break 30/31, rect 22/23). Notes (2), activations (17/18) and autonumber (26) are mixed in. Blocks are rebuilt with a stack.
- **71% of diagrams repeat a sender→receiver pair**, so messages must be entities, as the architecture says.
- **17% have self-messages** (`A->>A`): one message entity would need both `from` and `to` relations to the *same* participant, which breaks one-relation-per-pair (decision 3).
- Arrow types: solid `->>` 17,786, dotted `-->>` 11,383, open `->` 413, dotted open 110, async `-)` 73, cross 21, other 7.
- Features: aliases (`participant A as Alice`) 37%, `alt`/`else` 21%, `actor` kind 20%, activations 18%, `loop` 13%, `opt` 11%, `par`/`and` 7%, notes 6%, autonumber 3%, `critical`/`option` 2%, `break`/`rect` < 0.5%, boxes and create/destroy ≈ 0.
- Sizes p50 / p99 / max: participants 3 / 7 / 10; messages 7 / 25 / 33; **entities (participants + messages + blocks, counting each `else`/`and` section as a block) 11 / 36 / 46**; message text 17 / 39 / 61 characters.

**Class** (`getClasses()`, `getRelations()`):
- Relation = a marker at each end (`type1` at `id1`, `type2` at `id2`: 0 aggregation, 1 extension, 2 composition, 3 arrow, `"none"`) + `lineType` (0 solid, 1 dotted). Most common: `-->` 4,511, `--` 1,657, `..>` 1,477, `<|--` 841, `*--` 769, `--o` 525, `o--` 395, `--|>` 323, `<--` 285, `--*` 283. **Both directions of the same relation are written** (`A <|-- B` and `B --|> A`), so the mapping has to normalize direction.
- Features: relation labels 79%, cardinalities 58%, annotations (`<<interface>>`) 10%, notes 4%, the reverse pair present 2%, duplicate pair 1%, self-relation 0.7%. Generics, namespaces and `class A["Label"]` ≈ 0.
- Members and methods come back as separate lists, with text slightly rewritten (`+eat() void` → `\+eat() : void`).
- Sizes: classes 5 / 12 / 14; relations 4 / 14 / 17; members+methods per class 3 / 7 / 12; **member block 45 / 147 / 308 characters**.

**ER** (`getEntities()`, `getRelationships()`):
- Relationships refer to internal IDs (`entity-CUSTOMER-0`), mapped back via `.id`. **`cardA`/`cardB` are swapped relative to the text:** in `A |o--|| B`, `cardA` is the `||` next to B.
- Attributes are structured: `type`, `name`, `keys` (PK/FK/UK), `comment`.
- Cardinality pairs: `}o..||` dominates (3,963), then `||..||` 262, `}|..}|` 237.
- Features: attribute keys 43%, empty relationship label 8%, reverse pair 3%, non-identifying (`..`) 2%, multiple keys 1%, duplicate pair 1%, self-relation 1%. Aliases and comments ≈ 0.
- Sizes: entities 4 / 11 / 13; relationships 3 / 10 / 13; attributes per entity 3 / 7 / 8; **attribute block 49 / 115 / 141 characters**.

**Gantt:**
- **`getTasks()` throws on 21% of gantt diagrams** ("Invalid date:30"), even though they are valid Mermaid. 208 of the 210 have no `dateFormat` line and use plain numbers or times (`Green Light :active, 0, 30`). `getTasks()` computes real dates, and the default format can't read those.
- **Fix, verified:** wrap the gantt db's `addTask(descr, data)` before parsing. It records every task's name, raw data (`:done, t1, 2024-01-01, 3d`) and current section, in order, without computing dates. The gantt db is one shared object, so the wrapper stays in place for the whole batch. The title, sections and `dateFormat` still come from the db.
- `dateFormat` comes back with a leading space (`" YYYY-MM-DD"`), so it needs trimming.
- Features: title 100%, user-written task IDs 74%, `after` dependencies 58%, status flags (done/active/crit) 31%, milestones 18%, `excludes` 9%, tasks before any section 9%. `until`, `vert`, `includes` and `axisFormat` ≈ 0.
- Sizes: tasks 6 / 21 / 23; sections 4 / 7 / 7; **timing text 20 / 60 / 73 characters**.

## Design decisions to review

### Per-type mapping
| Type | Entities | Relations | Attrs |
|---|---|---|---|
| sequence | `participant`, `actor`, `message`, `block` | `from`, `to`, `self` (message → participant), `next` (message → message), `contains` (block → message or block), `order` (participant → next participant) | message `arrow`; block `block_type` ∈ {loop, alt, else, opt, par, and, critical, option, break, rect}; graph `autonumber` |
| class | `class` | `inheritance`, `realization`, `composition`, `aggregation`, `association`, `dependency`, `link`, `dashed_link` | class `annotation`, `members` (free text); relation `card_src`, `card_tgt` |
| ER | `entity` | `relationship` | entity `attributes` (free text); relation `card_src`, `card_tgt`, `identifying` |
| gantt | `section`, `task` | `contains` (section → task), `next` (task → next task), `after` (task → its prerequisite) | task `timing` (free text), `done`, `active`, `crit`, `milestone`; graph `title` (free text), `dateFormat`, `excludes` (free text) |

### Sequence
1. **Blocks are entities, and so are their later sections (decided: no new entity kind).** The flat message list is rebuilt into a tree with a stack:
   - A `block` has a `block_type` and a label (the condition text, e.g. `every minute`).
   - Messages in the block's first section are its direct children.
   - **A later section (`else`, `and`, `option`) is another `block`** (`block_type` = `else`/`and`/`option`), contained in its `alt`/`par`/`critical` block, with its own label and messages. That keeps `alt` with two outcomes (21% of diagrams) instead of flattening it, using only the existing `block` kind and `contains` relation.
   - Nested blocks are children of their enclosing block or section.
2. **Message order is a `next` chain** through all messages in diagram order, across blocks. A block's position follows from its first message, so blocks need no `next` of their own.
3. **Self-messages use one relation, `self`**, instead of `from` + `to` to the same participant, which the one-per-pair schema can't hold. This affects 17% of diagrams.
4. **Participant order is kept** with `order` relations (participant → next participant). The left-to-right column order is visible in the diagram, and canonical order would otherwise sort participants by name. This is not in the architecture's table. **Accepted by the PR owner (2026-11-24).**
5. **Participant IDs:** an alias (`participant A as Alice`, 37%) is a hidden ID: the label is `Alice`, and `A` is renamed to `n{i}`. A plain participant name is shown, so it stays unchanged (as for plain state names in PR 2).
6. **Activations (18%) are removed like styling (decided):** both `activate X`/`deactivate X` lines and the `+`/`-` arrow suffixes (`->>+`) are **removed from the target code and counted**, as in PR 2 decision 12. They draw bars, but the structure doesn't depend on them, and no new feature is added for them.
7. **Notes, boxes and create/destroy are removed and counted.** `autonumber` becomes a graph attr, since it's one bit and changes every message's text.

### Class
8. **Relation direction is normalized** so the same meaning gives the same relation. For marker relations, `src` is the end *without* the marker and `tgt` the end with it: `A <|-- B` and `B --|> A` both become `B → A` (inheritance). Unmarked relations (`--`, `..`) keep the written order. Two-ended relations (≈ 0%) map to their first end, and are counted.
9. **Relation kinds** come from (marker, line): extension + solid = `inheritance`, extension + dotted = `realization`, composition, aggregation, arrow + solid = `association`, arrow + dotted = `dependency`, none + solid = `link`, none + dotted = `dashed_link`. Lollipop interfaces are mapped if they appear, else `other`.
10. **Members are one free-text attr:** attribute lines first, then method lines, in Mermaid's order, each line as Mermaid stores it. The renderer writes them inside `class X { … }`. **Risk:** Mermaid rewrites member text when it parses (`+eat() void` → `\+eat() : void`). The renderer must write text that parses back to the same string; the round-trip check verifies this.
11. **Cardinalities** (`"1"`, `"many"`, `"0..*"`, …) are categorical attrs per end (`card_src`, `card_tgt`), with `other` for rare values. They're attached to their ends *after* direction normalization. The relation label is the `: text` after the relation.

### ER
12. **Entity names are shown, so they're never renamed.** Aliases are ≈ 0%.
13. **Attributes are one free-text attr**, one line per attribute in the form `type name KEYS "comment"`, the same form the renderer writes back.
14. **Cardinalities:** `card_src`/`card_tgt` ∈ {`zero_or_one`, `only_one`, `zero_or_more`, `one_or_more`}, taken from Mermaid's swapped `cardA`/`cardB` (Facts). Plus `identifying` (`--` vs `..`). `src`/`tgt` follow the written order (ER relationships have no direction convention to normalize). A test pins the swap with each of the four symbols at each end.

### Gantt
15. **Gantt tasks come from the `addTask` hook, never from `getTasks()`.** The task's raw data string is split in Python into tags (`done`, `active`, `crit`, `milestone`), an optional ID, an optional `after X [Y …]` start, and the remaining timing text.
16. **`after` becomes relations** from the task to each prerequisite, and is removed from the timing text, because it names hidden IDs. The renderer writes `after n3` again. The direction is task → prerequisite, so an `after` relation and a `next` relation never land on the same ordered pair (`next` goes from the earlier task to the later one).
17. **Task IDs are hidden** (74% of diagrams write them): they're renamed to `n{i}` in the target code, including inside `after` references. Tasks without an ID stay without one. The ID sits inside the task's data text, so the renaming rule edits that text field by field (ID position, `after` list), and the usual re-extraction check verifies it.
18. **Graph attrs:** `title` (free text), `dateFormat` (categorical, trimmed), `excludes` (free text, since it changes the chart). `axisFormat`, `tickInterval`, `todayMarker`, `includes` and `click` are removed and counted.

### Shared
19. **Free-text attrs** (`members`, `attributes`, `timing`, `title`, `excludes`) are listed per type in `vocab.py`, next to the categorical ones. `graphs_equal` compares them after the same whitespace normalization as labels. The vocab builder skips them, but records their length in Qwen tokens.
20. **Canonical order is unchanged.** Ordered information lives in `next` and `order` relations, not in entity order, so the BFS order from PR 2 still works, and a predicted graph's order is still computable without positions.
21. **The pair head must cover the diagonal** (self-relations: class 0.7%, ER 0.7%), as noted in PR 2.

## To measure during the PR
The Facts come from a scratch dump. Re-measure these with the real extractor and put them in the PR description:
- **Free-text attr lengths in Qwen tokens** (p50 / p99 / max): class member blocks reach 308 characters, roughly 100 tokens. That's far above the 16-token label cap, so PR 5 needs a separate cap for free-text attrs.
- **Entities per diagram**, with sequence blocks and branches, and gantt sections, counted as entities.
- Round-trip failure groups per type, especially class member text (decision 10) and ER cardinalities (decision 14).

## Files
```
tools/mermaid_validator/extract.mjs          (+ sequence, class, ER, gantt dumpers; gantt addTask hook)
deep_mermaid/graph/extract.py                (+ from_raw_sequence/class/er/gantt, mapping tables, strip rules)
deep_mermaid/graph/render.py                 (+ render_sequence/class/er/gantt)
deep_mermaid/graph/canonical.py              (+ sequence alias and gantt task-ID renaming)
deep_mermaid/graph/schema.py                 (free-text attrs normalized in graphs_equal)
deep_mermaid/graph/vocab.py, vocab.yaml      (categorical + free-text keys for 7 types; rebuilt)
scripts/graph_roundtrip.py                   (all 7 types by default; new structure flags)
tests/test_graph_extract.py                  (+ mapping tests per type; snapshot entries)
tests/test_graph_render.py                   (+ round-trip cases per type)
tests/test_graph_canonical.py                (+ renaming and stripping cases)
tests/fixtures/graph_raw_snapshot.json       (+ 4 types)
```
Estimated size: ~1,300 lines, about 40% of it tests.

## Tests
**Pure Python:**
- Mapping from hand-written raw dumps, per type:
  - **sequence:** nested blocks and `else` sections as blocks, self-message → `self`, the `next` chain across blocks, aliases
  - **class:** both directions of inheritance give the same relation, every marker/line combination, cardinalities on the right ends after normalization
  - **ER:** each cardinality symbol at each end
  - **gantt:** splitting the data string (tags, ID, `after a b`, timing), tasks without a section
- Strip rules: sequence notes (single and multi-line), activations in both forms, class notes, gantt `axisFormat`/`todayMarker`.

**Node** (batched into one call per test file, as in PR 2):
- Round-trip cases per type: every sequence arrow and block type, class members with visibility and return types, ER attributes with keys and comments, gantt with and without `dateFormat` (including the numeric case that breaks `getTasks()`).
- Renaming:
  - sequence aliases renamed, plain names kept
  - gantt IDs renamed inside the data and in `after` lists, and never inside task names
- Snapshot entries for the four types (API-change guard).

## Results (2026-11-25, dataset v4, all 18,094 rows, `scripts/graph_roundtrip.py`)
| Type | Rows | Parsed | Render valid | Round-trip | Renamed |
|---|---|---|---|---|---|
| flowchart | 5,300 | 100% | 100% | 100% | 100% |
| state | 2,576 | 100% | 100% | 100% | 100% |
| mindmap | 1,106 | 100% | 100% | 100% | 100% |
| sequence | 3,870 | 100% | 100% | 100% | 100% |
| class | 2,891 | 100% | 99.9% | 99.9% | 100% |
| ER | 1,366 | 100% | 100% | 100% | 100% |
| gantt | 985 | 100% | 100% | 100% | 100% |

- **The 3 class failures are input quirks:** 2 diagrams write `Class X` with a capital C, which Mermaid accepts but reads as no classes at all, so the graph is empty and can't be rendered. One class name is written with a space in backticks.
- **Sizes p50 / p99 / max (entities):** sequence 11 / 36 / 46, gantt 10 / 26 / 29, class 5 / 12 / 14, ER 4 / 11 / 13. Only mindmaps exceed the 48-entity cap (1.8%, about 20 diagrams).
- **Over the length caps (cut, architecture §5):** labels over 16 tokens: 27 in total (sequence 20, ER 4, state 2, flowchart 1). Free-text attrs over 64 tokens: 2 (class 1, gantt 1). Free-text p99: class members 36, ER attributes 28, gantt 22 tokens.
- **Features:** sequence aliases 37%, alt/else 21%, self-messages 17%, activations 17% (removed); class members 98%, labels 79%, cardinalities 58%; ER attributes 64%; gantt task IDs 59%, `after` 46%, `after` pointing at an ID that doesn't exist 3.1%.

### Changes found while implementing
- **Keyword-like names:** a participant whose name reads as a sequence keyword (`Participant`, `Loop`) is written as an alias (`participant n3 as Participant`), and an ER entity named like an ER keyword (`CLASS`) is quoted, as the sources do.
- **Gantt `after X` with no task `X`** (3.1% of gantt diagrams) stays in the task's timing text, so the task keeps its start and can still carry its own ID.
- **Gantt tasks with more than two timing items** (e.g. `Electronics : 20, 15, 30, …`) get an ID slot when rendered, because Mermaid reads the first of 3+ items as the ID.
- **Sequence renaming uses the lexer's exact positions**, since participant IDs sit directly against arrows (`A->>B`), so a whole-word search can't find them.

## Acceptance criteria
- `pytest` passes, and the graph tests stay batched (about 30 s in total).
- `scripts/graph_roundtrip.py` on all 7 types of v4: extraction 100%, render validity 100%, round-trip ≥ 99% and renaming ≥ 99%, per type. The report goes in the PR description, with the token-length table.
- `vocab.yaml` rebuilt from the v4 train split for all 7 types.

## Risks and things to check (owner checklist)
- [ ] **Decisions 3 (`self`) and 4 (participant `order`, accepted) extend the architecture's table.** Tell the architecture owner.
- [ ] **Class member text round-trip** (decision 10) is the most likely source of failures.
- [ ] **Entity cap (decided: N = 60 slots, graphs over 48 entities skipped by Part 1, architecture §2).** Sequence reaches ~46 entities, just under the cap, so re-check with the real extractor: anything over 48 is skipped by Part 1 too. The round-trip report should print how many graphs per type exceed 48.
- [ ] **Free-text attr length** (~100 tokens max for class members) needs its own decoder cap in PR 5.
- [ ] **The gantt `addTask` hook relies on Mermaid internals** (a method name on a shared object). The snapshot test covers it.

## Review checklist
- [ ] OK with `else`/`and`/`option` sections as `block` entities inside their parent block (1)
- [ ] OK with `self` for self-messages and `order` for participant order (3, 4)
- [ ] OK with removing activations, notes and boxes from the target code (6, 7)
- [ ] OK with class relation direction normalization and the kind table (8, 9)
- [ ] OK with members and ER attributes as one free-text attr each (10, 13)
- [ ] OK with gantt tasks from the `addTask` hook, and `after` as relations (15, 16)
