# Structure-Aware Model: Architecture Plan

Turns the paper's "Structure-Aware Model" section into a concrete design. **Scope: all 7 diagram types from the start** (flowchart, sequence, class, ER, state, gantt, mindmap). There are no separate phases.

## 1. Pipeline at a glance

```
description ──► Qwen3-Embedding (frozen, cached) ──► H ∈ R^{S×1024}
                                                     │
                     type head (pooled H) ──► τ ─────┤ (conditioning)
                                                     ▼
                     Part 1: structural prediction module (N=60 learned queries, 6-layer DETR-style decoder)
                       per slot i:  exist p_i · entity kind · label · attrs
                       per pair (i,j): relation kind (incl. "none") · edge label · attrs
                                                     │  threshold + decode labels
                                                     ▼
                     Typed graph G  (discrete, serialized)
                                                     │
                     Part 2: graph encoder (2–3 layers) ──► decoder (baseline architecture, trained from scratch) ──► code
```

- **Strict bottleneck (decided):** the renderer (Part 2) sees only G (plus τ), never the description. When the output is wrong, we can then tell whether the graph or the code-writing was at fault (full analysis in issue #21).
- **Stretch experiment:** a renderer that also sees the description, tracked in issue #20.
- **Type conditioning τ:** the gold type during training, the type head's prediction at test (baseline type accuracy is already 99.8%).

## 2. Data sizes

Current `MermaidDatasetFixed` (before PR 1 adds data, §4c):

| Type | Rows | Entities p50 / p99 / max (approx.) | Notes |
|---|---|---|---|
| flowchart | 5,300 | 5 / 15 / 23 | 9% subgraphs, 4% classDef/style |
| sequence | 1,303 | 9 / 16 / 26 | participants + messages; **61% repeat a sender→receiver pair** |
| class | 853 | 4 / 7 / 9 | members are attrs, not entities |
| ER | 685 | ≤ 42 lines incl. attributes | attributes are attrs, so far fewer entities |
| gantt | 572 | 5 / 7 / 8 | tasks |
| state | 498 | 6 / 12 / 13 | states |
| mindmap | 135 | 21 / 21 / 25 | ~14 test examples |

- **N = 60 queries, with a cap of 48 entities per graph (decided 2026-11-24).** No graph in the dataset has more than 48 entities (v6, below), so Part 1 always has at least 12 spare slots. Pair head: 60×60 = 3,600 pairs, still cheap.
  - **Measured on v4 (PR 2–3):** only mindmaps exceed 48 entities, about 15–25 of 1,106 (max 77, p99 51), roughly 0.1% of the dataset. The largest of the other types: sequence ~46, state 35, gantt ~30, flowchart 22, class 14, ER 13.
  - **Over-cap rows are dropped from the dataset (v6, PR 3b, decided 2026-11-27)**, from every split, so the baseline, Part 1 and Part 2 all use the same rows. This replaces skipping them at load. On v5, 20 mindmaps (49–77 entities, all train) were dropped. The caps live in `deep_mermaid/graph/caps.py`.
- After PR 1, every type has ≥ 1,000 rows (§4c). One model is trained on all 7 types together.
- **Mindmap test has only 14 real rows**, so its score is noisy. Report it with that caveat (e.g. a bootstrap interval).

## 3. Graph schema (unified)

**Decided:** one shared schema for every type, plus a small **per-type vocabulary**. There is no separate schema per type.

```python
Entity:   kind, label: str, attrs: dict          # slot is the identity; Mermaid IDs are not predicted
Relation: src, tgt, kind, label: str | None, attrs: dict
Graph:    diagram_type, attrs (e.g. direction, title), entities, relations
```

**Each pair of entities has at most one relation.** The pair head predicts one relation per ordered pair. Anything that can repeat between the same two entities (sequence messages) is therefore made an **entity** of its own.

**Per-type mapping:**

| Type | Entity kinds | Relation kinds | Attrs |
|---|---|---|---|
| flowchart | node, subgraph | arrow, open, dotted, thick, `contains` (subgraph→node) | node shape; edge label; graph direction |
| mindmap | node (root flag) | `child` (parent→child) | node shape |
| state | state, start `[*]`, end `[*]`, composite | transition (with label), `contains` (composite→state) | special shapes (choice, fork, join) |
| sequence | participant, actor, **message**, block (loop/alt/opt) | `from` / `to` (message→participant), **`next`** (message→message, gives order), `contains` (block→message) | message arrow type; message text is the label |
| class | class | inheritance, composition, aggregation, association, dependency, realization, link | **members** (text attr), annotation (`<<interface>>`); relation label + end cardinalities |
| ER | entity | relationship | **attribute block** (text attr); relation label; cardinality of each end (`\|o`, `\|\|`, `}o`, `}\|`); identifying or not |
| gantt | section, task | `contains` (section→task), `after` (dependency), `next` (task order) | task timing text (`2024-01-01, 3d`), status (done/active/crit); graph `dateFormat`, title |

- **Free-text attrs** (class members, ER attribute blocks, gantt timing) are written by the label decoder, the same way as labels (§5).
- **Ignored for now:** `classDef`, `style`, `click`, `linkStyle` (flowchart), sequence notes and activations, class/state notes, gantt `excludes`/`axisFormat`. The round-trip check (§4) counts what's lost per type.
- **Mindmap sibling order:** ignored for now (any order is fine).

**Per-type vocabulary** (the label sets for the classifier heads):
- **Built from data:** `scripts/build_graph_vocab.py` runs the extractor on the training split and collects every entity kind, relation kind and categorical attr value per type. Values seen fewer than 5 times map to `other`.
- **Stored in git:** `deep_mermaid/graph/vocab.yaml`. The file records the dataset revision it was built from, and changes go through PR review.
- **Copied into every checkpoint** (`best/graph_vocab.yaml`), so a head index keeps its meaning even if the repo file changes later.
- **Model:** the heads cover the union of all types' vocabularies, masked to the kinds valid for the current diagram type.

## 4. Ground-truth graph extraction (PR 2–3)

**Decided: Mermaid's own parser, not regexes and not LLM labeling.**
- **Why:** the graph is fully written in the code, so a deterministic parse is exact, free and reproducible.
- **Same tool at eval:** the identical extractor runs on model outputs.
- **Why not regex:** it breaks on chained edges (`A-->B-->C`), `&`, quoted labels and inline shapes.
- **Why not an LLM:** it adds noise, cost, and a "how accurate are the labels?" question for reviewers.

**Probe (verified for flowchart and mindmap on the pinned Mermaid 12.3 in Node):**
- `mermaid.mermaidAPI.getDiagramFromText(code).db` returns:
  - flowchart: `getVertices()` (id, label, shape), `getEdges()` (source, target, arrow type, stroke, label), `getSubGraphs()`, `getDirection()`
  - mindmap: `getMindmap()`, the full tree with labels and numeric shapes
- Example: `A -- yes --> D{Load Balancer}` → entity `{Load Balancer, diamond}`, relation `{A→D, arrow, "yes"}`.
- **To verify in PR 2–3:** the DB accessors for the other 5 types (e.g. sequence actors/messages, class classes/relations, ER entities/relationships, state states/relations, gantt tasks). If a type's DB lacks something, fall back to that type's parser output for just that field.

**Pieces:**
- `tools/mermaid_validator/extract.mjs`: batch JSONL in/out like `validate.mjs`, same jsdom setup. One small function per diagram type.
- `deep_mermaid/graph/{schema.py, extract.py, render.py, canonical.py, metrics.py}`
- **Mapping tables** from Mermaid's internal names to our vocab, e.g. `arrow_point` + `dotted` → `dotted`, mindmap shape `3` → `circle`. We don't depend on Mermaid's numeric codes.
- **Rule-based renderer** `render(G) -> mermaid code`, deterministic, one function per type.
- **Round-trip check** on the whole dataset, per type: `extract(render(extract(code))) == extract(code)` and `render(...)` validates. Target ≥ 99% per type; failures are listed by feature.
- **Risk:** `db` is an undocumented Mermaid API that can change between versions. Covered by the 12.3 pin, plus a test that fails if the API changes.

**Canonical order** (`canonical.py`; one definition, used everywhere):
- Entities are ordered by **BFS from the roots** (entities with no incoming relation; self-loops ignored). Roots and siblings are sorted by label, then kind, attrs and outgoing relations, then by original index. When the queue runs out (cycles, unreached parts), BFS restarts from the smallest unvisited entity.
- **Order in the diagram is carried by relations, not by entity order** (PR 3, decision 20): `next` for sequence messages and gantt tasks, `order` for sequence participants. So gantt tasks in one section get `n{i}` sorted by label, not in file order. A predicted graph gets the same order, since it has no positions.
- This single order is used for:
  1. the renderer's input serialization (§6)
  2. the **ID renaming** of target code (§6)
  3. the ID renaming of references and of every model's outputs before BLEU/chrF (§8)
- So `<n3>` in the serialized graph is always `n3` in the code.

**Storage (decided): the gold graphs live in the HF dataset**, as a new `graph` column in `Deep-Mermaid-SCJ/MermaidDatasetFixed`. Everyone loads the same graphs and nobody re-runs extraction. Added in **PR 4a as v7** (plan [004](004-dataset-graphs.md)), together with `output_renamed`, the renamed target code (§6). Load them with `data.datasets[].graph_field: graph` and `renamed_code_field: output_renamed`. Original plan:
1. `scripts/add_graphs/build.py` loads the pinned PR 1 dataset, runs the extractor, and adds the `graph` column for all 7 types.
2. It writes the result **locally** (`data/mermaid-with-graphs/`: parquet, plus a CSV for browsing in a spreadsheet).
3. We review it locally (round-trip report, spot checks, §4a review) until it's good.
4. Upload it as a **new revision** of the HF dataset, then bump `revision:` in the config. Old revisions stay available, so baseline runs remain reproducible.

- **Column format:** `graph` is a **JSON string**: `{"entities": [...], "relations": [...], "attrs": {...}}`. Each type has different fields, and a string works the same in parquet and CSV.
- `--verify` (as in `clean_dataset`) rebuilds the column and fails unless it is identical to the published version.
- **Unparseable model output** → empty graph (relevant to graph metrics in issue #21).

### 4a. Dataset review (description ↔ graph consistency, PR 4)
The parser can't be wrong relative to the code, but the **code can be wrong relative to the description** (missing step, extra node, wrong branch). We use the graphs to find those cases:
1. **Free first pass:** check whether the existing judge's scores on references (`scripts/judge.py --refs-as-preds`) already flag the bad pairs.
2. **Claude review:** Claude compares each description with its extracted graph and **flags** mismatches with a reason. It doesn't rewrite the code itself, which would bias the data toward Claude's style. Haiku with the Batch API: a few dollars for ~11.7k rows.
3. **Human check:** a person spot-checks ~50 flagged examples to measure how often a flag is a real mismatch.
4. **Fix or drop** confirmed mismatches in **train/val only**. This is safe because the `split` column is frozen in PR 1 (§4c, step 1). Test stays fixed so baseline numbers stay comparable.
5. **Publish** with the `graph` column revision, with the flag list committed for traceability.

### 4c. Full dataset: frozen split, added data, synthetic mindmaps (PR 1)

> **Updated in [01-dataset.md](01-dataset.md):** new sources (ali-thowfeek, Lucas, CoreFidelity, Jeronimo; not Celiadraw-2), an LLM prompt-normalization pass, a 5,000-row cap per type, and no synthetic data for any type. Where they differ, 01-dataset.md wins.

**Goal: at least 1,000 rows per type**, using found real data first and synthetic data only where that isn't enough.

**Step 1: freeze the split first, before any row is added or dropped.**
- Add a `split` column (`train`/`val`/`test`) holding each row's **current** assignment from `stratified_split` (`split_seed: 0`, 80/10/10). Without it, dropping or fixing even one row reshuffles that whole type (each type is shuffled as a list), and the test set changes.
- **Loader:** new config field `data.datasets[].split_field: split`. When set, `registry.py` reads the column instead of calling `stratified_split`.
- **Check:** the frozen column must reproduce today's split exactly (934 test rows, same IDs).

**Step 2: drop the 15 rows outside our 7 types** (pie 8, timeline 3, journey 2, kanban 2) and log them in `dropped.jsonl`. 9,361 → 9,346 rows.

**Step 3: add found real data.** Searched 2026-11-21. After dedupe (against our rows and across sources), validator-passing rows with descriptions:

| Type | Ours | Found (valid, new) | Total | Synthetic needed |
|---|---|---|---|---|
| flowchart | 5,300 | — | 5,300 | — |
| sequence | 1,303 | — | 1,303 | — |
| class | 853 | 626 | 1,479 | — |
| ER | 685 | 351 | 1,036 | — |
| gantt | 572 | 434 | 1,006 | — |
| state | 498 | 769 | 1,267 | — |
| mindmap | 135 | 176 | 311 | **~690** |

- **Sources:** almost all from `Celiadraw/text-to-mermaid-2` and `ali-thowfeek/text-to-mermaid` (plus a few from `bucaro/mermaid_code` and `mrdayl/Mermaid`). `injaeryou/mermaid_samples_13k` (code only) adds nothing beyond these.
- **Repairable rows:** another ~170 rows fail the validator (87 ER) and can be repaired with the `clean_dataset` rules, as a buffer.
- **Required checks:**
  - **Near-duplicate check against our val/test.** `Celiadraw/text-to-mermaid-2` is from the same author as our source, so reworded copies of test rows are likely. Anything too similar is dropped.
  - **License** of each source.
  - **Style:** new descriptions vs. ours (length, wording). The breakdown by `source` will show it.
- **Pipeline:**
  - Normalize to our columns (`prompt`, `output`, `diagram_type`) plus a **`source` column**.
  - Clean with the `clean_dataset` pipeline (validator, rule fixes, drop the rest, log drops).
- **Split:** added rows go to **train only**, so val/test stay the original real rows and baseline numbers stay comparable.

**Step 4: synthetic mindmaps (~690).** `scripts/synth_mindmaps/`:
1. **Generate with Claude:** a topic, the Mermaid mindmap code and a description in the style of our real prompts.
   - The rule-based renderer doesn't exist yet in PR 1, so Claude writes the code directly. Mindmap syntax is just indentation, so this is low-risk.
   - **Few-shot examples come from the real train split only.**
   - **Shape targets match the real data:** depth 2–4, ~3–5 branches, ~15–25 nodes, with some variation. Topics vary across domains, with no repeats. Some node shapes at about the real rate.
2. **Validate** each diagram with the validator, and retry or drop failures.
3. **Check:**
   - The description names the root topic and covers the main branches in natural wording, about as explicitly as real prompts do (not a list of every label).
   - Drop near-duplicates (of each other and of real rows).
4. **Store** with `source: synthetic`, plus the generator model and prompt version. **Train split only.**
5. **Human check:** spot-check ~50 examples.

**Step 5:** build locally (parquet + CSV), review, then upload as a new HF dataset revision. Same flow as `scripts/clean_dataset/`, with `--verify`.

**Baseline fairness:** the baseline is **retrained on the PR 1 dataset**. Both models then cover the same 7 types on the same data, so the comparison is between architectures.

**Balance:** after PR 1 every type has ≥ 1,000 rows, but flowcharts are still ~5×. Add balanced sampling across types (e.g. ∝ count^0.5) only if rare types still lag.

## 5. Part 1: structural prediction module

- **Input memory:** H (cached) + a type embedding τ prepended as one extra memory token.
- **Queries:** N=60 learned embeddings (+ τ added; no graph has more than 48 entities, §2), 6-layer Transformer decoder, d=512, cross-attends to H. Aux losses after every layer (DETR deep supervision).
- **Per-slot heads:**
  - existence: sigmoid
  - entity kind + categorical attrs (shape, status, annotation): softmax heads, masked by type
  - **Labels (decided):** predicted by Part 1, using the two pieces below. The alternative (the renderer writes labels) is rejected: under the strict bottleneck the renderer never sees the description, so it couldn't know the label text.
  - **label embedding**: linear → 1024-d, trained to match the frozen Qwen3 embedding of the gold label (cosine). Cheap, used in the matching cost.
  - **label decoder**: a small shared decoder (2 layers, Qwen vocab) prefixed with the slot vector and cross-attending to H, so it can copy words from the description. It writes labels and **free-text attrs** (class members, ER attribute blocks, gantt timing). Run only on matched slots during training.
    - **Length caps (decided 2026-11-24):** labels **16** Qwen tokens, free-text attrs **64**. **Rows with a longer target are dropped from the dataset (v6, decided 2026-11-27)** rather than cut at the cap, since a cut label no longer matches the gold code. On v5 that was 22 rows with a long label and 2 with a long free-text attr (2 of them in test).
    - **Measured on v4:**
      - Labels: p99 ≤ 11 per type. About 30 of ~180k labels are longer than 16 (sequence messages 20, ER 4, a few in flowchart/state), with a max of 22.
      - Free-text attrs: class member blocks have p99 43 and max 99, and 4 of 13,309 are longer than 64. ER attribute blocks (max 33) and gantt timing (max 44) always fit.
- **Pair head:** MLP([q_i; q_j; q_i⊙q_j]) → relation kind (K+1, incl. "none"), ordered pairs so direction is explicit. Categorical relation attrs (e.g. ER/class cardinalities) are extra small heads on the pair vector. Relation labels reuse the label decoder on the pair vector.
  - **Self-edges are kept (decided 2026-11-24), so the pair head also scores the diagonal `(i, i)`.** On v4, about 120 diagrams (~0.7%) have one: state 89 (self-transitions like `Polling --> Polling : retry`), class 21, ER 10, flowchart 3. Sequence self-messages are not self-edges: a message is its own entity, linked to its participant by one `self` relation.
- **Graph type head** (pooled H → diagram type) plus small heads for categorical graph attrs (e.g. flowchart direction).

## 6. Part 2: Graph-to-Mermaid renderer

- **Input:** G serialized as one token sequence in the **canonical order** (§4), e.g.
  `<type=flowchart> <dir=TD> <n0> <shape=rect> Service A <n1> … <e> <n0> <arrow> <n3> <lbl> Yes …`
- **Graph encoder:** 2–3 Transformer layers over that sequence with slot-ID embeddings. A decoder with the **same architecture** as the baseline (6 layers, Qwen vocab, `modeling/decoder.py`) cross-attends to it. Generation and the KV cache are reused as code.
- **Trained from scratch (decided):** no weights come from the trained baseline. The structure-aware model is fully independent, so the comparison with the baseline is clean.
- **Shared embeddings:** the graph encoder and the renderer decoder share one token embedding, since graph labels use the same Qwen tokens.
- **Target code (decided):** reference code with node IDs renamed to `n0, n1, …` in the canonical order (§4), since the graph doesn't carry the original IDs (they're arbitrary and never drawn). Styling, notes and comments are also removed. Updated by PR 2 (plan 002, decisions 10 and 12) and PR 3:
  - **Hidden IDs are renamed:**
    - flowchart node and subgraph IDs with a label (`A[Start]` → `n0[Start]`)
    - state IDs with a description (`state "Waiting" as s1`)
    - choice/fork/join states (they show no text)
    - mindmap nodes with brackets (`A[Branch]`)
    - sequence participant aliases (`participant A as Alice`)
    - gantt task IDs, including inside `after` references
  - **Shown flowchart IDs are renamed too, with the label written in:** a bare node `A` becomes `n0["A"]`, and an untitled subgraph `subgraph Outer` becomes `subgraph n2["Outer"]`. The diagram shows the same text, and every flowchart node is `n{i}`.
  - **Kept as written:**
    - names that are the visible label: class names, ER entity names, plain state names, plain participant names
    - default-shape mindmap nodes, whose only syntax is their bare text
    - gantt tasks without an ID
  - **Removed from the target code:** styling (`classDef`, `class`, `:::`, `style`, `linkStyle`, `click`), notes, `%%` comments, mindmap icons, and sequence activations and boxes. The graph can't express them, so a renderer that draws only what the graph says would otherwise learn to invent them.
  - `canonicalize_ids(codes)` in `deep_mermaid/graph/canonical.py`: finds ID positions with **Mermaid's own lexer** (so text inside labels is never touched), renames them, and re-extracts the result to verify it matches the original graph. If not, the original code is kept, and the failure is counted. On v4 it succeeds for 100% of flowchart, state and mindmap diagrams.
  - **Metrics:** BLEU/chrF/exact match are computed on renamed code for **every** model, baseline included (references and predictions both renamed). Raw-reference numbers go in the appendix.
  - **Unparseable outputs** can't be renamed and are scored as written.
- **Faithful renderer (decided):** trained on **gold graphs only**, so it learns to write exactly what the graph says.
  - No training on noisy or predicted graphs. There the target code would contain things missing from the input graph, which would teach the renderer to invent nodes and labels it can't know.
  - Part 1's mistakes therefore show up as faithfully drawn wrong diagrams, which keeps errors attributable to the stage that made them.

## 7. Training

- **Matching** (per example, `scipy.optimize.linear_sum_assignment`):
  `C(i, σ(i)) = −λ_ex·p_exist − λ_kind·p(kind) + λ_lbl·(1 − cos(label_emb, gold_emb))`
- **Losses on matched slots:**
  - existence BCE (no-object weight 0.1)
  - kind / categorical-attr CE
  - label cosine + label/attr-text token CE
  - relation CE over all ordered pairs of matched slots (unmatched pairs → "none", down-weighted)
- **Separate training (decided).** G is discrete, so the code loss can't flow back into Part 1. Each part has its own loss:
  1. **Part 1 (structural predictor):** on gold graphs, loss `L_ent + λ_rel·L_rel`.
  2. **Part 2 (renderer):** on gold graphs, loss `L_code`.
  - Neither part needs the other's outputs during training, so the two runs are independent and can run at the same time. At test, Part 1's predicted graph feeds Part 2.
- Same accelerate loop, encoder cache, W&B and checkpointing as the baseline. Each part is its own run and checkpoint.
- **Paper wording:** keep the equation, but state that the graph is discrete, so the structural module (`L_ent + λ_rel·L_rel`) and the renderer (`L_code`) are trained separately with their own losses, not end-to-end. `λ_code` then has no effect and can be dropped from the equation.

## 8. Evaluation

**Decided: start simple.** The first evaluation compares the **full model vs. the retrained baseline** on all 7 types, using the existing `evaluate.py` metrics:
- validity, type accuracy
- BLEU/chrF/exact match, on renamed IDs (§6)
- LLM judge
- all overall and per diagram type (mindmap with the small-sample caveat, §2)

**Deferred to issue #21** (after the full comparison works):
- **Stage-isolation setups:** gold graph + learned renderer; predicted graph + rule-based renderer
- **Graph metrics** (node/edge F1, …) on both models' outputs

These back the paper's "diagnose structure vs. syntax errors separately" claim, so the paper needs them eventually.

**Later ablations:** no type conditioning; N ∈ {48, 60, 80}. **Stretch, if time allows:** renderer with description access (issue #20).

## 9. Proposed PRs (each with its own plan PR first)

Rough sizes for reference; past code PRs were ~1,000–1,200 lines.

| # | PR | Contents | Est. lines |
|---|---|---|---|
| 1 | **Full dataset** | Frozen `split` column + loader `split_field`; drop 15 off-type rows; merge found data (dedupe, near-dup check vs. val/test, cleaning, `source` column); ~690 synthetic mindmaps; upload new revision; retrain baseline on it (§4c) | ~800 |
| 2 | **Graph tooling A** | Schema, `extract.mjs`, rule-based renderer, round-trip check, canonical order + ID renaming, vocab builder, for **flowchart, state, mindmap** (the graph-like types) (§3–§4) | ~1,200 |
| 3 | **Graph tooling B** | Same pieces for **sequence, class, ER, gantt** (messages as entities, `next` order, free-text attrs, cardinalities) | ~1,200 |
| 4 | **Dataset v2** | `graph` column for all 7 types, Claude description↔graph review, upload new revision (§4, §4a) | ~500 |
| 5 | **Structural predictor (Part 1)** | Queries, heads, Hungarian matching, losses, label decoder, graph data loading (§5, §7) | ~1,400 |
| 6 | **Renderer (Part 2)** | Graph serialization, graph encoder + decoder (baseline architecture, from scratch) (§6) | ~700 |
| 7 | **Full pipeline + evaluation** | Part 1 → Part 2 inference, `evaluate.py` support, renamed-ID metrics, comparison with the baseline (§8) | ~700 |

PRs 2 and 3 split one job (graph tooling for all 7 types) by type to keep reviews at the usual size.

Follow-ups: issue #20 (renderer with description access), issue #21 (stage-isolation setups + graph metrics).

## 10. Open questions

- ~~**Q1. Data per type.**~~ **Decided:** ≥ 1,000 rows per type: found real data first, ~690 synthetic mindmaps for the rest, train only (§4c).
- ~~**Q2. Bottleneck strictness.**~~ **Decided:** strict (graph only). Description access is deferred to issue #20.
- **Q3. Is the learned renderer worth it?** The rule-based renderer is likely ~100% valid on gold graphs. If "predicted graph + rule-based renderer" beats the full model, the learned renderer isn't pulling its weight. Revisit with issue #21.
- ~~**Q4. Canonicalized IDs.**~~ **Decided:** rename hidden IDs to `n0, n1, …` in canonical order; text metrics on renamed code for all models (§6).
- ~~**Q5. Staged scope.**~~ **Decided:** all 7 types from the start, no phase 1/phase 2.
