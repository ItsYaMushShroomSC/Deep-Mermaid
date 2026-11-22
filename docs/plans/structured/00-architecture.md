# Structure-Aware Model: Architecture Plan

Turns the paper's "Structure-Aware Model" section into a concrete design. Scope: **flowchart + mindmap first**, other types later.

## 1. Pipeline at a glance

```
description ──► Qwen3-Embedding (frozen, cached) ──► H ∈ R^{S×1024}
                                                     │
                     type head (pooled H) ──► τ ─────┤ (conditioning)
                                                     ▼
                     Structural prediction module (N=32 learned queries, 6-layer DETR-style decoder)
                       per slot i:  exist p_i · entity type · label · attrs
                       per pair (i,j): relation type (incl. "none") · edge label
                                                     │  threshold + decode labels
                                                     ▼
                     Typed graph G  (discrete, serialized)
                                                     │
                     Graph encoder (2–3 layers) ──► Graph-to-Mermaid decoder (current baseline decoder) ──► code
```

**Decided: strict bottleneck.** The graph is a **discrete bottleneck**: the renderer sees only G (plus τ), never the description. That is what makes "structure errors vs. syntax errors" separable (§8). A renderer that also sees the description is a stretch experiment, tracked in issue #20.

## 2. Data sizes (MermaidDatasetFixed)

| Type | Rows | Lines p50 / p99 / max | Notes |
|---|---|---|---|
| flowchart | 5,300 | 5 / 15 / 23 | 9% subgraphs, 4% classDef/style |
| mindmap | **135** | 21 / 21 / 25 | ~14 test examples |

- Graphs are small, so **N = 32 queries** covers everything (max ≈ 24 nodes). Pairwise head is 32×32 = 1,024 pairs: cheap.
- **Mindmap is too small to train on alone.**
  - **Decided:** generate **synthetic** mindmaps (~1,000) for training, still training one model on flowcharts + mindmaps together. A search found too little real data. See §4c.

## 3. Graph schema (unified)

**Decided:** one shared schema for every type, plus a small **per-type vocabulary**. There is no separate schema per type.

```python
Entity:   kind, label: str, attrs: dict          # slot is the identity; Mermaid IDs are not predicted
Relation: src, tgt, kind, label: str | None, attrs: dict
Graph:    diagram_type, attrs (e.g. direction), entities, relations
```

**Per-type vocabulary** (the label sets for the classifier heads):
- **Built from data:** `scripts/build_graph_vocab.py` runs the extractor on the training split and collects every entity kind, relation kind and shape per type. Values seen fewer than 5 times map to `other`.
- **Stored in git:** `deep_mermaid/graph/vocab.yaml`. The file records the dataset revision it was built from, and changes go through PR review.
- **Copied into every checkpoint** (`best/graph_vocab.yaml`), so a head index keeps its meaning even if the repo file changes later.
- **Model:** the heads cover the union of all types' vocabularies, masked to the kinds valid for the current diagram type.
- **New type:** add one extractor function and one vocab entry.

| | flowchart | mindmap |
|---|---|---|
| entity kinds | node, subgraph | node (root flag in attrs) |
| entity attrs | shape (rect, round, diamond, circle, stadium, …) | shape (default, round, square, circle, cloud, bang, hexagon) |
| relation kinds | arrow `-->`, open `---`, dotted `-.->`, thick `==>`, `contains` (subgraph→node) | `child` (parent→child) |
| relation label | edge text (`-- Yes -->`) | — |
| graph attrs | direction TD/LR/BT/RL | — |

- Ignored in phase 1: `classDef`, `style`, `click`, `linkStyle`. Measured by the round-trip check (§4).
- Sibling order in mindmaps: store an `order` attr on `child` relations (predicted as a small regression/ordinal head), or accept any order. Default: ignore order in phase 1.

## 4. Ground-truth graph extraction (new tooling, do first)

**Decided: Mermaid's own parser, not regexes and not LLM labeling.**
- **Why:** the graph is fully written in the code, so a deterministic parse is exact, free and reproducible.
- **Same tool at eval:** the identical extractor runs on model outputs for graph metrics.
- **Why not regex:** it breaks on chained edges (`A-->B-->C`), `&`, quoted labels and inline shapes.
- **Why not an LLM:** it adds noise, cost, and a "how accurate are the labels?" question for reviewers.

**Probe (verified on the pinned Mermaid 12.3 in Node):**
- `mermaid.mermaidAPI.getDiagramFromText(code).db` returns:
  - flowchart: `getVertices()` (id, label, shape), `getEdges()` (source, target, arrow type, stroke, label), `getSubGraphs()`, `getDirection()`
  - mindmap: `getMindmap()`, the full tree with labels and numeric shapes
- Example: `A -- yes --> D{Load Balancer}` → entity `{Load Balancer, diamond}`, relation `{A→D, arrow, "yes"}`.

**Pieces:**
- `tools/mermaid_validator/extract.mjs` (~100 lines): batch JSONL in/out like `validate.mjs`, same jsdom setup. One small function per diagram type.
- `deep_mermaid/graph/{schema.py, extract.py, render.py, metrics.py}`
- **Mapping tables** from Mermaid's internal names to our vocab, e.g. `arrow_point` + `dotted` → `dotted`, mindmap shape `3` → `circle`. We don't depend on Mermaid's numeric codes.
- **Rule-based renderer** `render(G) -> mermaid code` (deterministic, IDs `n0, n1, …`).
- **Round-trip check** on the whole dataset: `extract(render(extract(code))) == extract(code)` and `render(...)` validates. Target ≥ 99% for both types; failures are listed by feature.
- **Storage (decided): the gold graphs live in the HF dataset**, as a new `graph` column in `Deep-Mermaid-SCJ/MermaidDatasetFixed`. Everyone loads the same graphs and nobody re-runs extraction. Same flow as [scripts/clean_dataset/](../../../scripts/clean_dataset/):
  1. `scripts/add_graphs/build.py` loads the pinned dataset, runs the extractor, and adds the `graph` column.
  2. It writes the result **locally** (`data/mermaid-with-graphs/`: parquet, plus a CSV for browsing in a spreadsheet).
  3. **Freeze the split first, before anything is dropped:** add a `split` column (`train`/`val`/`test`) holding each row's **current** assignment from `stratified_split` (`split_seed: 0`, 80/10/10). Without it, dropping or fixing even one row reshuffles that whole type (each type is shuffled as a list) and the test set changes.
     - **Loader:** new config field `data.datasets[].split_field: split`. When set, `registry.py` reads the column instead of calling `stratified_split`.
     - **Check:** the frozen column must reproduce today's split exactly (934 test rows, same IDs), so baseline numbers stay comparable.
     - **Later drops** (§4a) remove rows without moving any others between splits.
  4. We review it locally (round-trip report, spot checks, §4a review) until it's good.
  5. **Drop the 15 rows outside our 7 types** (pie 8, timeline 3, journey 2, kanban 2) and append them to the dataset's `dropped.jsonl` with the reason, as `clean_dataset` did. 9,361 → 9,346 rows.
  6. Upload it as a **new revision** of the HF dataset, then bump `revision:` in `configs/baseline.yaml`. Old revisions stay available, so baseline runs remain reproducible.
- **Column format:** `graph` is a **JSON string**: `{"entities": [...], "relations": [...], "attrs": {...}}`. Each type has different fields, and a string works the same in parquet and CSV. Types without an extractor yet (sequence, class, …) get `null` until phase 2.
- `--verify` (as in `clean_dataset`) rebuilds the column and fails unless it is identical to the published version.

**Rules:**
- **Unparseable model output** → empty graph, which scores 0 node/edge F1.
- **Ignored in phase 1:** `classDef`, `style`, `click`, `linkStyle` (~4% of flowcharts have styles). The round-trip report counts what's lost.
- **Risk:** `db` is an undocumented Mermaid API that can change between versions. Covered by the 12.3 pin, plus a test that fails if the API changes.

### 4a. Dataset review (description ↔ graph consistency)
The parser can't be wrong relative to the code, but the **code can be wrong relative to the description** (missing step, extra node, wrong branch). We use the graphs to find those cases:
1. **Free first pass:** check whether the existing judge's scores on references (`scripts/judge.py --refs-as-preds`) already flag the bad pairs.
2. **Claude review:** Claude compares each description with its extracted graph and **flags** mismatches with a reason. It doesn't rewrite the code itself, which would bias the data toward Claude's style. Haiku with the Batch API, a few dollars for ~9.4k rows.
3. **Human check:** a person spot-checks ~50 flagged examples to measure how often a flag is a real mismatch.
4. **Fix or drop** confirmed mismatches in **train/val only**. This is safe only once the `split` column is frozen (§4, step 3). Test stays fixed so baseline numbers stay comparable. If test must change, publish a new dataset version and rerun the baseline once.
5. **Publish** the cleaned data as a new pinned revision of `MermaidDatasetFixed`, with the flag list committed for traceability.

### 4b. Other diagram types (phase 2)
The schema covers them, but some carry information that doesn't fit a plain graph:

| Type | Entities | Relations | Extra |
|---|---|---|---|
| sequence | participants | messages | **order matters** (`order` attr) |
| class | classes | inherit, compose, … | **lists of members/methods** |
| ER | entities | relations | cardinality attrs |
| gantt | tasks, sections | dependencies | **dates, durations** |
| state | states (incl. `[*]` start/end), composite states | transitions (with labels), `contains` | closest to flowchart: likely the easiest phase-2 type |

How well these fit is itself a result for the paper.

### 4c. Synthetic mindmap data

**Why synthetic:** a search of public datasets (2026-11-21) found almost no usable real data:

| Dataset | Mindmaps | Notes |
|---|---|---|
| `injaeryou/mermaid_samples_13k` | 307 unique, 173 not in ours | code only, no descriptions |
| `Celiadraw/text-to-mermaid-2` | 6 | same author as our source, likely duplicates |
| `mrdayl/Mermaid` | 3 | — |
| `ali-thowfeek/text-to-mermaid`, `bucaro/mermaid_code`, `dshut002/Mermaid_LLAMA` | 0 | — |
| `shareAI/doc2markmap` | ~1,250 trees | Chinese articles → outlines, poor fit |

**Pipeline** (`scripts/synth_mindmaps/`):
1. **Generate trees + descriptions with Claude.** Each call returns a topic, a tree of labels (JSON), and a description in the style of our real prompts.
   - **Few-shot examples come from the real train split only**, never val/test.
   - **Shape targets match the real data:** depth 2–4, ~3–5 branches, ~15–25 nodes, with some variation. Topics vary across domains, with no repeats.
   - Some node shapes (round, square, circle, cloud, bang, hexagon) at about the real rate.
2. **Render** each tree to Mermaid with our rule-based renderer (§4), so the code is valid by construction. Then run the validator anyway.
3. **Check** that the description mentions the root and most branch labels. Drop near-duplicates (of each other and of real rows).
4. **Store** in the HF dataset with `source: synthetic`, plus the generator model and prompt version.
5. **Train split only.** Val/test mindmaps stay real (the 14 original test rows), so mindmap scores measure real data.
6. **Human check:** spot-check ~50 generated examples before training.

**Optional:** the 173 code-only mindmaps from `injaeryou/mermaid_samples_13k`. Same flow, with Claude writing only the description (`source: injaeryou`). Check the license first.

**Target:** ~1,000 synthetic mindmaps (~7× the real ones). Test: does adding them improve the real mindmap test score?

**Synthetic flowcharts:** not planned. 5,300 real ones are enough.

## 5. Structural prediction module

- **Input memory:** H (cached) + a type embedding τ prepended as one extra memory token.
- **Queries:** N=32 learned embeddings (+ τ added), 6-layer Transformer decoder, d=512, cross-attends to H. Aux losses after every layer (DETR deep supervision).
- **Per-slot heads:**
  - existence: sigmoid
  - entity kind + shape: softmax heads
  - **Labels (decided):** predicted by Stage 1, using the two pieces below. The alternative (the renderer writes labels) is rejected: under the strict bottleneck (Decision 2) the renderer never sees the description, so it couldn't know the label text.
  - **label embedding**: linear → 1024-d, trained to match the frozen Qwen3 embedding of the gold label (cosine). Cheap, used in the matching cost.
  - **label text**: a small shared label decoder (2 layers, Qwen vocab, ≤16 tokens) prefixed with the slot vector and cross-attending to H, so it can copy words from the description. Run only on matched slots during training.
- **Pair head:** MLP([q_i; q_j; q_i⊙q_j]) → relation kind (K+1, incl. "none"), ordered pairs so direction is explicit. Edge labels reuse the label decoder on the pair vector (flowchart only; most edges have no label → "none" token).
- **Graph type head** (pooled H → diagram type, direction). Baseline type accuracy is already 99.8%, so this is easy.

## 6. Graph-to-Mermaid renderer

- **Input:** G serialized as one token sequence, entities in a canonical order (BFS from roots, ties by label), e.g.
  `<type=flowchart> <dir=TD> <n0> <shape=rect> Service A <n1> … <e> <n0> <arrow> <n3> <lbl> Yes …`
- **Graph encoder:** 2–3 Transformer layers over that sequence with slot-ID embeddings. A decoder with the **same architecture** as the baseline (6 layers, Qwen vocab, `modeling/decoder.py`) cross-attends to it. Generation and the KV cache are reused as code.
- **Trained from scratch (decided):** no weights come from the trained baseline. The structure-aware model is fully independent, so the comparison with the baseline is clean.
- **Shared embeddings:** the graph encoder and the renderer decoder share one token embedding, since graph labels use the same Qwen tokens.
- **Target code (decided):** reference code with node IDs **renamed** to `n0, n1, …` in order of first appearance, since the graph doesn't carry the original IDs (they're arbitrary and never drawn).
  - `canonicalize_ids(code)` in `deep_mermaid/graph/`: gets the node IDs from the extractor, then replaces them only in ID positions, never inside labels.
  - **Metrics:** BLEU/chrF/exact match are computed on renamed code for **every** model, baseline included (references and predictions both renamed). Raw-reference numbers go in the appendix.
  - **Unparseable outputs** can't be renamed and are scored as written.
  - **Unaffected:** graph metrics and validity ignore IDs anyway. Mindmaps mostly have no IDs.
- **Exposure bias:** train on gold graphs with noise (drop/add 10% nodes or edges, swap shapes, perturb labels), then fine-tune on the predictor's own graphs.

## 7. Training

- **Matching** (per example, `scipy.optimize.linear_sum_assignment`):
  `C(i, σ(i)) = −λ_ex·p_exist − λ_kind·p(kind) + λ_lbl·(1 − cos(label_emb, gold_emb))`
- **Losses on matched slots:** existence BCE (no-object weight 0.1), kind/shape CE, label cosine + label-token CE, relation CE over all ordered pairs of matched slots (unmatched pairs → "none", down-weighted), code CE in the renderer.
- **Sequential training (decided).** G is discrete, so the code loss can't flow back into Part 1. The two parts are trained one after the other, each with its own loss:
  1. **Part 1 (structural predictor)** on gold graphs, loss `L_ent + λ_rel·L_rel` only.
  2. **Part 2 (renderer)** on noisy gold graphs, loss `L_code` only.
  3. **Part 2 fine-tuned on Part 1's predicted graphs** (Part 1 frozen, its graphs generated once and cached), loss `L_code` only. This reduces the train/test mismatch.
- Same accelerate loop, encoder cache, W&B and checkpointing as the baseline. Each part is its own run and checkpoint.
- **Paper wording:** keep the equation, but state that the graph is discrete, so the structural module (`L_ent + λ_rel·L_rel`) and the renderer (`L_code`) are trained sequentially with separate losses, not end-to-end. `λ_code` then has no effect and can be dropped from the equation.

## 8. Evaluation

**Decided: start simple.** The first evaluation compares the **full model vs. the baseline**, using the existing `evaluate.py` metrics:
- validity, type accuracy
- BLEU/chrF/exact match, on renamed IDs (§6)
- LLM judge
- all overall and per diagram type

**Deferred to issue #21** (after the full comparison works):
- **Stage-isolation setups:** gold graph + learned renderer; predicted graph + rule-based renderer
- **Graph metrics** (node/edge F1, …) on both models' outputs

These back the paper's "diagnose structure vs. syntax errors separately" claim, so the paper needs them eventually.

**Later ablations:** no type conditioning; N ∈ {16, 32, 64}. **Stretch, if time allows:** renderer with description access (issue #20).

## 9. Proposed PRs (each with its own plan PR first)

1. **Graph tooling:** schema, `extract.mjs`, rule-based renderer, round-trip report, graph metrics, graph metrics on baseline outputs.
2. **Structural predictor:** queries + heads + Hungarian loss; checked with training losses and spot checks.
3. **Renderer:** graph encoder + baseline decoder on gold graphs.
4. **Full pipeline:** predicted-graph fine-tuning, `evaluate.py` support for the full model, comparison with the baseline, W&B summary.
5. **More types:** state (transitions, composite states), sequence (message order as an attr), class, ER (cardinality attrs), Gantt (dates/deps as attrs).

## 10. Open questions

- ~~**Q1. Mindmap data.**~~ **Decided:** ~1,000 synthetic mindmaps for training only; real data was too scarce (§4c).
- ~~**Q2. Bottleneck strictness.**~~ **Decided:** strict (graph only). Description access is deferred to issue #20.
- **Q3. Is the learned renderer worth it?** For flowcharts and mindmaps the rule-based renderer is likely ~100% valid. The learned renderer matters more for later types and for style. Revisit with issue #21 (predicted graph + rule-based renderer may beat the full model on these two types).
- ~~**Q4. Canonicalized IDs.**~~ **Decided:** rename to `n0, n1, …`; text metrics on renamed code for all models (§6).
