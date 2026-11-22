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

The graph is a **discrete bottleneck**: the renderer sees only G (plus τ), not the text. That is what makes "structure errors vs. syntax errors" separable (§7).

## 2. Data sizes (MermaidDatasetFixed)

| Type | Rows | Lines p50 / p99 / max | Notes |
|---|---|---|---|
| flowchart | 5,300 | 5 / 15 / 23 | 9% subgraphs, 4% classDef/style |
| mindmap | **135** | 21 / 21 / 25 | ~14 test examples |

- Graphs are small, so **N = 32 queries** covers everything (max ≈ 24 nodes). Pairwise head is 32×32 = 1,024 pairs: cheap.
- **Mindmap is too small to train on alone.** See open question Q1.

## 3. Graph schema (unified)

```python
Entity:   kind, label: str, attrs: dict          # slot is the identity; Mermaid IDs are not predicted
Relation: src, tgt, kind, label: str | None, attrs: dict
Graph:    diagram_type, attrs (e.g. direction), entities, relations
```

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

- **Use Mermaid's own parser**, not regexes: add `tools/mermaid_validator/extract.mjs`, which parses each diagram and dumps the diagram DB (flowchart: `getVertices()`, `getEdges()`, `getSubGraphs()`, `getDirection()`; mindmap: the node tree). Same pinned Mermaid 12.3 + jsdom as the validator.
- Python side: `deep_mermaid/graph/{schema.py, extract.py, render.py, metrics.py}`.
- **Rule-based renderer** `render(G) -> mermaid code` (deterministic, IDs `n0, n1, …`).
- **Round-trip check** on the whole dataset: `extract(render(extract(code))) == extract(code)` and `render(...)` validates. Target ≥ 99% for both types; anything lost is listed by feature.
- Cache extracted graphs next to the encoder cache.

## 5. Structural prediction module

- **Input memory:** H (cached) + a type embedding τ prepended as one extra memory token.
- **Queries:** N=32 learned embeddings (+ τ added), 6-layer Transformer decoder, d=512, cross-attends to H. Aux losses after every layer (DETR deep supervision).
- **Per-slot heads:**
  - existence: sigmoid
  - entity kind + shape: softmax heads
  - **label embedding**: linear → 1024-d, trained to match the frozen Qwen3 embedding of the gold label (cosine). Cheap, used in the matching cost.
  - **label text**: a small shared label decoder (2 layers, Qwen vocab, ≤16 tokens) prefixed with the slot vector and cross-attending to H, so it can copy words from the description. Run only on matched slots during training.
- **Pair head:** MLP([q_i; q_j; q_i⊙q_j]) → relation kind (K+1, incl. "none"), ordered pairs so direction is explicit. Edge labels reuse the label decoder on the pair vector (flowchart only; most edges have no label → "none" token).
- **Graph type head** (pooled H → diagram type, direction). Baseline type accuracy is already 99.8%, so this is easy.

## 6. Graph-to-Mermaid renderer

- **Input:** G serialized as one token sequence, entities in a canonical order (BFS from roots, ties by label), e.g.
  `<type=flowchart> <dir=TD> <n0> <shape=rect> Service A <n1> … <e> <n0> <arrow> <n3> <lbl> Yes …`
- **Graph encoder:** 2–3 Transformer layers over that sequence with slot-ID embeddings, then the **existing baseline decoder** (6 layers, Qwen vocab) cross-attends to it. Reuses `modeling/decoder.py`, generation, and KV cache as-is.
- **Target code:** reference code with node IDs **canonicalized** (`n0, n1, …` by first appearance), since the graph doesn't carry the original IDs. Metrics compare against the canonicalized reference for every model, baseline included.
- **Exposure bias:** train on gold graphs with noise (drop/add 10% nodes or edges, swap shapes, perturb labels), then fine-tune on the predictor's own graphs.

## 7. Training

- **Matching** (per example, `scipy.optimize.linear_sum_assignment`):
  `C(i, σ(i)) = −λ_ex·p_exist − λ_kind·p(kind) + λ_lbl·(1 − cos(label_emb, gold_emb))`
- **Losses on matched slots:** existence BCE (no-object weight 0.1), kind/shape CE, label cosine + label-token CE, relation CE over all ordered pairs of matched slots (unmatched pairs → "none", down-weighted), code CE in the renderer.
- **Gradient flow:** G is discrete, so `L = L_ent + λ_rel·L_rel + λ_code·L_code` is a **sum of separately-trained parts**, not end-to-end. The paper text should say so (or we add a soft-graph variant as an ablation).
- **Schedule:** (1) predictor on gold graphs; (2) renderer on noisy gold graphs; (3) renderer fine-tuned on predicted graphs. Same accelerate loop, encoder cache, W&B, and checkpointing as the baseline.

## 8. Evaluation (makes the "diagnose independently" claim concrete)

| Setup | Structure from | Renderer | Measures |
|---|---|---|---|
| Baseline | — | baseline decoder | reference point |
| A. Oracle structure | gold G | learned | renderer alone |
| B. Oracle renderer | predicted G | rule-based | predictor alone |
| C. Full model | predicted G | learned | end-to-end |

- **New graph metrics** (Hungarian-matched, ID-invariant): node F1 (label exact + fuzzy chrF), shape accuracy, edge F1 (direction + kind), edge-label accuracy, exact-graph match, and **tree-edit accuracy for mindmaps**.
- Graph metrics are also computed on **baseline outputs** (via `extract.py`), so baseline vs. structured is a fair structural comparison.
- Plus all existing metrics: validity, type accuracy, BLEU/chrF, LLM judge.
- Ablations: renderer with text access; no type conditioning; N ∈ {16, 32, 64}.

## 9. Proposed PRs (each with its own plan PR first)

1. **Graph tooling:** schema, `extract.mjs`, rule-based renderer, round-trip report, graph metrics, graph metrics on baseline outputs.
2. **Structural predictor:** queries + heads + Hungarian loss; evaluated as setup B.
3. **Renderer:** graph encoder + baseline decoder on gold graphs; evaluated as setup A.
4. **Full pipeline:** predicted-graph fine-tuning, `evaluate.py` support for setups A–C, W&B summary.
5. **More types:** sequence (message order as an attr), class, ER (cardinality attrs), Gantt (dates/deps as attrs).

## 10. Open questions

- **Q1. Mindmap data (135 rows).** Options: train jointly with flowcharts and report mindmap as a transfer result; generate synthetic mindmaps (render random trees + LLM-written descriptions); or find another dataset. Recommendation: joint training + a few hundred synthetic examples.
- **Q2. Bottleneck strictness.** Should the renderer also see the text? Strict (graph only) is cleaner for the paper; text access will likely score higher. Recommendation: strict as the main model, text access as an ablation.
- **Q3. Is the learned renderer worth it?** For flowcharts and mindmaps the rule-based renderer is likely ~100% valid. The learned renderer matters more for later types and for style. Expect setup B to beat C on these two types; decide how to frame that.
- **Q4. Canonicalized IDs** change chrF/BLEU for everyone. OK to report metrics on canonicalized references (raw-reference numbers in the appendix)?
