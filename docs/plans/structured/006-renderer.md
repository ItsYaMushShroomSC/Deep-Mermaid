# Structured PR 6: Part 2, the renderer

Branch: `structured/06-renderer` · Depends on: PR 5 (merged), dataset v10 · Architecture: [00-architecture.md](00-architecture.md) §6, §7 · Previous: [005-part1-predictor.md](005-part1-predictor.md)

## Goal
Train **Part 2**: typed graph → Mermaid code. It is the second half of the structure-aware model. Part 1 (PR 5) writes the graph, and PR 7 joins the two.

After this PR:
- `scripts/train.py --config configs/part2.yaml` trains the renderer with the same loop, W&B and checkpoints as the baseline and Part 1
- `scripts/render_graphs.py` turns graphs into code: either the gold graphs of a split, or a `graphs.jsonl` from `predict_graphs.py`. PR 7 and issue #21 read its output.
- `--overfit 32` passes: the model writes 32 diagrams exactly

## What is already on main
- **Input:** the `graph` column, already in canonical order, so entity `i` is `n{i}` (v7+).
- **Target:** the `output_renamed` column: IDs renamed to `n0, n1, …`, styling, notes and comments removed (v7+).
- **Decoder:** `modeling/decoder.py` (6 layers, d=512, KV cache), reused unchanged and trained from scratch.
- **Loop:** model-agnostic since 5b. The renderer adds a `RendererTask` to `training/tasks.py`.
- **Head vocab:** `vocab.yaml` / `head_vocab.py` say which attrs are categorical and which are free text.

## Facts (v10 train split, Qwen tokens)

| Type | Rows | Graph input p50 / p99 / max | Over 512 | Target code p50 / p99 / max | Over 512 |
|---|---|---|---|---|---|
| flowchart | 4,238 | 54 / 125 / 202 | 0 | 57 / 145 / 232 | 0 |
| sequence | 3,086 | 100 / 408 / 511 | 0 | 96 / 397 / 505 | 0 |
| class | 2,307 | 99 / 313 / 355 | 0 | 140 / 474 / 511 | 0 |
| state | 2,056 | 62 / 245 / 343 | 0 | 82 / 316 / 390 | 0 |
| ER | 1,086 | 74 / 278 / 339 | 0 | 100 / 400 / 497 | 0 |
| gantt | 906 | 164 / 378 / 422 | 0 | 143 / 468 / 515 | 2 |
| mindmap | 862 | 99 / 330 / 367 | 0 | 61 / 250 / 325 | 0 |

- "Graph input" is estimated with the serialization below: 1 token per structural marker, labels and free text as Qwen tokens.
- **Sequence graphs are the longest:** each message brings `from`, `to` and `next` relations. A flat list (`<e> <src> <kind> <tgt>`, 4 tokens per relation) put 84 train rows over 512 (sequence max 751). Writing each relation inside its source entity's block (2 tokens) brings train to 0 over 512, and all splits to 6 (sequence, max 536).
- So the graph encoder gets **1,024 positions**: headroom for those 6 rows and for predicted graphs, which can have more entities and relations than gold ones. Nothing is dropped or cut.
- **Target code** fits the baseline's 512 cap except for 2 gantt rows. They are dropped, the same rule as the baseline (`max_tgt_len`).

## Serialization (architecture §6)

```
<bos> <type=flowchart> <g:direction> <TD>
<n0> <kind:node> <shape:rect> Service A <rel:arrow> <n1>
<n1> <kind:node> <shape:diamond> Ready? <rel:arrow> <n3> <lbl> Yes <rel:arrow> <n2>
…
<eos>
```

- **Structural tokens are new tokens**, appended after the Qwen vocab: `<type=…>`, `<n0>`…`<n59>`, `<lbl>` (relation label), one per field name, and one per categorical value from `vocab.yaml` (kinds, shapes, cardinalities, …). About 300 tokens in all.
- **Labels and free-text attrs** (class members, ER attributes, gantt timing, titles) are written in **Qwen tokens** after their field marker, so the decoder can copy them into the code.
- **Order:** graph attrs, then entities in index order. Each entity's block is its kind, attrs and label, then its **outgoing relations** (kind, target slot, attrs, label), sorted by target as `canonicalize` leaves them. The source is the block itself, so it isn't written again.
- **Unknown values** (not in `vocab.yaml`) become that field's `other` token, as in Part 1. Values seen fewer than 5 times in train are already `other` there.
- **Slot-ID embedding:** every token of entity `i`'s block gets slot embedding `i` added, its outgoing relations included. A target token `<n_j>` gets slot embedding `j`, so it links to entity `j`'s block. This is the "slot-ID embedding" of architecture §6.
- `deep_mermaid/graph/serialize.py`: `serialize(graph, hv, tokenizer) -> (ids, slot_ids)`. It works on any `Graph`, gold or predicted, so PR 7 needs nothing new.

## Model

```
graph tokens ─► shared embedding (Qwen vocab + ~300 structural) + position + slot-ID
             ─► graph encoder: 3 Transformer layers, d=512 ─► memory (≤ 1,024 × 512)
             ─► decoder (same as the baseline: 6 layers, d=512, cross-attends to memory) ─► code
```

- **No Qwen model is loaded.** The renderer never sees the description, so it only needs the Qwen tokenizer. No encoder cache either. Training is cheaper than the baseline's.
- **Shared embeddings (architecture §6):** one table for the graph encoder, the decoder input and the tied output layer. The decoder's output is masked to the Qwen part, since the code never contains a structural token.
- **Generation:** the baseline's greedy/sampling loop and KV cache, moved out of `MermaidSeq2Seq.generate` into a shared function that takes `memory`. The baseline's outputs stay identical (its tests stay as they are, plus one that checks the move).
- **Size:** graph encoder ~10M + decoder ~25M + the tied 151k × 512 embedding (~78M), about the baseline's size.
- `deep_mermaid/modeling/part2.py`: `GraphEncoder`, `Part2Renderer` (`forward(batch)` → loss, `generate(...)`).

## Training
- **Gold graphs only (decided in the architecture):** input `graph`, target `output_renamed`. No predicted or noisy graphs.
- **Loss:** token CE on the target, `L_code`, same as the baseline (label smoothing 0).
- **Loop:** `RendererTask` in `tasks.py`. Same schedule defaults as the baseline (10k steps, warmup 1k, lr 3e-4, batch 16). Best checkpoint by val loss. `best/` also holds `graph_vocab.yaml`, as in Part 1.
- **Config:** `configs/part2.yaml`, `model.arch: part2`, and a `part2:` section (encoder layers, max graph length 1,024, vocab path). Revision pinned to v10.

## Check during training (every `gen_eval_every`, 200 val rows, greedy)
- **Code metrics:** validity, exact match, BLEU/chrF against `output_renamed` (`compute_metrics`, as the baseline).
- **Faithfulness (new):** extract the graph from the generated code and compare it with the input graph (`graphs_equal`). This is the number that tells us the renderer draws exactly what the graph says.
- **Rule-based reference:** the same metrics for `render(graph)` on the same 200 rows, computed once. It answers architecture Q3 early: if the rule-based renderer already matches the targets, the learned one must at least reach it.
- All per diagram type.

## Steps (one code PR, ~800 lines)
1. **Serialization:** `graph/serialize.py` and the structural tokens built from `vocab.yaml`.
   - Tests: round trip of the token layout on one graph per type; predicted-style graphs (unknown values, 60 entities) still serialize; lengths match the table above.
2. **Data:** `data/graph_inputs.py`: dataset (`graph` → input ids + slot ids, `output_renamed` → target) and collate.
3. **Model:** `modeling/part2.py`, plus the shared generation function.
   - Tests: shapes; masks; loss falls on a 4-row CPU overfit; baseline generation unchanged.
4. **Task + config:** `RendererTask`, `configs/part2.yaml`, `Part2Config`, `model.arch: part2`.
5. **Graph check** as above, in `training/part2_eval.py`.
6. **`scripts/render_graphs.py`:** checkpoint + (split, or `graphs.jsonl`) → `renders.jsonl` (`id`, `diagram_type`, `code`).
7. **Runs:** `--overfit 32` must reach loss < 0.05, exact match ≥ 95% and validity 100% (the baseline's bar). Then a full run on v10.

## Out of scope
- Part 1 → Part 2 inference, `evaluate.py` support, comparison with the baseline (PR 7)
- Stage-isolation setups and graph metrics (issue #21). `render_graphs.py` on gold graphs already gives "gold graph + learned renderer".
- Renderer with description access (issue #20)
- Training on predicted or noisy graphs (rejected in the architecture, "faithful renderer")

## Decisions (2026-11-28, all with the recommended option)
1. **Structural markers are new tokens** built from `vocab.yaml`, not plain Qwen text (`shape=rect`). Plain text would pass unseen values through but make inputs ~2–3× longer (sequence p99 over 1,500).
2. **Relations go inside their source entity's block, and the graph input cap is 1,024 positions** (updated 2026-11-28). With a flat relation list, 512 positions would drop 84 train rows (80 sequence), and from Part 1 and the baseline too, since all three use the same rows. The grouped layout leaves 6 rows over 512 in all splits, and 1,024 keeps those as well. Long rows are not filtered out: they are the largest sequence diagrams, and dropping them would make the task look easier.
3. **Greedy decoding by default**: the renderer transcribes a graph, it doesn't write freely. The baseline samples at temperature 1.0; PR 7 reports both models at the same settings.
4. **One code PR** (~800 lines, within our usual size).
5. **Rule-based reference in the training check**: cheap, and it gives the bar for architecture Q3 before PR 7.
