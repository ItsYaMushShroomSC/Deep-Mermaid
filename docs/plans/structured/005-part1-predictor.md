# Structured PR 5: Part 1, the structural predictor

Branch: `structured/05-part1-predictor` · Depends on: PR 4a (v7, merged) · Architecture: [00-architecture.md](00-architecture.md) §5, §7 · Previous: [004b-data-checks.md](004b-data-checks.md)

## Goal
Train **Part 1**: description → typed graph. It is the first half of the structure-aware model. PR 6 (the renderer) turns the graph into code, and PR 7 joins the two.

After this PR:
- `scripts/train.py --config configs/part1.yaml` trains Part 1 with the same loop, encoder cache, W&B and checkpoints as the baseline
- `scripts/predict_graphs.py` writes the predicted graph for every row of a split as JSONL. PR 7 and issue #21 read this file.
- `--overfit 32` passes: the model learns 32 graphs exactly

## Why this can start before 4b/4c land
- Part 1 only needs the **`graph` column format**, the caps and the frozen split. All three are fixed since v7.
- 4b (v8) and 4c (v9) **fix or drop rows**. They don't change the format.
- So: build and debug on **v7**, and do the **final training run on v9**. The dataset revision is one line in `configs/part1.yaml`.
- One link to 4b: it keeps **one relation per ordered pair** (decision 1 there). The pair head below depends on that. On v7 train, 0 graphs break it, and the loader checks it.

## Facts (v7 train split, 14,556 rows)

| Type | Rows | Entities p50 / p99 / max | Relations p50 / max | Relation labels per graph | Pairs with a relation |
|---|---|---|---|---|---|
| flowchart | 4,240 | 6 / 13 / 22 | 5 / 21 | 0.3 | 16% |
| sequence | 3,087 | 10 / 36 / 44 | 21 / 130 | 0 | 21% |
| class | 2,312 | 4 / 12 / 14 | 3 / 17 | 2.9 | 18% |
| state | 2,058 | 7 / 28 / 35 | 7 / 63 | 6.1 | 15% |
| ER | 1,089 | 4 / 10 / 13 | 3 / 13 | 3.2 | 18% |
| gantt | 906 | 10 / 26 / 29 | 11 / 67 | 0 | 16% |
| mindmap | 864 | 14 / 45 / 48 | 13 / 47 | 0 | 7% |

- "Pairs with a relation" counts all ordered pairs of gold entities, self-pairs included. About 1 pair in 6 has a relation, so the `none` class needs only a mild down-weight.
- Every entity has a label, except state start/end and choice/fork/join (28% of state entities). Those get no label loss.
- `vocab.yaml` was built on an older revision (`3de5c9c`), not v7. It is rebuilt in this PR (step 1).
- Head sizes (union over types, from `vocab.yaml`): 16 entity kinds and 19 relation kinds (with `other`), plus `none`, and a few small attribute heads (largest: sequence `block_type`, 10 values).

## Model (architecture §5, with the details settled here)

```
H (cached Qwen states, S ≤ 128 × 1024) ─► bridge Linear+LN ─► 512-d memory, with τ prepended
                                                    │
 61 queries (60 entity slots + 1 graph slot) + τ ─► 6-layer decoder, d=512 ─► q_0 … q_59, q_g
   per slot:   exist (sigmoid) · kind · categorical attrs · label embedding (→ 1024-d) · has label
   per pair:   MLP([q_i; q_j; q_i⊙q_j]) ─► relation kind (incl. none) · relation attrs · has label
   graph slot: categorical graph attrs (direction, dateFormat, autonumber)
   type head:  last-token state of H ─► diagram type
   label decoder (2 layers, Qwen vocab, cross-attends to memory), prefixed with [vector; field]:
     entity label · relation label · free-text attr (members, attributes, timing) · graph text (title, excludes)
```

- **Masks by type:** kind and attribute heads are masked to the values valid for the diagram type. That is the gold type in training and the type head's prediction at test.
- **Pooling for the type head:** Qwen attention is causal, so only the last token has read the whole description. This is also how Qwen3-Embedding pools.
- **Label decoder:** one shared decoder for all text. Its input starts with the slot (or pair) vector and a learned **field embedding** that says what to write (label, members, timing…). Its output layer is tied to its input embedding, as in the baseline. It copies words through cross-attention only (no pointer mechanism).
- **Gold label embeddings** for the matching cost: each gold label through the frozen Qwen3-Embedding (no instruct prefix, last-token pooled, L2-normalized). Computed once and cached on disk next to the encoder cache.
- **Size:** about 25M parameters plus the label decoder's 151k × 512 tied embedding (~78M).

## Training (architecture §7)

- **Matching** (per example, `scipy.optimize.linear_sum_assignment`):
  `C(i, j) = −λ_ex·p_exist(i) − λ_kind·p(kind_j | i) + λ_lbl·(1 − cos(label_emb_i, gold_emb_j))`, with the label term left out for entities without a label.
- **Losses:**

  | Loss | On | Default weight |
  |---|---|---|
  | existence BCE | all 60 slots; unmatched slots are "no object" | 1, no-object 0.1 |
  | kind CE, categorical attr CE | matched slots | 1 |
  | label cosine | matched slots with a label | 1 |
  | has label (BCE) | matched slots, gold relations | 1 |
  | label/free-text token CE | matched slots, gold relations with a label, graph text | 1 |
  | relation kind CE | all ordered pairs of **matched** slots, diagonal included; no relation → `none` | 1, `none` 0.2 |
  | relation attr CE | gold relations | 1 |
  | graph attr CE, type CE | graph slot, type head | 1 |

  Pairs that involve an unmatched slot get no relation loss: at test those slots are dropped before the pair head is read.
- **Deep supervision:** matching and the slot losses after each of the 6 layers, as in DETR. The pair head also runs per layer (at most 48² matched pairs, so it's cheap). The label decoder runs on the **last layer only**, since it is the expensive part.
- **Loop:** the existing `training/loop.py`, made model-agnostic (step 4). Best checkpoint by val loss, as in the baseline. Same schedule defaults (10k steps, warmup 1k, lr 3e-4), all in the config.

## Decoding (predicted graph)
1. Keep slots with `p_exist > 0.5` (configurable).
2. Kind and attributes: argmax inside the type mask.
3. Relations: argmax of the pair head over kept slots. `none` means no relation.
4. Text: greedy label decoder for each kept slot and relation whose **has-label** head says yes, and each free-text field the kind carries.
   - The has-label heads were added in 5b: without them, decoding can't tell a labelled transition from a bare one, or a state from a start/end marker.
5. Build a `Graph` and put it in canonical order (`canonicalize`).

No other repairs, for example a message with two senders. They pass through to the renderer and are **counted** in the eval report, so we can see how often they happen.

## Steps

### PR 5a: data, model, matching, losses (~800 lines)
1. **Vocab:** rebuild `vocab.yaml` on v7 with `scripts/build_graph_vocab.py`. New `deep_mermaid/graph/head_vocab.py`: the union index for each head, plus a mask per diagram type, built from `vocab.yaml`.
2. **Graph targets:** `deep_mermaid/data/graph_targets.py` turns `Example["graph"]` into tensors: kind and attr ids, label token ids (capped at 16, free text at 64; v6+ rows always fit), and the relation list. It checks one relation per ordered pair and fails loudly otherwise. Collate pads them.
3. **Model:** `deep_mermaid/modeling/part1.py` (queries, decoder, heads) and `deep_mermaid/modeling/label_decoder.py`. Matching and losses in `deep_mermaid/training/part1_loss.py`.
   - **Tests:** shapes and masks; matching recovers a known permutation; loss is 0 for a perfect prediction; a 4-graph overfit in CPU tests.

### PR 5b: training, decoding, prediction script (~600 lines)
4. **Loop:** `training/loop.py` calls `model(batch)` and logs whatever loss parts the model returns. The generation check becomes a hook that each model supplies. The baseline behaves exactly as before, and its tests stay as they are.
5. **Config:** `configs/part1.yaml`, with a new `part1:` section (queries, layers, loss and matching weights, existence threshold) and `model.arch: baseline | part1`. Revision pinned to v7, bumped to v9 when it lands.
6. **Decoding** as above, in `deep_mermaid/modeling/part1_decode.py`.
7. **Graph check during training** (every `gen_eval_every`, on 200 val rows): graph exact match (`graphs_equal`), entity F1 (kind + label), relation F1, type accuracy, per type. For monitoring only. The full graph metrics belong to issue #21.
8. **Checkpoint:** `best/` also holds `graph_vocab.yaml` (architecture §3).
9. **`scripts/predict_graphs.py`:** checkpoint + split → `graphs.jsonl` (`id`, `diagram_type`, `graph`, existence probabilities).
10. **Runs:** `--overfit 32` must reach ≥ 95% graph exact match. Then a full run on v7 to check the setup, and the real run on v9.

**Size:** ~1,400 lines in all, about the architecture's estimate.

## Out of scope
- The renderer (PR 6), and the full pipeline and its evaluation (PR 7)
- Graph metrics on both models and the stage-isolation setups (issue #21)
- Balanced sampling across types (only if rare types lag, architecture §4c)
- Repairing invalid predicted graphs

## Decisions (2026-11-28)
1. **Two code PRs, 5a and 5b.** 1,400 lines is above our usual ~1,000–1,200, and 5a can be reviewed and tested on its own.
2. **A graph slot** (one extra query) for graph-level attrs and text such as gantt titles. Pooled H, the alternative, has no vector for the label decoder to start from.
3. **The training loop becomes model-agnostic**, instead of being copied for Part 1. Fixes then reach both models, and Part 2 (PR 6) will need the same.
4. **The label decoder runs on the last layer only**, while the other losses run on every layer. This saves compute. We can revisit if labels lag.
5. **`best/` is picked by val loss**, as in the baseline, not by graph exact match. Val loss is cheap and is computed every 500 steps on all of val.
