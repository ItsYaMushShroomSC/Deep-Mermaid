# Structured PR 5e: supervise the null vertex and null edge classes

Branch: `structured/05e-null-supervision` · Depends on: PR 5 (merged), dataset v10 · Previous: [005-part1-predictor.md](005-part1-predictor.md)

## Goal
The first full Part 1 run predicts **many duplicate vertices** and **far more edges than the gold graphs have**. Part 1 should learn "this slot is empty" and "no edge here" as properly as it learns the real classes.

After this PR:
- The null vertex class (`exist = 0`) and the null edge class (`none`) have honest weights.
- The edge head is also supervised on the pairs that produce duplicate edges at test time.
- The Part 1 check reports duplicates and predicted / gold counts, so we can see the fix working.
- `--overfit 32` still passes, and a retrain on v10 has lower duplicate and extra-edge rates than the first run.

## What the code does now
**Vertex null** ([part1_loss.py](../../../deep_mermaid/training/part1_loss.py), `slot_losses`):
- All 60 slots get an existence loss: matched slots target 1, the rest target 0.
- Unmatched slots are weighted by `no_object_weight = 0.1`.

**Edge null** ([part1_loss.py](../../../deep_mermaid/training/part1_loss.py), `relation_losses`):
- The pair head sees every ordered pair of **matched** slots; a pair with no gold relation targets `none`.
- `none` pairs are weighted by `none_weight = 0.2`.
- **Pairs with an unmatched slot get no loss.** The comment says "at test those slots are dropped first", but that only holds when the exist head is right.

**Decoding** ([part1_decode.py](../../../deep_mermaid/modeling/part1_decode.py)):
- Keeps slots with `p_exist > 0.5`.
- Takes the argmax over `none` + relation kinds for every ordered pair of kept slots.
- Repairs nothing.

## Facts (v10, all 18,035 rows)

| Type | Entities mean / p99 / max | Relations mean | Edges / n² pairs | Unmatched slots (of 60) |
|---|---|---|---|---|
| class | 4.8 / 12 / 14 | 3.9 | 15.1% | 55.2 |
| ER | 4.7 / 11 / 13 | 3.9 | 14.7% | 55.3 |
| flowchart | 6.0 / 13 / 22 | 5.5 | 13.9% | 54.0 |
| gantt | 10.5 / 26 / 29 | 15.8 | 12.3% | 49.5 |
| mindmap | 16.5 / 45 / 48 | 15.5 | 4.4% | 43.5 |
| sequence | 12.2 / 36 / 46 | 26.9 | 14.4% | 47.8 |
| state | 8.5 / 27 / 35 | 10.4 | 11.2% | 51.5 |
| **all** | **8.3 / 33 / 48** | **11.6** | **11.7%** | **51.7** |

What the current weights do to the effective class balance:

| | True share of the positive class | Share of the loss weight it gets now |
|---|---|---|
| Slot exists (8.3 of 60 slots) | 14% | **62%** (8.3 × 1 vs 51.7 × 0.1) |
| Pair has an edge (11.6 of ~99 pairs) | 12% | **40%** (11.6 × 1 vs 87.6 × 0.2) |

- Both heads are therefore pushed to say "yes" about 4–5× more often than the data supports.
- That matches the two symptoms: extra slots survive the 0.5 threshold (duplicates), and pairs tip toward an edge.
- The unsupervised pairs make it worse. A duplicate slot sits near its twin's vector, and the pair head never learned anything about it, so it can copy the twin's edges. Every duplicate can bring a whole set of extra edges.

## Changes

### 1. Honest null weights
- Default `no_object_weight` and `none_weight` to **1.0**, so the loss sees the true class balance. Both stay configurable.
- Alternative: focal loss (γ = 2) on both heads, so the many easy nulls don't swamp the rare real classes. Off by default, behind `part1.focal_gamma`.

### 2. Supervise `none` on pairs with unmatched slots (hard negatives)
- For each graph and each layer, take the **K unmatched slots with the highest `p_exist`** (default `part1.neg_slots = 10`). These are the slots most likely to survive decoding as duplicates.
- The pair loss then runs over every ordered pair of (matched ∪ hard-negative) slots. Any pair that involves a hard-negative slot targets `none`.
- Cost: about (8.3 + 10)² ≈ 335 pairs per graph instead of ≈ 99. All 60² = 3,600 pairs would be 36× more, which is too much across 6 layers with the auxiliary losses.
- The relation attrs and relation label losses are unchanged: they still run only on gold relations.

### 3. Report what we are fixing
Add these to `graph_metrics`, overall and per type, and print them in the Part 1 check table:
- **`dup_rate`**: the share of predicted entities with the same (kind, label) as an earlier predicted entity in the same graph.
- **`ent_ratio`** and **`rel_ratio`**: predicted / gold counts, where 1.0 is right.
- **`self_loops`**: predicted `i → i` relations per graph, next to the gold rate.

### 4. Measure first, then retrain
- **Step 0:** run the new metrics on the first run's checkpoint, on the val split, so we have before numbers and the diagnosis is confirmed.
  - Counts to check: duplicates, extra edges, and how many of the extra edges touch a duplicate slot.
- Then retrain on v10 with the new defaults and compare.

## Steps (one code PR, ~250 lines)
1. `part1_eval.py`: `dup_rate`, `ent_ratio`, `rel_ratio`, `self_loops` in `graph_metrics` and the table; tests.
2. Step 0: before numbers on the first run's checkpoint (val), posted as a PR comment.
3. `part1_loss.py`: hard-negative slots in `relation_losses`; tests on a hand-built batch:
   - an unmatched slot with high `p_exist` gets `none` pairs
   - one with low `p_exist` gets none
   - gold relations keep their targets
4. `config.py`, `configs/part1.yaml`: `no_object_weight: 1.0`, `none_weight: 1.0`, `neg_slots: 10`, `focal_gamma: 0` (off).
5. `--overfit 32` still passes (graph exact ≥ 95%).
6. Retrain on v10 (GPU) and post before / after numbers.

## Out of scope
- **Deduplicating at decode time**, for example merging slots with the same kind and label. It would hide the problem, and the decoding plan says nothing is repaired. It can come later if the retrain isn't enough.
- **Adjusting the `none` logit at decode time**, the no-retrain trick. With honest weights it isn't needed.
- **Changing the matching cost.** Duplicates come from the exist loss, not from the matcher.

## Decisions (recommended option first)
1. **Null weights**:
   - **A (recommended):** 1.0 for both, with focal loss available but off.
   - B: tune both on val.
   - C: focal loss on.
2. **Which unmatched pairs to supervise**:
   - **A (recommended):** top-K hard negatives by `p_exist`, K = 10.
   - B: all 60² pairs.
   - C: random unmatched slots.
3. **Before numbers**:
   - **A (recommended):** measure the first run's checkpoint before changing the loss.
   - B: skip and go straight to the retrain.
4. **Decode-time dedupe**:
   - **A (recommended):** out of scope, report `dup_rate` only.
   - B: add it now behind a flag.
