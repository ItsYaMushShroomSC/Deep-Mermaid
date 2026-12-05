# Structured PR 8: ablations

Branch: `structured/08-ablations` · Depends on: PR 7 (full pipeline + eval, merged in #51) · Architecture: [00-architecture.md](00-architecture.md) §6, §8 · Previous: [007-pipeline-eval.md](007-pipeline-eval.md)

## Goal
Run three ablations on the full structure-aware model, each answering one question:

| # | Ablation | Question |
|---|---|---|
| A1 | **Description access**: the renderer cross-attends to the Qwen description states *and* the graph | Does giving back the original context (lost in the graph bottleneck) help? |
| A2 | **Rule-based renderer**: predicted graph → `graph/render.py` → code, with no Part 2 | How much does a learned Part 2 add over a deterministic renderer? |
| A3 | **No edges**: Part 1 predicts entities only; the renderer gets entities + description | Does modeling connectivity explicitly improve generation? |

All of them use the same data (v10), test split, metrics, blind v2 judge and `compare_runs.py` table as PR 7.

## Design principle: flags, not forks
Each ablation is **one config flag or one CLI flag** on the code that already exists. There are no copied model files. So:
- the default config reproduces the main model exactly (tests check this)
- each ablation is one YAML file under `configs/ablations/`, and its run name says what it changes
- one eval command per run, all scored by the same `score_records`

| Flag | Where | Default | Used by |
|---|---|---|---|
| `part2.use_description: bool` | Part 2 model + data | `false` | A1, A3 |
| `part2.drop_relations: bool` | Part 2 data (serialize) | `false` | A3 |
| `part1.predict_relations: bool` | Part 1 loss + decoding | `true` | A3 |
| `--renderer {learned,rule}` | `evaluate.py` / pipeline | `learned` | A2 |

## Experiment matrix

| Run | Part 1 | Part 2 | New training |
|---|---|---|---|
| **M** (main, from PR 7) | standard | strict renderer (graph only) | none |
| **A1** | standard (reuse M's) | graph + description | Part 2 |
| **A2** | standard (reuse M's) | `render.py` | none |
| **A3** | entities only | entities + description | Part 1 and Part 2 |

Comparisons: **A1 vs M** (context), **A2 vs M** (learned renderer), **A3 vs A1** (connectivity: both see the description, only A3 lacks edges).

## A1: renderer with description access (issue #20)

### Model
- Load the frozen Qwen3-Embedding encoder (as the baseline does) and reuse the **encoder cache** (`training/encoder_cache.py`), so training cost barely changes.
- A **bridge** `Linear(1024 → d_model)` maps description states to the decoder's width.
- **Memory = concat([graph states ; description states])**, with a learned 2-way **segment embedding** (graph / description) added to each part. The mask is concatenated the same way.
  - The decoder, `precompute_memory_kv` and the KV-cache `step` don't change: they already take any `(B, S, D)` memory + mask.
  - Memory length becomes ≤1,024 + 128.
- `use_description=false` builds no bridge and no segment embedding, so old checkpoints load unchanged.

### Data
- The renderer's dataset also returns `src_ids` / the cached description states when the flag is on. Same rows, same `max_graph_len` drops.

### Training
- Trained on **gold graphs** (like M), same steps/schedule as M. See decision 1.

### Extra eval: does it ignore the graph?
- Run A1 with an **empty graph** (type token only) on the test split. If scores barely drop, A1 is just a description → code model and the comparison means little.

## A2: rule-based renderer
- No training. Pipeline option `--renderer rule` replaces Part 2 with `render(graph)` from `graph/render.py` (already used as the reference in the PR 6 training check).
- Also run it on **gold graphs** (`--gold-graphs`): an upper bound that shows how lossy the renderer itself is.
- **Caveat for BLEU / exact match:** `render.py` writes lines in its own fixed order, while references keep the author's order. The learned renderer learns the author's style, so text metrics favor it. Validity, type accuracy, the blind judge and graph metrics (issue #21, if ready) are the fair comparison. The write-up says this.

## A3: no edges

### Part 1
- `predict_relations=false` turns off the relation losses (relation kind, relation attrs, relation labels, `rel_label_loss`). The pair head is not built and decoding writes no relations.
- The matching cost doesn't use relations, so Hungarian matching is unchanged.

### Part 2
- `drop_relations=true`: `serialize` writes entities and graph attrs only. The training input is the gold graph with relations removed; the target code is unchanged (it still has edges).
- `use_description=true`, as in A1. **A strict renderer with no edges can't know where any edge goes**, so it would only measure the obvious. With the description, the question becomes the useful one: is it better to predict edges explicitly, or to let the renderer read them from the text?

### What "edges" means per type
All relations are dropped, including structural ones: flowchart `contains` (subgraph membership), sequence message ↔ participant links, gantt/sequence `next` / `order`, mindmap parent links. See decision 2.

## Evaluation
Same as PR 7 for every run:
- headline: validity, type accuracy, BLEU / chrF / exact match on **renamed** code, overall and per type
- blind v2 judge with **all runs in one batch**, so the judge can't tell runs apart and shared diagrams are judged once
- `compare_runs.py` with M, A1, A2, A3 (+ the A1 empty-graph and A2 gold-graph rows as extra rows)
- per-type tables matter most for A3: we expect edges to matter more for flowchart / state / class than for gantt
- seeds: one seed per run (decision 3)

## Steps (one code PR, ~500 lines with tests; builds on PR 7's `pipeline.py`, `score_records` and `compare_runs.py`)
1. `--renderer rule` and `--gold-graphs` in the pipeline. Test: on gold graphs, the rule renderer's renamed output parses for every type on a fixture.
2. `part2.drop_relations` in serialize + Part 2 data. Test: no `<rel:…>` tokens in the output; entity tokens unchanged.
3. `part2.use_description`: bridge, segment embedding, concatenated memory, cached-state data path. Tests: the default builds the same model (same `state_dict` keys); KV-cache generation equals no-cache generation with the flag on; overfit 32 passes.
4. `part1.predict_relations`. Tests: the loss has no relation terms; decoding writes no relations; the default is unchanged.
5. `configs/ablations/{a1_desc,a3_part1_noedge,a3_part2_noedge}.yaml`.
6. Runs: train A1 Part 2, A3 Part 1, A3 Part 2 on v10 (3 GPU runs, each like the PR 5/6 full runs); eval all; one blind-judge batch; commit `results/ablations/test/comparison.md`.

## Out of scope
- No-type-conditioning and N ∈ {48, 60, 80} ablations (architecture §8).
- Training Part 2 on Part 1's predicted graphs.
- Changes to the baseline.

## Decisions (to settle in review)
1. **A1/A3 renderer training input: gold graphs (recommended)** vs. Part 1's predicted graphs on train. Gold matches M, so A1 vs M changes one thing. Risk: on clean gold graphs the renderer may learn to ignore the description, which understates A1's gain. The empty-graph check catches the opposite failure; a predicted-graph variant can follow if A1 shows a small gain.
2. **A3 drops all relations (recommended)** vs. keeping structural ones (`contains`, `next`, `order`, message links). Dropping all is the clean "no connectivity" test. Keeping structural ones answers a narrower question ("do *semantic* edges help?") and needs a per-type list.
3. **One seed per run (recommended)** vs. 3 seeds. 3 seeds triples the 3 training runs. With one seed, call differences under ~1 BLEU / ~2 pts validity "no clear effect".
4. **Memory as concat + segment embedding (recommended)** vs. a second cross-attention block per decoder layer. Concat needs no decoder or KV-cache changes; a second block is closer to "two sources" but touches the cached decoding code.
