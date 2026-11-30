# Structured PR 7: full pipeline and evaluation

Branch: `structured/07-pipeline-eval` · Depends on: PR 5 and PR 6 (merged), PR 5e (open), dataset v10 · Architecture: [00-architecture.md](00-architecture.md) §6, §8 · Previous: [006-renderer.md](006-renderer.md)

## Goal
Join **Part 1** (description → graph) and **Part 2** (graph → code) into the full structure-aware model, and compare it with the baseline on the test split. This is the first evaluation in architecture §8.

After this PR:
- `scripts/evaluate.py --part1 <ckpt> --part2 <ckpt>` evaluates the full model the way `--ckpt` evaluates the baseline. It uses the same output folder layout, `predictions.jsonl`, `metrics.json`, judge and W&B summary.
- Every model's BLEU / chrF / exact match is computed on **renamed code** (architecture §6, Q4). The baseline is included, and raw-code numbers move to the appendix.
- `scripts/compare_runs.py` turns two `metrics.json` files into one comparison table, overall and per type.
- The first full model vs. baseline numbers on v10 test.

## What is already on main
- **Part 1 decoding:** `modeling/part1_decode.py` (`predict`, `source_batch`) and `scripts/predict_graphs.py`. These write `graphs.jsonl`: id, gold type, predicted type, graph (canonical order). `--gold-type` conditions on the gold type.
- **Part 2 rendering:** `scripts/render_graphs.py --graphs <graphs.jsonl>` already renders predicted graphs. Graphs that can't be serialized become empty code. Graphs over `part2.max_graph_len` (1,024) are cut and counted. `serialize` works on any `Graph`.
- **Renaming:** `canonicalize_ids(codes)` in `graph/canonical.py` strips styling, notes and comments, and renames IDs to `n0, n1, …`. It checks every result by re-extracting it. When the check fails, it returns the original code with `ok=False`.
- **Renamed references:** the dataset already has `code_renamed` (from `output_renamed`, v7+).
- **Evaluation:** `deep_mermaid/evaluation.py`.
  - `evaluate(model, cfg, dataset, …)` generates, then scores with `compute_metrics` (validity, type accuracy, BLEU / chrF / exact match), then judges.
  - It scores against the **raw** `code` and assumes one model with `model.generate`.
- **Judges:**
  - v1, `eval/judge.py`: sees the reference. This is what `evaluate()` calls now.
  - v2, `eval/blind_judge.py` + `scripts/blind_judge.py`: the judge we already use. Its earlier baseline results are in `results/judge-v2/`.
    - It never sees the reference, and all runs' diagrams go in one shuffled batch, so it can't tell which run wrote a diagram.
    - It scores `prompt_adherence`, `readability` and `logical_coherence`.
    - It is **not committed yet** (not on main or any branch).

## What is missing
1. **The pipeline object.** `predict_graphs.py` and `render_graphs.py` are two scripts linked by a file. `evaluate()` needs one thing that turns descriptions into code in memory.
2. **Renamed-code metrics.** Nothing renames predictions before scoring. The baseline writes its own IDs (`A`, `B`, …), so its exact match against `code_renamed` would be near 0 for reasons that have nothing to do with quality.
3. **A comparison.** Each `metrics.json` stands alone. No table puts both models side by side.

## Facts (test split)
Per-type test rows, from the frozen `split` column (cached v4 revision; v5–v10 dropped ~60 rows, almost all train):

| Type | Test rows |
|---|---|
| flowchart | 530 |
| sequence | 387 |
| class | 289 |
| state | 258 |
| ER | 137 |
| mindmap | 111 |
| gantt | 40 |
| **all** | **~1,750** |

- **Gantt is the smallest type** (40 rows): per-type numbers there are noisy. The architecture's small-sample caveat (§2) applies to gantt now, not mindmap.
- **Renaming coverage:** on v4 references, `canonicalize_ids` succeeds on 100% of flowchart, state and mindmap. On predictions it can only rename code that parses. Unparseable outputs are scored as written (architecture §6). `metrics.json` will report the rename rate per model and per type, so readers can see how many rows were scored raw.

## Design

### 1. Pipeline (`deep_mermaid/pipeline.py`)
```
descriptions ─► Part 1 (predict, threshold from its checkpoint) ─► Graph per row
             ─► Part 2 (serialize → cut at 1,024 → render_texts) ─► code per row
```
- `StructuredPipeline.load(part1_ckpt, part2_ckpt, device)` loads both `best/` folders. It checks that their `graph_vocab.yaml` files match, since the renderer must read the graphs Part 1 writes. A mismatch is an error.
- `generate(dataset, gen_cfg, batch_size) -> list[record]`: one record per row, in the same shape `generate_predictions` gives the baseline (`id, sample, text, ref, pred, diagram_type, source`), plus:
  - `graph`: the predicted graph (JSON), for issue #21
  - `graph_type`: Part 1's predicted type
  - `graph_status`: `ok`, `cut` or `unserializable`
- The serialize-and-cut code and the Part 1 batching move out of `render_graphs.py` and `predict_graphs.py` into shared functions. The two scripts keep their CLI and outputs, and call the shared code.
- **Part 1 runs on the predicted type** by default, which is the honest end-to-end setting. `--gold-type` is passed through for debugging only.

### 2. `evaluate()` split in two
- `evaluate()` keeps its signature for the baseline. Its scoring half becomes `score_records(records, dataset, cfg, …)`.
- `score_records` takes records from either the baseline or the pipeline. It then runs validity, the metrics below, the judge and the file writes, all exactly as now.
- The full model has no single loss or perplexity (Part 1 and Part 2 have separate losses). `metrics.json` leaves `loss` / `ppl` out for it, and keeps each part's best val loss under `checkpoint`.

### 3. Renamed-code metrics
- Every prediction, from either model, goes through `canonicalize_ids`, and the result is scored against `code_renamed`:
  - **headline block** (`metrics`): BLEU / chrF / exact match on renamed code. Validity and type accuracy are computed on the **raw** prediction, which renaming doesn't change.
  - **appendix block** (`metrics_raw`): today's numbers, raw prediction vs. raw `code`.
  - `rename`: per type, the share of predictions renamed (`ok=True`), and the share that were scored raw because they don't parse.
- The full model's output already uses `n{i}` IDs. It goes through the same step anyway, so both models are treated identically. Renaming also strips any styling the renderer might write.
- `canonicalize_ids` calls the Node extractor. This adds one validator-style pass, about the cost of the validity check.
- `predictions.jsonl` keeps `pred` (raw) and adds `pred_renamed`, so either version can be rescored later.

### 4. Judge: blind v2 (decided)
- **We keep using the v2 judge**, the one behind `results/judge-v2/`. v1 is not used for these results, and v1 and v2 scores are never mixed.
- Both models' predictions are judged **in one blind batch** (`scripts/blind_judge.py` with both prediction files). Neither model gets an advantage, and diagrams both models share are judged once, through the cache.
- The judge grades **raw** predictions. It reads diagrams, not IDs, so renaming doesn't matter there.
- `readability` matters most here: it penalizes duplicated nodes and edges, which is exactly the Part 1 failure PR 5e targets.
- `evaluate()` runs no judge for this comparison (`--no-judge`). `compare_runs.py` reads the v2 summary from the blind-judge output folder.

### 5. Comparison (`scripts/compare_runs.py`)
- Input: two or more eval folders (each with `metrics.json`), plus the blind v2 judge output for those runs.
- Output: `results/<name>/<split>/comparison.md`, a table per metric, overall and per type, with `n` per type and the rename rate. Raw-code numbers go in their own appendix table.
- For the full model it adds a short **pipeline health** table: graphs cut, graphs unserializable, and predicted-type accuracy (Part 1) vs. code-type accuracy (end to end).

### 6. W&B
- `log_to_wandb` writes the full model's summary to a **new W&B run** (job type `eval-pipeline`). Its config holds both checkpoints' run ids, because the full model has no single training run.
- The baseline keeps writing to its own training run, as now.

## Steps (one code PR, ~700 lines)
1. **Shared Part 1 / Part 2 inference functions,** moved out of the two scripts. Tests: the scripts' outputs stay the same on a tiny fixture.
2. **`pipeline.py`**: `StructuredPipeline` with the vocab check. Tests: a tiny random Part 1 and Part 2 run end to end on 4 rows. A vocab mismatch raises an error. Cut and unserializable graphs are counted, not dropped.
3. **`score_records`** split out of `evaluate()`. Tests: the baseline's `metrics.json` keeps the same values for its raw block.
4. **Renamed metrics** (`metrics`, `metrics_raw`, `rename`). Tests:
   - a baseline-style prediction with its own IDs gets exact match 1 against `code_renamed` when it is the same diagram
   - unparseable predictions are scored as written
5. **`evaluate.py --part1/--part2`** and the W&B eval run.
6. **`scripts/compare_runs.py`.**
7. **Runs on v10 test:**
   - the baseline, re-scored with renamed metrics
   - the full model
   - the blind v2 judge on both models' predictions in one batch
   - `comparison.md` committed under `results/`

## Prerequisites (outside this PR)
- **PR 5e merged and Part 1 retrained on v10.** The first Part 1 run predicts duplicate entities and far too many edges. Full-model numbers from that run would mostly measure that bug. The code in this PR doesn't depend on it, so it can be written in parallel. Only step 7 waits.
- **Trained Part 2 on v10** (the PR 6 full run).
- **Baseline retrained on v10** (architecture §4c). Confirm the run exists and is pinned to `b46b187`, the revision all three configs use.
- **Blind v2 judge committed** (`eval/blind_judge.py`, `scripts/blind_judge.py`, its tests) in its own PR, before step 7.

## Out of scope
- Stage-isolation setups and graph metrics (issue #21). `predictions.jsonl` keeps each predicted graph, so #21 can use it directly.
- Renderer with description access (issue #20)
- Ablations (no type conditioning, N ∈ {48, 60, 80})
- Changes to either model

## Decisions (open, recommended option first)
1. **Decoding settings for the comparison.** The renderer decodes greedily (PR 6, decision 3). The baseline's reported setting is temperature 1.0 (`REPORTED_TAG = t1.0-s0`). PR 6 says both are reported "at the same settings".
   - **(a) Recommended:** headline = both greedy. Also report the baseline at t=1.0 in the appendix, so it stays comparable with earlier numbers. Part 1's graph decoding is deterministic either way.
   - (b) Both at t=1.0: fair, but adds sampling noise to a model built to transcribe.
   - (c) Each at its own default: not like-for-like.
2. **Which judge.** **Decided (2026-11-30): the blind v2 judge**, the one we already used for `results/judge-v2/`, with both models judged in one batch (§4). v1 is not used.
3. **Type conditioning for the headline.**
   - **(a) Recommended:** Part 1's predicted type, the true end-to-end setting.
   - (b) Gold type, which would hide type-head errors that the baseline has to pay for.
4. **Cut and unserializable graphs.**
   - **(a) Recommended:** keep them in the denominator. Cut graphs are rendered from their first 1,024 tokens. Unserializable graphs score as an empty (invalid) diagram. Both counts appear in the pipeline health table.
   - (b) Drop them: this would make the full model look better than it is.
5. **How to run the full model.**
   - **(a) Recommended:** `--part1/--part2` on `evaluate.py`, so both models share one output layout and code path.
   - (b) A separate `evaluate_pipeline.py` script.
6. **One code PR** (~700 lines), as in the architecture table, or split the renamed metrics (steps 3–4) into a PR of their own that could land before 5e.
