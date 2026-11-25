# Plan for PR 1: Full dataset

Refines [00-architecture.md §4c](00-architecture.md). Steps 1–2 (freeze the split, drop off-type rows) and step 5 (build, verify, upload) are unchanged. **Step 3 (sources) is replaced**, a **prompt-normalization pass is added**, and **step 4 (synthetic mindmaps) is dropped**: no synthetic data for any type.

## 1. Goal

- Every non-flowchart type gets **≥ 1,000 rows** (gantt may land slightly under, which we accept), and no type goes **over 5,000** (flowchart has 5,300).
- Every row passes the Mermaid 12.3 validator.
- Added prompts read like ours: similar length and wording, no template phrasing.
- ~~Val/test stay exactly as they are today. Added rows go to **train only**.~~ **Changed after the build (v4):** a leakage check found that 76–100% of today's val/test rows per type have a near-duplicate prompt in train. The split is now **group-aware** over all rows (§3.10), and v2's assignment is kept as `split_v2`.

## 2. Sources

We only add the **6 non-flowchart types** (sequence, class, state, ER, gantt, mindmap). Flowchart rows in the new sources are skipped, and so are types outside our 7 (pie, timeline, journey, architecture, …).

| Source | License | Useful rows (our types, before cleaning) | Notes |
|---|---|---|---|
| [`ali-thowfeek/text-to-mermaid`](https://huggingface.co/datasets/ali-thowfeek/text-to-mermaid) | CC0 | seq 788, state 626, class 555, ER 317, gantt 174, mindmap 174 | **No type column**, so we label it (§3.3). Short prompts (p50 ~16 words). |
| [`Lucasgitguy-co/mermaid-text-en-nl`](https://huggingface.co/datasets/Lucasgitguy-co/mermaid-text-en-nl) | Apache-2.0 (+ MIT upstream) | English only: mindmap 880, seq 708, class 425, state 378, ER 312, gantt 261 | ~15% of rows are **Dutch → dropped**. Short prompts (p50 6–14 words). |
| [`CoreFidelity/Mermaid_500k_1KSample`](https://huggingface.co/datasets/CoreFidelity/Mermaid_500k_1KSample) | Custom, **non-commercial research OK** | seq 167, class 167, state 166, ER 167 | **Gated**: each user accepts the terms on HF once. We must keep their LICENSE and credit them. Very long prompts (p50 55–131 words). |
| [`JeronimoMendes/text2mermaid`](https://huggingface.co/datasets/JeronimoMendes/text2mermaid) | None stated | seq 5,501, class 2,201, state 2,201 (train + test) | **Templated prompts** ("Chart X as a clear state diagram featuring …"). Used last, to fill up to the cap. |

**Not used:**
- `Celiadraw/text-to-mermaid-2`: `ali-thowfeek` is a cleaned version of it, so we take `ali-thowfeek` only.
- `bucaro/mermaid_code`, `mrdayl/Mermaid`: not needed (gantt's lower count is accepted, §6).

Our current prompts for comparison: **p5 14 / p50 25 / p99 39 words**.

## 3. Pipeline

New script `scripts/expand_dataset/build.py`. It has the same shape as `scripts/clean_dataset/build.py`: a pinned revision for each source, a local parquet + CSV output, `dropped.jsonl`, and `--verify`.

### 3.1 Freeze the split (unchanged from §4c step 1)
- Add a `split` column to our existing rows, holding today's `stratified_split` assignment (`split_seed: 0`).
- Add `data.datasets[].split_field` to the loader.
- Check: the frozen column reproduces today's 934 test rows, with the same IDs.
- **v4:** this column is published as `split_v2`; `split` comes from §3.10.

### 3.2 Drop the 15 off-type rows (unchanged from §4c step 2)
pie 8, timeline 3, journey 2, kanban 2.

### 3.3 Load and normalize each source
- Map to our columns: `prompt`, `output`, `diagram_type`, plus `source` and `source_id` (the original row id or file name).
- **Type labels** (needed for `ali-thowfeek`; done the same way for all sources):
  1. from the code, with `deep_mermaid/data/diagram_types.py` (the same function the loader uses)
  2. Mermaid's own detected type from the validator
  - Keep a row only if both agree. Rows where the type the prompt names ("Using a sequence diagram…") differs from the code's type go into a **mismatch list for human review**. They are not silently kept.
  - Spot-check ~20 labeled rows per type from `ali-thowfeek`.
- **Dutch filter** (Lucas): run a language detector on the prompt and on the diagram's labels, and drop the row if either is Dutch. To check the filter, hand-check ~50 kept and ~50 dropped rows.

### 3.4 Validate and repair
- Same as `clean_dataset`: valid rows are kept unchanged, `rules.py` fixes are applied, then a Haiku "smallest syntax fix" pass, then every fix is rechecked with the validator. Anything still invalid is dropped and logged.
- The `fix_method` column records `none` / `rule` / `llm`.
- **Length filter:** rows whose target is over `max_tgt_len` (512 tokens) are dropped here, not at load time, so they don't use up cap slots. This mostly hits CoreFidelity ER (p50 61 lines) and Lucas class.

### 3.5 Dedupe and leakage check
- **Exact:** normalized code (whitespace, IDs renamed) identical to any existing row or to another added row → keep one.
- **Near-duplicate against our val/test:** an added row is dropped if its prompt embedding (Qwen3-Embedding, already cached) is too close to a val/test prompt (cosine ≥ 0.92), or if its code is very similar (MinHash Jaccard ≥ 0.8). Thresholds are tuned on a sample of hits before the full run.
- **Near-duplicate across sources:** same thresholds. We keep the row from the higher-priority source (§3.7).
- **v4:** the prompt check against val/test no longer drops rows. The group-aware split (§3.10) keeps near-duplicates on the same side instead, which brought back 719 rows.

### 3.6 Prompt normalization (LLM)
**Which rows** (added rows only; our own prompts are never touched):
- prompts **under 14 or over 40 words**: mostly Lucas, `ali-thowfeek` and CoreFidelity
- **all Jeronimo rows**, to remove the template wording

**How:**
- Claude Haiku via the Batch API. **As built:** Claude Haiku as Claude Code subagents (`rewrite-export` / `rewrite-import`), no API key.
- The LLM sees the code and the original prompt. It writes **one prompt of 18–35 words** in our style ("Design a sequence diagram for X. Include A, B and C, and show …"). Few-shot examples come from **our train split only**.
- **Rules:** name the diagram type, the main entities and the key relations, all taken from the code. Never mention anything that isn't in the code. **The code is never changed.**
- **Stored:** `prompt_original`, `prompt_rewritten: bool`, `rewrite_model` and `rewrite_prompt_version`, so every change can be traced and reverted.

**Automatic checks** (rewrite once on failure, drop the row on a second failure):
- word count is in range
- the diagram type is named
- at least 2 entity labels from the code appear in the prompt
- no capitalized names that don't appear in the code
- no leftover template phrases (we keep a list of Jeronimo's templates)

**Human check:** ~50 rewritten rows, spread across sources and types.

### 3.7 Cap and fill
- Each type is filled up to **5,000 rows total** (ours + added), in priority order: **`ali-thowfeek` → Lucas → CoreFidelity → Jeronimo**.
- When a source would push a type over the cap, take a seeded random sample from it.

### 3.8 No synthetic data
- **Decided:** no synthetic rows for any type. §4c step 4 (synthetic mindmaps) is dropped.
- If gantt ends up just under 1,000 rows, we accept it (§6, Q1).

### 3.9 Build, review, upload
- Write locally to `data/mermaid-full/`: parquet, a CSV for browsing, `dropped.jsonl` (with a reason for each row), the mismatch list from §3.3 and a per-source summary.
- Upload as a **new revision** of `Deep-Mermaid-SCJ/MermaidDatasetFixed`. The dataset card credits each source and includes CoreFidelity's LICENSE.
- Bump `revision:` and set `split_field: split` in `configs/baseline.yaml`.
- `--verify` rebuilds and fails unless the result is identical to the published version. As in `clean_dataset`, LLM outputs (fixes and rewrites) are read back from the published dataset.

### 3.10 Group-aware split (added after the build, v4)
- **Why:** with v2's random split, 76–100% of val/test rows per type had a train prompt at cosine ≥ 0.92. Sampled pairs confirmed these are rewordings of the same request (Celiadraw repeats scenarios), so test scores would be inflated.
- **How:** same-type rows with prompt cosine ≥ 0.92 or code 3-gram Jaccard ≥ 0.8 are linked into groups (connected components). Whole groups go to train/val/test, 80/10/10 by rows per type, in a seeded order. Groups over 2% of a type's rows go to train (linking chains templated prompts into large groups), and a short pool is shared evenly by val and test.
- **Result:** no val/test row has a near-duplicate in train. About 20% of val/test rows have a train prompt at 0.90–0.92; tightening to 0.90 would leave gantt with 34 held-out rows, so 0.92 was kept.
- **Consequences:** v2/v3 test scores are not comparable, and models trained on v2/v3 must be retrained before evaluating on v4 (already planned, §5). Held-out leans to less templated prompts.

## 4. Expected counts

Before dedupe, validation and length filtering, so the real numbers will be somewhat lower:

| Type | Ours | + ali | + Lucas (en) | + Core | + Jeronimo | Est. total |
|---|---|---|---|---|---|---|
| flowchart | 5,300 | — | — | — | — | 5,300 |
| sequence | 1,303 | 788 | 708 | 167 | ~2,034 | **5,000 (cap)** |
| class | 853 | 555 | 425 | 167 | 2,201 | ~4,200 |
| state | 498 | 626 | 378 | 166 | 2,201 | ~3,870 |
| ER | 685 | 317 | 312 | 167 | — | ~1,480 |
| gantt | 572 | 174 | 261 | — | — | ~1,010 ⚠️ |
| mindmap | 135 | 174 | 880 | — | — | ~1,190 |

The build prints this table per source, before and after each step, so reviewers can see where rows were lost.

**Actual counts (published as tag `v4`, commit `3de5c9c`):**

| Type | Ours | + ali | + Lucas (en) | + Core | + Jeronimo | Total | Train / val / test |
|---|---|---|---|---|---|---|---|
| flowchart | 5,300 | — | — | — | — | 5,300 | 4,240 / 530 / 530 |
| sequence | 1,303 | 771 | 639 | 157 | 1,000 | 3,870 | 3,096 / 387 / 387 |
| class | 853 | 548 | 366 | 124 | 1,000 | 2,891 | 2,313 / 289 / 289 |
| state | 498 | 574 | 340 | 164 | 1,000 | 2,576 | 2,060 / 258 / 258 |
| ER | 685 | 305 | 278 | 97 | 1 | 1,366 | 1,092 / 137 / 137 |
| gantt | 572 | 171 | 242 | — | — | 985 ⚠️ | 906 / 39 / 40 |
| mindmap | 135 | 170 | 801 | — | — | 1,106 | 884 / 111 / 111 |

18,094 rows: 14,591 train, 1,751 val, 1,752 test. Jeronimo is limited to 1,000 rows per type, so no type reached the 5,000 cap. (v3, tag `v3`, had 17,375 rows with v2's frozen val/test; it dropped the 719 rows that v4 keeps, §3.5.)

## 5. After the build

- **Retrain the baseline** on the new revision (§4c, "Baseline fairness"), so both models see the same data.
- **Check balance:** the plan's balanced sampling (∝ count^0.5) stays optional. We look at per-type results first.

## 6. Open questions

1. ~~**Gantt may land just under 1,000.**~~ **Decided:** accept whatever count gantt ends up with (~950–1,000). Gantt is a simple type, and we add no top-up and no synthetic rows.
   - **Outcome:** in v3, gantt landed at 780 and mindmap at 931, because their formulaic prompts were often near-duplicates of val/test prompts and were dropped. With the group-aware split (v4, §3.10) those rows are kept: gantt 985, mindmap 1,106. Gantt's held-out set stays small (39 val, 40 test): a typical gantt prompt has 24 near-duplicates.
2. ~~**Jeronimo has no license.**~~ **Decided:** crediting it in the dataset card is enough.
3. ~~**CoreFidelity is gated.**~~ **Decided:** document the access step, and don't check in a copy. `scripts/expand_dataset/README.md` explains it: request access on the dataset's HF page, accept the non-commercial terms, then `hf auth login`. If access is missing, `build.py` fails early with a clear message pointing to that README.

All open questions are now resolved.

## 7. Cost and size

- **LLM rewrites:** ~10K rows × Haiku Batch ≈ a few dollars.
- **LLM syntax fixes:** a few hundred rows.
- **Code:** ~800 lines (the script, loader `split_field`, tests for the split freeze, the type labeler and the rewrite checks).
