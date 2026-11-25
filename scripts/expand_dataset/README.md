# Full dataset: adding real data for the 6 non-flowchart types

Builds the next revision of [`Deep-Mermaid-SCJ/MermaidDatasetFixed`](https://huggingface.co/datasets/Deep-Mermaid-SCJ/MermaidDatasetFixed): our 9,346 cleaned rows plus found real data for sequence, class, state, ER, gantt and mindmap. Plan and decisions: [docs/plans/structured/01-dataset.md](../../docs/plans/structured/01-dataset.md). The per-type counts are in `summary.md`, which the build writes.

## Published: v4

Tag `v4`, commit `3de5c9c76ec5b4b01b8a2b20833ad89ff137226c` (earlier releases: tags `v3`, `v2`). 18,094 rows: 14,591 train, 1,751 val, 1,752 test, from the group-aware split (step 9). 6,074 added prompts were rewritten.

| type | ours | ali-thowfeek | Lucas | CoreFidelity | Jeronimo | total | train | val | test |
|---|---|---|---|---|---|---|---|---|---|
| flowchart | 5,300 | 0 | 0 | 0 | 0 | 5,300 | 4,240 | 530 | 530 |
| sequenceDiagram | 1,303 | 771 | 639 | 157 | 1,000 | 3,870 | 3,096 | 387 | 387 |
| classDiagram | 853 | 548 | 366 | 124 | 1,000 | 2,891 | 2,313 | 289 | 289 |
| stateDiagram | 498 | 574 | 340 | 164 | 1,000 | 2,576 | 2,060 | 258 | 258 |
| erDiagram | 685 | 305 | 278 | 97 | 1 | 1,366 | 1,092 | 137 | 137 |
| gantt | 572 | 171 | 242 | 0 | 0 | 985 | 906 | 39 | 40 |
| mindmap | 135 | 170 | 801 | 0 | 0 | 1,106 | 884 | 111 | 111 |

Gantt is slightly under the 1,000 target, and its held-out set is small because gantt prompts are highly templated; see the plan's §6. The dataset card lists the split's limits.

## Sources (fill priority order)

| Source | License | What we use |
|---|---|---|
| [`ali-thowfeek/text-to-mermaid`](https://huggingface.co/datasets/ali-thowfeek/text-to-mermaid) | CC0-1.0 | rows in our 6 types; no type column, so types are labeled (below) |
| [`Lucasgitguy-co/mermaid-text-en-nl`](https://huggingface.co/datasets/Lucasgitguy-co/mermaid-text-en-nl) | Apache-2.0 (upstream diagrams MIT) | English rows only |
| [`CoreFidelity/Mermaid_500k_1KSample`](https://huggingface.co/datasets/CoreFidelity/Mermaid_500k_1KSample) | Mermaid Expert Corpus Public Sample License: non-commercial research and education | sequence, class, state, ER |
| [`JeronimoMendes/text2mermaid`](https://huggingface.co/datasets/JeronimoMendes/text2mermaid) | none stated (credited) | sequence, class, state; used last, to fill up to the cap |

Every source is pinned to an HF commit in [sources.py](sources.py).

### CoreFidelity access (one-time)
CoreFidelity is **gated**. Before running the build:
1. Open the [dataset page](https://huggingface.co/datasets/CoreFidelity/Mermaid_500k_1KSample) while logged in to Hugging Face, request access and accept the license (non-commercial research use only).
2. Run `hf auth login` in your terminal. Never paste the token into a chat or a file in the repo.

Without access, `build.py` stops at the download and points back here. The published dataset keeps CoreFidelity's license text and credits it in the dataset card.

## Steps
```bash
(cd tools/mermaid_validator && npm ci)
python scripts/expand_dataset/build.py collect         # deterministic, ~5 min
python scripts/expand_dataset/build.py fix-export      # LLM syntax fixes: writes task files, then
#   run a Claude Code Haiku subagent per task file, and
python scripts/expand_dataset/build.py fix-import      #   check its answers; then re-run `collect`
python scripts/expand_dataset/build.py rewrite-export  # LLM prompt normalization: writes chunk files, then
#   run a Claude Code Haiku subagent per chunk, and
python scripts/expand_dataset/build.py rewrite-import  #   check its answers (incremental; repeat export/import for retries)
python scripts/expand_dataset/build.py finalize        # cap/fill, group-aware split, leakage report, outputs
```
The LLM steps run as Claude Code subagents on Claude Haiku, so they need no API key. Accepted answers are kept in `data/mermaid-full/work/` (syntax fixes in the committed [llm_fixes.jsonl](llm_fixes.jsonl)), so a re-run never redoes them. `finalize` caches prompt embeddings in `work/embed_cache.pt`; `--verify` ignores the cache.

1. **v2 split.** Our rows keep v2's `stratified_split` assignment (`split_seed: 0`) in `split_v2`. `collect` checks that it reproduces v2's 934 test IDs.
2. **Off-type rows.** The 15 pie, timeline, journey and kanban rows are dropped.
3. **Filters on the new sources:**
   - Only our 6 added types are kept (no new flowcharts).
   - **Type labels:** a row is kept only if the code's first keyword (`diagram_types.py`) and Mermaid's own detected type agree.
   - **Prompt/code mismatch:** rows whose prompt names a different type than the code are dropped and listed in `prompt_type_mismatches.jsonl`. These are almost all Lucas rows with misaligned pairs, e.g. a "login flowchart" prompt paired with a state diagram.
   - **Dutch:** Lucas rows in [lucas_dutch_ids.txt](lucas_dutch_ids.txt) are dropped. That list was proposed by `build.py detect-dutch` (Dutch function words, or more than 35% of words missing from an English word list; 0 of our 9,346 rows flagged) and then completed by a hand check of the borderline rows. Only the committed list is read, so the build doesn't depend on the local word list.
4. **Validate and repair:** valid rows are kept as they are, the `clean_dataset` rules are applied to the rest, then an LLM syntax fix (`fix_method`: `orig` / `rules` / `llm`). Accepted LLM fixes are committed in [llm_fixes.jsonl](llm_fixes.jsonl), so `collect` reruns without the API.
5. **Length:** code over `max_tgt_len` (512 tokens incl. EOS) is dropped here, so it doesn't use up cap slots. So is a final prompt over `max_src_len` (128 tokens incl. the instruct prefix).
6. **Dedupe:**
   - an exact code duplicate of any of our rows or another added row is dropped
   - near-duplicate code (3-gram Jaccard ≥ 0.8, same type) of a v2 val/test row or an earlier added row is dropped
   - near-duplicates of other rows by prompt are kept: the split (step 9) keeps them out of held-out
7. **Prompt normalization (Claude Haiku 5.5, Claude Code subagents).** Prompts under 14 or over 40 words, and **every Jeronimo prompt** (templated), are rewritten from the code in our style: 18–35 words, naming the type and the main entities from the code. The code is never changed.
   - **Checks:** 14–40 words; names the type; at least 2 names from the code; no capitalized names that aren't in the code; no Jeronimo template phrase (any 5-word phrase repeated 20+ times in Jeronimo).
   - **Retry:** a failing rewrite is retried once with the reasons; a second failure drops the row.
   - **Traceability:** `prompt_original`, `prompt_rewritten`, `rewrite_model` and `rewrite_prompt_version` record every change.
8. **Cap and fill:** each type is filled up to 5,000 rows (ours + added), in the order ali-thowfeek → Lucas → CoreFidelity → Jeronimo, with a seeded shuffle within each source. Jeronimo is limited to 1,000 rows per type.
9. **Group-aware split** (all rows, ours included):
   - Two rows of the same type are near-duplicates if their prompts have Qwen3-Embedding cosine ≥ 0.92 or their code has 3-gram Jaccard ≥ 0.8. Near-duplicates are linked into groups (connected components).
   - Within each type, whole groups go to test, val or train in a seeded order, until val and test each hold 10% of the type's rows. A group over 2% of its type's rows goes to train, and a short pool is shared evenly between val and test.
   - So no val/test row has a near-duplicate in train. `summary.md` reports the groups and a per-type leakage check (closest train prompt and code for every val/test row).
   - Why: v2's random split left 76–100% of val/test rows per type with a near-duplicate prompt in train.

## Outputs (`data/mermaid-full/`)
- `train.parquet`, `train.csv`: the dataset. The CSV has a BOM so it opens cleanly in Excel.
- `dropped.jsonl`: every dropped row with its reason
- `prompt_type_mismatches.jsonl`
- `summary.md`: rows per type and source, prompt-length stats, drop reasons, and the closest prompt pairs to val/test

## Verify
```bash
python scripts/expand_dataset/build.py collect
python scripts/expand_dataset/build.py finalize --verify --published-revision <HF commit>
```
LLM outputs can't be regenerated exactly, so `--verify` reads the rewritten prompts back from the published revision. It then reruns everything else and fails unless the result is identical. LLM syntax fixes come from the committed `llm_fixes.jsonl`.
