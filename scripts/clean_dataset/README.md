# Cleaning `Celiadraw/text-to-mermaid`

We train on [`Deep-Mermaid-SCJ/MermaidDatasetFixed`](https://huggingface.co/datasets/Deep-Mermaid-SCJ/MermaidDatasetFixed), a cleaned copy of [`Celiadraw/text-to-mermaid`](https://huggingface.co/datasets/Celiadraw/text-to-mermaid) in which **every diagram parses with Mermaid 12.3.0**. The dataset card there describes the columns. This folder records how the copy was made, and lets anyone rebuild and check it.

## Why
Only 79.6% of the source's 9,748 diagrams parse. For the 7 types we train on the figure is 82.1%, and class (38%) and ER (42%) diagrams are the worst. Validating the raw column with Mermaid 10.9, 11.4 and 12.3 gave the same result, so the errors come from the dataset itself, not from our preprocessing or the Mermaid version. Training on these diagrams would teach the model to write invalid code. Evaluating against them would also mark correct predictions down, and leave validity without a clean ceiling.

## How
1. **Already valid → kept unchanged** (7,755 rows).
2. **Rules** ([rules.py](rules.py)), applied only to diagrams that fail to parse (1,203 fixed):
   - Class, ER and gantt diagrams: trailing `;` removed from lines.
   - Class diagrams: `Class X` → `class X`.
   - Flowcharts: labels containing parentheses are quoted (`B["Caterpillar (Larva)"]`), and multi-word node names get IDs (`Client_Devices["Client Devices"]`).
   - ER diagrams: `List<X>` becomes `List~X~`, unlabeled relationships get `: ""`, and multi-word labels are quoted.
3. **LLM fixes** (403 fixed): Claude Haiku, run as Claude Code subagents in chunks of about 50 diagrams, got each remaining diagram with its prompt, the parser error and the code. Its instructions:
   - make the smallest change that makes the diagram valid
   - keep the diagram type, entities, labels and structure
   - fix only syntax; for example, add missing ER cardinalities (default `||--o{`), alias sequence participants with spaces in their names, turn ER-style arrows in class diagrams into class syntax, and replace fake `lane X` lines with plain nodes or subgraphs
   - recheck every fix with the validator, retrying up to 3 times

   The median fix is 95% identical to its input. Every fix was then rechecked here with the parser.
4. **Dropped** (387 rows, listed in the dataset's `dropped.jsonl`):
   - 295 still-invalid diagrams whose prompt asks for a *use case diagram*, which Mermaid doesn't have (87 of them in our 7 types)
   - 86 non-Mermaid (PlantUML-style) rows
   - 6 unfixed rows of rare types

**Result:** 9,346 of the 9,433 diagrams in our 7 types remain (99.1%). `diagram_type` is stored as a column, and it agreed with Mermaid's own detected type on every row.

## Rebuild / verify
```bash
(cd tools/mermaid_validator && npm ci)
python scripts/clean_dataset/build.py --out data/text-to-mermaid-clean --verify
```
The build reruns steps 1, 2 and 4 from the pinned source. LLM output can't be regenerated exactly, so for step 3 it reads back the recorded `fix_method == "llm"` rows from the published dataset. `--verify` fails unless the result is identical to the published version.
