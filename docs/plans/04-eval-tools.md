# PR 4: Eval tools

Branch: `baseline/04-eval-tools` · Depends on: PR 1, PR 2 (merged) · Roadmap: [00-roadmap.md](00-roadmap.md)

## Goal
Build the pieces that score generated Mermaid code against the references. PR 5 uses them for the small generation check during training, and PR 6 uses them for the final test-set report:
- a **syntax validator**: does the code parse as Mermaid?
- **text-overlap metrics**: BLEU, chrF, exact match
- **type accuracy**: did the model pick the right diagram type? Includes a confusion table
- all of the above **overall and per diagram type**, alongside **reference validity** (how often the dataset's own code parses)

This PR only scores strings. It doesn't load the model or run generation.

## Scope
**In**
- `tools/mermaid_validator/`: a small Node script that runs `mermaid.parse()` on a batch of diagrams, with exact pinned versions
- `deep_mermaid/eval/mermaid_validity.py`: a Python wrapper that sends a list of strings to the script in one call
- `deep_mermaid/eval/metrics.py`: BLEU/chrF/EM, type accuracy, confusion table, per-type aggregation and a printable table
- `scripts/inspect_data.py --validate`: prints reference validity per split and per type
- Tests, the README setup step, and `node_modules/` in `.gitignore`

**Out**
- Loss/perplexity: PR 5 computes these in the training loop from `model(batch).loss`
- Generation, `predictions.jsonl`, `metrics.json`, W&B logging (PRs 5 and 6)
- Averaging over `n_samples`: PR 6 scores each sample with these functions and averages the results
- LLM-as-judge (deferred)
- Filtering invalid references out of the training data (see "Open question" below)

## Facts this plan relies on
Prototyped on 2026-11-14 with `mermaid@12.3.0` (latest) and `jsdom@29.1.1` on Node 24:
- **`mermaid.parse()` needs a fake DOM in Node.** Without one, class, state, mindmap and gantt diagrams throw `DOMPurify.addHook is not a function`, an environment error rather than a syntax error. Setting `window`/`document` from `jsdom` *before* importing mermaid fixes this. All 7 of our types then parse, and broken code is rejected with a parse error.
- **Node ≥ 22.12** is required (mermaid 12's `engines` field). The repo machine has Node 24.2.
- **Speed:** ~0.8 s to start, then ~5 ms per diagram on average. The whole dataset (9,433 diagrams) took 50 s; a 943-example test split takes about 5 s. Spawning one process per batch is fine, so there's no need for a long-running server.
- **Only 82.1% of the reference diagrams in the dataset are valid Mermaid:**

  | Type | Valid refs | |
  |---|---|---|
  | mindmap | 134 / 135 | 99.3% |
  | stateDiagram | 494 / 498 | 99.2% |
  | sequenceDiagram | 1,276 / 1,303 | 97.9% |
  | flowchart | 4,785 / 5,348 | 89.5% |
  | gantt | 427 / 572 | 74.7% |
  | erDiagram | 289 / 685 | 42.2% |
  | classDiagram | 335 / 892 | 37.6% |
  | **Overall** | **7,740 / 9,433** | **82.1%** |

  The common causes are real dataset errors, not validator problems:
  - `Class Hotel {` with a capital C (~520 class diagrams)
  - stray `;` after lines in ER and gantt diagrams (`erDiagram;`, `string userId PK;`, `gantt;`)
  - unquoted parentheses inside flowchart labels (`C[Integrate Channels (Online and Offline)]`)

  This is why reference validity is reported next to model validity: a model trained on this data can't be expected to beat ~38% validity on class diagrams.

## Design decisions to review
1. **The validator is `mermaid.parse()` in Node, not the `mmdc` CLI.** `mmdc` renders through a headless browser and takes about a second per diagram. `parse()` checks syntax only and is ~200× faster. It's the same parser the Mermaid renderer uses, so "valid" means "Mermaid accepts it". Rendering problems that come after parsing (layout errors, for example) aren't caught, which is fine for a syntax-validity metric.
2. **Pinned exact versions.** `package.json` pins `mermaid` and `jsdom` exactly (no `^`), and `package-lock.json` is committed. Setup is `npm ci`. A future Mermaid release could change what counts as valid, and baseline numbers must stay comparable with later experiments.
3. **Batch protocol over stdin/stdout.**
   - **Input:** one JSON object per line, `{"id": 0, "code": "..."}`.
   - **Output:** one line per input, in the same order: `{"id": 0, "valid": true, "error": null}`. On failure, `error` holds the first line of the parser's message, e.g. `"Parse error on line 3:"`.
   - **Robustness:** every exception from `parse()` counts as invalid, and one bad diagram never stops the batch. Empty code is invalid.
   - The Python wrapper writes all inputs, reads all outputs, and checks that the ids match. It raises a clear error if Node is missing, `node_modules` isn't installed ("run `npm ci` in tools/mermaid_validator"), or the process times out (default 600 s per call).
4. **Exact match compares code after the same normalization the references got** (`normalize_code` from PR 2: line endings, trailing spaces, blank edge lines). Indentation still counts, because it carries meaning in mindmap and gantt.
5. **BLEU and chrF are corpus-level `sacrebleu` scores** with default settings. BLEU uses the `13a` tokenizer, which splits punctuation such as `-->`, `[` and `{` into separate tokens, so it works reasonably for code. Per-type scores are corpus scores over that type's subset, not averages of per-example scores. Both are reported on a 0–100 scale, which is sacrebleu's convention. EM, validity and type accuracy are 0–1 fractions.
6. **Type accuracy reuses `infer_diagram_type` from PR 2** on the prediction and compares it to the reference's `diagram_type`. A prediction with an unknown first keyword gets `other:<kw>` (or `other:empty`), which counts as wrong and shows up as its own column in the confusion table. The confusion table is a nested dict, `{ref_type: {pred_type: count}}`.
7. **One entry point, `compute_metrics()`, returns plain dicts**, so PR 5 can log them to W&B and PR 6 can write them to `metrics.json` without conversion. Validity is passed in rather than computed inside, which keeps `metrics.py` free of Node and lets unit tests run without it. Reference validity is optional (`EvalConfig.report_reference_validity`). Callers can compute it once per split and reuse it.

## Files
```
tools/mermaid_validator/package.json        pinned mermaid 12.3.0 + jsdom 29.1.1, "type": "module"
tools/mermaid_validator/package-lock.json   committed
tools/mermaid_validator/validate.mjs        stdin JSONL -> stdout JSONL
deep_mermaid/eval/__init__.py               exports
deep_mermaid/eval/mermaid_validity.py       validate_mermaid(), ValidatorError
deep_mermaid/eval/metrics.py                compute_metrics(), format_table()
scripts/inspect_data.py                     (+ --validate)
tests/test_metrics.py
tests/test_mermaid_validity.py
pytest.ini                                  (+ "node" marker)
.gitignore                                  (+ node_modules/)
README.md                                   (+ Node >= 22.12 and `npm ci` setup step)
```

## Interfaces provided

### `mermaid_validity.py`
```python
@dataclass
class ValidityResult:
    valid: bool
    error: str | None              # first line of the parser error, None when valid

class ValidatorError(RuntimeError): ...   # node missing, npm ci not run, timeout, bad output

def validate_mermaid(codes: list[str], validator_dir: str = "tools/mermaid_validator",
                     timeout_s: float = 600) -> list[ValidityResult]
    # one Node process per call; results in input order; [] for [] (no process started)
```

### `metrics.py`
```python
def exact_match(pred: str, ref: str) -> bool                    # after normalize_code()

def compute_metrics(
    preds: list[str], refs: list[str], ref_types: list[str],
    pred_valid: list[bool] | None = None,       # from validate_mermaid(preds)
    ref_valid: list[bool] | None = None,        # from validate_mermaid(refs)
) -> dict
```
Return value (`validity` and `ref_validity` appear only when the matching list is passed):
```python
{
  "overall":  {"n": 943, "bleu": 41.2, "chrf": 63.0, "exact_match": 0.02,
               "type_acc": 0.97, "validity": 0.71, "ref_validity": 0.82},
  "per_type": {"flowchart": {...same keys...}, "classDiagram": {...}, ...},
  "confusion": {"flowchart": {"flowchart": 520, "other:empty": 3}, ...},
}
```
```python
def format_table(metrics: dict) -> str
    # per-type rows + an overall row, columns n / validity / ref_validity / type_acc / bleu / chrf / em
```

### `inspect_data.py --validate`
Runs the validator on every reference and prints a split × type table of valid/total. This is how the table under "Facts" was produced.

## Tests
**`tests/test_metrics.py`** (pure Python, always runs):
- **BLEU/chrF:** identical preds and refs give 100. Totally different strings give a low score. The numbers match direct `sacrebleu.corpus_bleu` / `corpus_chrf` calls.
- **Exact match:** ignores CRLF vs LF and trailing spaces, but not indentation changes.
- **Type accuracy:** a `graph TD` prediction for a `flowchart` reference counts as correct. A `sequenceDiagram` prediction for a `classDiagram` reference is wrong and appears in the confusion table. Empty predictions give `other:empty`.
- **Per-type aggregation:** on a hand-built 2-type fixture, per-type `n` and EM are correct, and per-type BLEU equals a corpus BLEU over that subset.
- **Optional keys:** `validity` / `ref_validity` appear only when passed. Mismatched list lengths raise `ValueError`.
- **`format_table`:** includes every type and an overall row.

**`tests/test_mermaid_validity.py`** (marked `node`; skips automatically if Node or `node_modules` is missing):
- One valid snippet per included type (flowchart, graph, sequence, class, ER, state, stateDiagram-v2, gantt, mindmap) → valid. This also proves the jsdom shim works for the types that need it.
- Invalid snippets → invalid with a non-empty error: a dangling arrow, `Class X {` with a capital C, `erDiagram;`, plain English, an empty string.
- Order is preserved on a mixed batch of ~20, and an empty list returns `[]`.
- A clear `ValidatorError` when `validator_dir` doesn't exist.

## Acceptance criteria
- `pytest` passes. The `node` tests run once `npm ci` has been done in `tools/mermaid_validator`, and skip with a clear reason otherwise.
- `python scripts/inspect_data.py --validate` reproduces the reference-validity table above (82.1% overall).

## Open question (not part of this PR)
About 18% of training targets are invalid Mermaid, so the model is partly trained to produce invalid code. That is especially true for class and ER diagrams, where 58–62% of references are invalid. One option for later is a `data.drop_invalid_refs` flag that runs the validator in PR 2's pipeline. It would apply to train only, so that val/test stay comparable. For the baseline the plan is to **train on the data as-is** and report reference validity as the ceiling. That keeps the baseline "standard" and leaves cleaning the data as one of the later experiments.

## Review checklist
- [ ] OK with `mermaid.parse()` + jsdom instead of `mmdc` rendering (decision 1)
- [ ] OK with exact pins on mermaid 12.3.0 / jsdom 29.1.1 and Node ≥ 22.12 as a setup requirement (decision 2)
- [ ] OK with exact match after `normalize_code`, so indentation counts (decision 4)
- [ ] OK with corpus-level BLEU/chrF on a 0–100 scale (decision 5)
- [ ] OK with training on invalid references as-is for the baseline (open question)
