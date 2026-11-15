# PR 4: Eval tools (metrics, syntax validity, LLM judge)

Branch: `baseline/04-eval-tools` · Depends on: PR 1, PR 2 (merged) · Roadmap: [00-roadmap.md](00-roadmap.md)

## Goal
Build the pieces that score generated Mermaid code against the references. PR 5 uses the deterministic metrics for the small generation check during training. PR 6 uses everything for the final test-set report:
- a **syntax validator**: does the code parse as Mermaid?
- **text-overlap metrics**: BLEU, chrF, exact match
- **type accuracy**: did the model pick the right diagram type? Includes a confusion table
- an **LLM judge** (Claude Haiku 5.5): how well does the prediction fulfil the description? It gives four 1–5 rubric scores.
- all of the above **overall and per diagram type**, alongside **reference validity** (how often the dataset's own code parses)

This PR only scores strings. It doesn't load the model or run generation.

## Scope
**In**
- `tools/mermaid_validator/`: a small Node script that runs `mermaid.parse()` on a batch of diagrams, with exact pinned versions
- `deep_mermaid/eval/mermaid_validity.py`: a Python wrapper that sends a list of strings to the script in one call
- `deep_mermaid/eval/metrics.py`: BLEU/chrF/EM, type accuracy, confusion table, per-type aggregation and a printable table
- `deep_mermaid/eval/judge_prompt.py` + `deep_mermaid/eval/judge.py`: the LLM judge (prompt, rubric schema, sync + batch runners, result cache, cost estimate, per-type summary)
- `deep_mermaid/eval/agreement.py`: judge-vs-human agreement, used in PR 6
- `scripts/inspect_data.py --validate`: prints reference validity per split and per type
- `scripts/judge.py`: runs the judge on a predictions JSONL, or on references treated as predictions (`--refs-as-preds`), so it can be tested before PR 6 exists
- Config: a new `eval.judge` section
- Tests, the README setup step (Node, `npm ci`, Anthropic credentials), and `node_modules/` in `.gitignore`

**Out**
- Loss/perplexity: PR 5 computes these in the training loop from `model(batch).loss`
- Generation, `predictions.jsonl`, `metrics.json`, W&B logging (PRs 5 and 6)
- Averaging over `n_samples`: PR 6 scores each sample with these functions and averages the results
- Running the judge during training. It costs money and batch mode is slow, so it runs only at final evaluation (PR 6).
- The human-labeled agreement set: it needs real predictions, so labeling happens in PR 6. The agreement function is built here.
- Pairwise A-vs-B judging, which is only useful once a second model exists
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

  This is why reference validity is reported next to model validity: a model trained on this data can't be expected to beat ~38% validity on class diagrams. It also matters for the judge: the reference it sees is often broken Mermaid (decision 9).
- **Judge pricing** (Claude Haiku 5.5): $0.10 / $0.50 per million input/output tokens (prompts up to 100K tokens), half that through the Message Batches API. Batches usually finish within an hour, are guaranteed within 24 h, and can't use the `fallbacks` parameter.

## Design decisions to review

### Deterministic metrics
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

### LLM judge
8. **Judge model: Claude Haiku 5.5** (`claude-haiku-5-5`) with **adaptive thinking at `effort: medium`** (Haiku 5.5's default, set explicitly anyway).
   - **Why Haiku:** about 20× cheaper than Sonnet 5.5. It's a less reliable judge on long diagrams, so if the PR 6 human-agreement check comes out poor, the first fix is moving to `claude-sonnet-5-5`.
   - **Swapping:** both are config values (`eval.judge.model`, `eval.judge.effort`), so moving to `claude-opus-5-5` is a one-line change. A non-Claude backend would be a new class behind the same `Judge` protocol.
   - **Requests:** made with the official `anthropic` Python SDK, pinned in `requirements.txt` to a release at least two weeks old.
9. **The judge sees the description, the reference and the prediction.** The prompt makes two points about the reference:
   - It is *one* acceptable answer, not the only one. Different node names, ordering or layout that still fulfil the description should not lose points.
   - It **may contain syntax errors** (see Facts: only 38% of class references parse), so it's a guide to intended *content*, not to correct syntax.
10. **Rubric: four integer scores, 1–5, plus short reasons.** The scale has written anchors for 1, 3 and 5, and the wording is in `judge_prompt.py` for review.

    | Field | Question |
    |---|---|
    | `completeness` | Are all entities, steps and attributes from the description present? |
    | `relations` | Are the connections, ordering, cardinalities and labels correct? |
    | `type_fit` | Is this an appropriate diagram type for the request? |
    | `overall` | How well does it fulfil the description as a whole? |

    - **Reasons:** a `reasons` string (≤ 2 sentences) is returned and saved for error analysis, never aggregated.
    - **Syntax is out of scope for the judge.** The prompt tells it to ignore syntax slips, because the validator measures syntax.
    - **Two views:** judge scores are reported for **all predictions** and for **syntactically valid predictions only**, using the same `pred_valid` list that `compute_metrics()` takes.
11. **Structured outputs for reliable JSON.** Requests set `output_config.format` to a JSON schema generated from a Pydantic model (`JudgeScores`). The model's text is parsed with `JudgeScores.model_validate_json`. Responses that fail to parse are recorded as `error` and excluded from averages, never scored as 0. The error count is reported.
12. **Two run modes, set by `eval.judge.mode`.**
    - **`batch` (default for full runs):**
      - submits all requests with `client.messages.batches.create`, one `custom_id` per request (the cache key: a hash of prompt version, example id and prediction, so repeated samples of the same id stay distinct; identical ones are sent once)
      - polls every 60 s until the batch ends, then matches results by `custom_id`, never by position
      - costs 50% less
      - the batch id is written next to the cache, so an interrupted script resumes and fetches the results without paying again
    - **`sync`:** makes normal `messages.create` calls with a small thread pool (`max_concurrency`, default 4). It's for dry runs and debugging. The SDK's built-in retries handle 429 and 5xx errors.
13. **Refusals** are very unlikely for this content, but `stop_reason` is checked before reading content.
    - Haiku 5.5 has no server-side refusal fallback, so in both modes a refusal is recorded as `error: "refusal"`, excluded from means, and counted in `n_error`.
    - If refusals ever show up in practice, `scripts/judge.py --rejudge-errors eval.judge.model=claude-sonnet-5-5` re-runs just those records on another model.
14. **Degenerate predictions skip the API.** A prediction that is empty, or whose type is `other:empty`, gets all-1 scores locally with `reasons: "empty prediction"`. This saves money on the early, weak checkpoints.
15. **Results are cached so re-runs don't pay twice.** Each judgment is keyed by `(id, sha1(pred), judge model, effort, PROMPT_VERSION)` and appended to `judgments.jsonl`. A re-run judges only the missing keys. Changing the prompt means bumping `PROMPT_VERSION`, which invalidates the cache on purpose.
16. **A cost guard runs before any paid run.**
    - **Before:** `scripts/judge.py` counts input tokens for a sample of 20 requests with `client.messages.count_tokens` (free), projects input cost for the whole file and prints it.
    - **Confirmation:** a run of more than `confirm_above` records (default 50) asks for `--yes` unless the projection is below `max_cost_usd`.
    - **After:** it reports actual tokens and dollars from `response.usage`.
    - **Dry run:** `--limit 10 --mode sync` measures real output size (thinking + JSON) for a few cents.
17. **The judge stays separate from `compute_metrics()`.** It's slow, costs money and needs credentials, so `metrics.py` stays pure and offline. `judge.summarize()` returns the same `{"overall", "per_type"}` shape, and PR 6 stores it under a `"judge"` key in `metrics.json`. Scores are averaged per id first (over samples), then across ids.

## Judge cost estimate (Haiku 5.5, medium effort)
These assumptions get replaced by measured numbers from the dry run.
- **Per record:** about 1,200 input tokens (rubric ~800, description ~100, reference ~150, prediction ~150) and about 500–2,000 output tokens (thinking at medium effort + about 150 tokens of JSON).
- **Test split:** 943 records.

| Mode | Per test-split run |
|---|---|
| Sync (standard price) | about $0.35–1.05 |
| **Batch (50% off)** | **about $0.18–0.53** |
| Dry run (10 records, sync) | about 1¢ |

Output tokens (mostly thinking) dominate the cost. Over the project (5–8 full batch runs) this comes to roughly $1–4. Switching to `claude-sonnet-5-5` is a config change; it costs about 20× more (about $3.50–10.50 per batch run).

## Config (`EvalConfig` + `configs/baseline.yaml`)
```yaml
eval:
  split: test
  validator_dir: tools/mermaid_validator
  report_reference_validity: true
  judge:
    enabled: true
    model: claude-haiku-5-5
    effort: medium          # low | medium | high | xhigh | max
    mode: batch             # batch | sync
    max_tokens: 16000
    max_concurrency: 4      # sync mode only
    limit: null             # judge only N records, spread across types (dry runs)
    max_cost_usd: 2.0       # projected cost above this needs --yes
    confirm_above: 50       # records; smaller runs never ask
    cache_dir: outputs/judge_cache
```
The new dataclass `JudgeConfig` is nested as `EvalConfig.judge`. Unknown keys still raise, so a misspelled `effort` fails fast.

## Files
```
tools/mermaid_validator/package.json        pinned mermaid 12.3.0 + jsdom 29.1.1, "type": "module"
tools/mermaid_validator/package-lock.json   committed
tools/mermaid_validator/validate.mjs        stdin JSONL -> stdout JSONL
deep_mermaid/eval/__init__.py               exports
deep_mermaid/eval/mermaid_validity.py       validate_mermaid(), ValidatorError
deep_mermaid/eval/metrics.py                compute_metrics(), format_table()
deep_mermaid/eval/judge_prompt.py           SYSTEM_PROMPT, build_user_prompt(), JudgeScores, PROMPT_VERSION
deep_mermaid/eval/judge.py                  Judge protocol, ClaudeJudge (sync + batch), cache, cost estimate, summarize()
deep_mermaid/eval/agreement.py              judge-vs-human agreement (Spearman, within-1 rate)
deep_mermaid/config.py, configs/baseline.yaml   (+ eval.judge)
scripts/inspect_data.py                     (+ --validate)
scripts/judge.py                            judge a predictions file / references; prints per-type table + cost
requirements.txt                            (+ anthropic, pinned; + pydantic if not already pulled in)
tests/test_metrics.py
tests/test_mermaid_validity.py
tests/test_judge.py
tests/test_agreement.py
tests/test_config.py                        (+ eval.judge)
pytest.ini                                  (+ "node" and "paid" markers; "paid" deselected by default)
.gitignore                                  (+ node_modules/)
README.md                                   (+ Node >= 22.12, `npm ci`, Anthropic credentials)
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

### `judge_prompt.py`
```python
class JudgeScores(BaseModel):          # each score an int in 1..5
    completeness: int; relations: int; type_fit: int; overall: int; reasons: str
PROMPT_VERSION: str                    # bump on any prompt/rubric change
SYSTEM_PROMPT: str
def build_user_prompt(text: str, ref: str, pred: str) -> str
```

### `judge.py`
```python
class JudgeRecord(TypedDict):          # the fields of a predictions.jsonl line the judge needs
    id: str; text: str; ref: str; pred: str; diagram_type: str

@dataclass
class Judgment:
    id: str
    scores: JudgeScores | None         # None when error is set
    error: str | None                  # "parse", "refusal", "errored", "expired", ...
    usage: dict                        # input/output tokens

class Judge(Protocol):
    def judge(self, records: list[JudgeRecord]) -> list[Judgment]   # same order as records

class ClaudeJudge:                     # implements Judge
    def __init__(self, cfg: JudgeConfig, client=None): ...         # client injectable for tests
    def estimate_cost(self, records, sample: int = 20) -> CostEstimate

def summarize(judgments, records, pred_valid: list[bool] | None = None) -> dict
    # {"overall": {"n", "n_error", "completeness", "relations", "type_fit", "overall"},
    #  "per_type": {...}, "valid_only": {...same shape, only when pred_valid is passed}}
```

### `agreement.py`
```python
def agreement(judge_scores: list[int], human_scores: list[int]) -> dict   # {"spearman", "within_1", "n"}
```

### `scripts/inspect_data.py --validate`
Runs the validator on every reference and prints a split × type table of valid/total. This is how the table under "Facts" was produced.

### `scripts/judge.py`
```
python scripts/judge.py --config configs/baseline.yaml (--predictions FILE | --refs-as-preds --split val)
                        [--limit N] [--mode sync|batch] [--rejudge-errors] [--yes] [overrides...]
```
It prints the projected cost, runs the judge, then prints a per-type table and the actual cost. With `--refs-as-preds` it sets `pred = ref` for every example, as a sanity check: references should score high on content.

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

**`tests/test_judge.py`** (fake client, no network):
- **Request contents:** model, effort and the JSON schema in `output_config`, and the prompt containing text, ref and pred
- **Batch mode:** results matched by `custom_id` even when returned out of order; `errored` and `expired` results become `Judgment.error`
- **Refusals:** a `refusal` stop reason is recorded as `error: "refusal"` rather than parsed, in both modes; `--rejudge-errors` re-sends only errored records
- **Error handling:** invalid JSON → `error: "parse"`, excluded from means and counted in `n_error`
- **Degenerate predictions:** an empty prediction never reaches the client
- **Cache:** a second run makes 0 calls; changing `PROMPT_VERSION` or the prediction text triggers a new call
- **`summarize`:** per-type means on a fixture, plus the `valid_only` view
- **One opt-in live test** (`@pytest.mark.paid`, deselected by default, needs Anthropic credentials, costs under 1¢): judges one reference-as-prediction record and checks `overall ≥ 4`

**`tests/test_agreement.py`:** Spearman and within-1 rate on fixtures.

## Acceptance criteria
- `pytest` passes. The `node` tests run once `npm ci` has been done in `tools/mermaid_validator`, and skip with a clear reason otherwise.
- `python scripts/inspect_data.py --validate` reproduces the reference-validity table above (82.1% overall).
- `python scripts/judge.py --refs-as-preds --split val --limit 10 --mode sync` prints the projected cost, the measured cost and a per-type table. References score mostly 4–5 on `completeness` and `relations`.
- The same command with `--mode batch` completes on 10 records and gives matching results.
- The measured cost per record from the dry run is recorded in the PR description, replacing the estimate above.

## Open question (not part of this PR)
> **Resolved:** the references were cleaned instead, for train, val and test alike. Every diagram in [`Deep-Mermaid-SCJ/MermaidDatasetFixed`](https://huggingface.co/datasets/Deep-Mermaid-SCJ/MermaidDatasetFixed) parses, 99.1% of our 7 types were kept, and the config now uses it. See [scripts/clean_dataset/](../../scripts/clean_dataset/). The text below is kept as the original motivation.

About 18% of training targets are invalid Mermaid, so the model is partly trained to produce invalid code. That is especially true for class and ER diagrams, where 58–62% of references are invalid. One option for later is a `data.drop_invalid_refs` flag that runs the validator in PR 2's pipeline. It would apply to train only, so that val/test stay comparable. For the baseline the plan is to **train on the data as-is** and report reference validity as the ceiling. That keeps the baseline "standard" and leaves cleaning the data as one of the later experiments.

## Review checklist
- [ ] OK with `mermaid.parse()` + jsdom instead of `mmdc` rendering (decision 1)
- [ ] OK with exact pins on mermaid 12.3.0 / jsdom 29.1.1 and Node ≥ 22.12 as a setup requirement (decision 2)
- [ ] OK with exact match after `normalize_code`, so indentation counts (decision 4)
- [ ] OK with corpus-level BLEU/chrF on a 0–100 scale (decision 5)
- [ ] OK with Haiku 5.5 at medium effort, batch mode by default (decisions 8, 12)
- [ ] OK with the judge seeing text + reference + prediction, with the reference treated as a content guide that may have syntax errors (9)
- [ ] OK with the four 1–5 rubric fields, and with syntax excluded from the judge (10)
- [ ] OK with failed and refused judgments being excluded from means and counted, not scored 0 (11, 13)
- [ ] OK with the cost guard: `--yes` required above $2 projected (16)
- [ ] OK with the judge kept out of `compute_metrics()` and out of the training loop (17, Scope)
- [ ] OK with training on invalid references as-is for the baseline (open question)
