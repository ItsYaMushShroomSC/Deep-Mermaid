# PR 4: Eval tools (metrics, syntax validity, LLM judge)

Branch: `baseline/04-eval-tools` · Depends on: PR 1, PR 2 (merged) · Roadmap: [00-roadmap.md](00-roadmap.md)

## Goal
Provide every metric PR 5 (gen-eval during training) and PR 6 (`evaluate.py`) report, as plain functions over lists of predictions. That means:
- Mermaid **syntax validity**, checked with the real `mermaid.parse()`
- **BLEU / chrF / exact match**
- **type accuracy** and a reference × predicted type confusion table
- an **LLM judge** (Claude Sonnet 5.5) that scores how well each prediction fulfils its description

Every metric is reported overall and **per diagram type**.

This PR folds in the LLM-as-judge item that the roadmap had listed as "later".

## Scope
**In**
- `tools/mermaid_validator/`: a Node script that validates JSONL in batch, with a pinned `mermaid` version
- `deep_mermaid/eval/`:
  - the validator wrapper
  - text metrics and type accuracy
  - per-type aggregation
  - the LLM judge (prompt, request building, sync + batch runners, result parsing, cost report)
- `scripts/judge.py`: runs the judge on any predictions JSONL, so it can be used before PR 6 exists
- Config: new `eval.judge` section
- Tests that run offline. API calls are mocked, and Node tests skip when the validator isn't installed.

**Out**
- Generating predictions, `metrics.json` and the W&B test logging (PR 6). PR 6 calls the functions defined here.
- The human-labeled agreement set. It needs real predictions, so it moves to PR 6, but the agreement function is built here.
- Pairwise A-vs-B judging, which is only useful once a second model exists
- Running the judge inside the training loop. It costs money and is slow (batch mode), so it runs only at final evaluation.

## Input format (shared with PR 6)
All metrics take a list of prediction records. They come from a `predictions.jsonl` with one record per line:
```json
{"id": "3f2a9c1b0d4e", "text": "...", "ref": "...", "pred": "...", "diagram_type": "flowchart", "source": "Celiadraw/text-to-mermaid"}
```
- `id` is `Example.id`, and `diagram_type` is the **reference** type.
- If `n_samples > 1`, PR 6 writes one record per sample and adds a `sample` field. Metrics average over samples per id.

Until PR 6 exists, `scripts/judge.py --refs-as-preds` builds this file from the dataset by setting `pred = ref`. That gives a sanity check: references should score near 5.

## Design decisions to review

### Syntax validity
1. **Use Node + the real `mermaid.parse()`, run once per batch.**
   - **How it works:** `validate.mjs` reads `{"id", "code"}` lines on stdin and writes `{"id", "valid", "error"}` lines on stdout. The Python wrapper starts one process per call, not one per sample.
   - **Version:** `mermaid` is pinned to **12.2.0** (released 2026-10-13). 12.3.0 is less than two weeks old, and 13.x is still alpha.
   - **DOM shim:** jsdom provides the DOM shim if `parse()` needs one. Its version is pinned the same way at implementation time.
   - **Setup:** requires Node ≥ 18 (Node 24 is installed here) and running `npm ci` in `tools/mermaid_validator/`. The lockfile is committed.
2. **Reference validity is reported alongside prediction validity** (`eval.report_reference_validity`), as the best score achievable per type.

### Text metrics
3. **sacrebleu** corpus BLEU and chrF, overall and per type.
   - **Exact match:** compares code after whitespace normalization (each line rstripped, blank lines dropped, `\n` joins) and is otherwise exact. Indentation counts, because it changes meaning in mindmap and gantt.
4. **Type accuracy:** `infer_diagram_type(pred) == diagram_type`, using the same function as PR 2. A **confusion table** of reference type × predicted type is reported with it. Predicted `other:*` types are grouped into a single `other` column so the table stays small.

### LLM judge
5. **Judge model: Claude Sonnet 5.5** (`claude-sonnet-5-5`) with **adaptive thinking at `effort: medium`**.
   - **Swapping:** both are config values (`eval.judge.model`, `eval.judge.effort`). Moving to `claude-opus-5-5` is a one-line change. A non-Claude backend would be a new class behind the same `Judge` interface.
   - **Requests:** made with the official `anthropic` Python SDK, pinned in `requirements.txt` to a release at least two weeks old.
6. **The judge sees the description, the reference and the prediction.** The prompt tells it that the reference is *one* valid answer, not the only one: different node names, ordering or layout that still fulfil the description should not lose points.
7. **Rubric: four integer scores, 1–5, plus short reasons.** The scale has written anchors for 1, 3 and 5, and the wording is in `judge_prompt.py` for review.

   | Field | Question |
   |---|---|
   | `completeness` | Are all entities, steps and attributes from the description present? |
   | `relations` | Are the connections, ordering, cardinalities and labels correct? |
   | `type_fit` | Is this an appropriate diagram type for the request? |
   | `overall` | How well does it fulfil the description as a whole? |

   - **Reasons:** a `reasons` string (≤ 2 sentences) is returned and saved for error analysis, never aggregated.
   - **Syntax is out of scope for the judge.** The prompt tells it to ignore small syntax slips, because the validator measures syntax. Judge scores are reported for **all predictions** and also for **syntactically valid predictions only**.
8. **Structured outputs for reliable JSON.** Requests set `output_config.format` to a JSON schema generated from a Pydantic model (`JudgeScores`). The model's text is parsed with `JudgeScores.model_validate_json`. Responses that fail to parse are recorded as `error` and excluded from averages, never scored as 0. The error count is reported.
9. **Two run modes, set by `eval.judge.mode`.**
   - **`batch` (default for full runs):**
     - submits all requests with `client.messages.batches.create`, one `custom_id` per record
     - polls every 60 s until the batch ends, then matches results by `custom_id`, never by position
     - costs 50% less; it usually finishes within an hour and is guaranteed within 24 h
     - the batch id is written to the output directory, so an interrupted script can resume and fetch the results without paying again
   - **`sync`:** makes normal `messages.create` calls with a small thread pool (`max_concurrency`, default 4). It's for dry runs and debugging. The SDK's built-in retries handle 429 and 5xx errors.
10. **Refusals** are very unlikely for this content but are handled anyway: we check `stop_reason` before reading content.
    - **Sync mode:** sends `fallbacks: "default"` with the `server-side-fallback-2026-07-01` beta, so a refused request re-runs on a fallback model. Records include `served_by` with the model that actually answered.
    - **Batch mode:** the Batches API rejects `fallbacks`, so refusals are recorded as `error: "refusal"` and listed for a sync re-run.
11. **Degenerate predictions skip the API.** An empty `pred`, or one whose type is `other:empty`, gets all-1 scores locally with `reasons: "empty prediction"`. This saves money on the early, weak checkpoints.
12. **Results are cached so re-runs don't pay twice.** Each judgment is keyed by `(id, sha1(pred), judge model, effort, PROMPT_VERSION)`. A re-run judges only the keys missing from `judgments.jsonl`. Changing the prompt means bumping `PROMPT_VERSION`, which invalidates the cache on purpose.
13. **A cost guard runs before any paid run.**
    - **Before:** `scripts/judge.py` counts input tokens for a sample of 20 requests with `client.messages.count_tokens` (free), projects input cost for the whole file and prints it.
    - **Confirmation:** a full run (more than `confirm_above`, default 50 records) asks for `--yes` unless the projection is below `max_cost_usd`.
    - **After:** it reports actual usage and dollars from `response.usage`.
    - **Dry run:** `--limit 10 --mode sync` measures real output size (thinking + JSON) for a few cents.

### Aggregation
14. **One aggregation helper for every metric.** It takes per-record values plus `diagram_type`, and returns `{"overall": x, "by_type": {type: x}, "n": {...}}`. Each type's sample count is always included, so small-type numbers aren't over-read. Judge scores are averaged per id first (over samples), then across ids.

## Cost estimate (Sonnet 5.5, medium effort)
These assumptions get replaced by measured numbers from the dry run.
- **Per record:** about 1,200 input tokens (rubric ~800, description ~100, reference ~150, prediction ~150) and about 500–2,000 output tokens (thinking at medium effort + about 150 tokens of JSON).
- **Test set:** about 975 records.

| Mode | Per test-split run |
|---|---|
| Sync (standard price) | about $7–22 |
| **Batch (50% off)** | **about $3.50–11** |
| Dry run (10 records, sync) | under $0.25 |

Output tokens (mostly thinking) dominate the cost. Dropping to `effort: low` or switching to Haiku 5.5 is a config change if this turns out higher than expected.

## Config (`EvalConfig` + `configs/baseline.yaml`)
```yaml
eval:
  split: test
  validator_dir: tools/mermaid_validator
  report_reference_validity: true
  judge:
    enabled: true
    model: claude-sonnet-5-5
    effort: medium          # low | medium | high | xhigh | max
    mode: batch             # batch | sync
    max_tokens: 16000
    max_concurrency: 4      # sync mode only
    limit: null             # judge only the first N records (dry runs)
    max_cost_usd: 15.0      # projected cost above this needs --yes
    confirm_above: 50       # records; smaller runs never ask
```
New dataclass `JudgeConfig`, nested as `EvalConfig.judge`. Unknown keys still raise, so a misspelled `effort` fails fast.

## Files
```
tools/mermaid_validator/package.json, package-lock.json, validate.mjs, README.md
deep_mermaid/eval/__init__.py        exports
deep_mermaid/eval/records.py         load/save predictions JSONL, PredRecord TypedDict
deep_mermaid/eval/validity.py        validate(codes) -> list[ValidityResult]  (Node wrapper)
deep_mermaid/eval/text_metrics.py    bleu, chrf, exact_match, normalize_ws
deep_mermaid/eval/type_metrics.py    type_accuracy, confusion_table
deep_mermaid/eval/aggregate.py       per_type(values, types) and summary helpers
deep_mermaid/eval/judge_prompt.py    SYSTEM_PROMPT, build_user_prompt(), JudgeScores, PROMPT_VERSION
deep_mermaid/eval/judge.py           Judge interface, ClaudeJudge (sync + batch), cache, cost report
deep_mermaid/eval/agreement.py       judge-vs-human agreement (Spearman, within-1 rate), used in PR 6
scripts/judge.py                     CLI: judge a predictions file, print the per-type table
deep_mermaid/config.py, configs/baseline.yaml   (+ eval.judge)
requirements.txt                     (+ anthropic, pinned; + pydantic if not already pulled in)
tests/test_text_metrics.py, test_type_metrics.py, test_aggregate.py, test_validity.py,
tests/test_judge.py, test_agreement.py
pytest.ini                           (+ "node" marker)
```

## Interfaces provided
```python
# records.py
class PredRecord(TypedDict): id: str; text: str; ref: str; pred: str; diagram_type: str; source: str
def load_predictions(path) -> list[PredRecord]

# validity.py
@dataclass
class ValidityResult: valid: bool; error: str | None
def validate(codes: list[str], validator_dir: str) -> list[ValidityResult]   # raises if Node/deps missing

# text_metrics.py / type_metrics.py
def bleu(preds, refs) -> float;  def chrf(preds, refs) -> float
def exact_match(preds, refs) -> list[bool]
def type_accuracy(preds, ref_types) -> list[bool]
def confusion_table(preds, ref_types) -> dict[str, dict[str, int]]

# aggregate.py
def per_type(values: list[float], types: list[str]) -> dict   # {"overall", "by_type", "n"}

# judge_prompt.py
class JudgeScores(BaseModel): completeness: int; relations: int; type_fit: int; overall: int; reasons: str   # ints 1..5
PROMPT_VERSION: str

# judge.py
class Judge(Protocol):
    def judge(self, records: list[PredRecord]) -> list[Judgment]
@dataclass
class Judgment: id: str; scores: JudgeScores | None; error: str | None; served_by: str | None; usage: dict
class ClaudeJudge:   # implements Judge; mode, model and effort come from JudgeConfig
    def __init__(self, cfg: JudgeConfig, cache_path: Path, client=None): ...   # client injectable for tests
    def estimate_cost(self, records, sample: int = 20) -> CostEstimate
def summarize(judgments, records, valid: list[bool] | None = None) -> dict   # per-type means, all + valid-only
```

## Tests
Everything is offline by default.
- **`test_text_metrics.py`:**
  - BLEU/chrF on known pairs, compared against sacrebleu called directly
  - `normalize_ws` keeps indentation
  - exact match ignores trailing spaces but not indentation
- **`test_type_metrics.py`:** type accuracy and the confusion table on fixtures, including `other:*` grouping
- **`test_aggregate.py`:** per-type means and counts; empty types are omitted
- **`test_validity.py`** (`@pytest.mark.node`, skips if `node_modules` is missing):
  - one valid and one invalid snippet per included type
  - a batch of 100 runs in one process
  - error messages are passed through
- **`test_judge.py`**, with a fake client and no network:
  - **Request contents:** model, `output_config` with effort and the JSON schema, and the prompt containing text, ref and pred
  - **Batch mode:** results matched by `custom_id` even when returned out of order; `errored` and `expired` results become `Judgment.error`
  - **Sync mode:** the `fallbacks` parameter is sent; a refusal `stop_reason` is recorded rather than parsed
  - **Error handling:** invalid JSON → error, excluded from means
  - **Degenerate predictions:** an empty prediction never reaches the client
  - **Cache:** a second run makes 0 calls; changing `PROMPT_VERSION` or the prediction text invalidates
  - **Summaries:** `summarize` gives per-type means, with a valid-only variant
- **`test_agreement.py`:** Spearman and within-1 rate on fixtures
- **One opt-in live test** (`@pytest.mark.network` + `ANTHROPIC_API_KEY` or an `ant` profile; costs under 1¢): judges 1 reference-as-prediction record and checks that `overall ≥ 4`

## Acceptance criteria
- `pytest` passes offline. With `npm ci` done, `pytest -m node` also passes.
- **Reference validity:** `python scripts/judge.py --refs-as-preds --split val --limit 10 --mode sync` prints the projected cost, the measured cost, and a per-type table. References score mostly 4–5.
- **Pipeline check:** the same command with `--mode batch` on 10 records completes and gives matching results.
- **Cost check:** the measured cost per record from the dry run is recorded in this plan's PR description, replacing the estimate above.

## Review checklist
- [ ] OK with Sonnet 5.5 at medium effort, in batch mode by default (decisions 5, 9)
- [ ] OK with the judge seeing text + reference + prediction, with the reference as a guide only (6)
- [ ] OK with the four 1–5 rubric fields, and with syntax excluded from the judge (7)
- [ ] OK with failed and refused judgments being excluded from means and counted, not scored 0 (8, 10)
- [ ] OK with the cost guard: a `--yes` requirement above `$15` projected (13)
- [ ] OK with moving the human-labeled agreement set to PR 6 (Scope)
