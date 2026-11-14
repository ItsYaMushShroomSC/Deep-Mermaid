# PR 2: Data pipeline

Branch: `baseline/02-data` · Depends on: PR 1 (merged) · Roadmap: [00-roadmap.md](00-roadmap.md)

## Goal
Turn the HF datasets in `configs/baseline.yaml` into reproducible train/val/test splits of `Example`s, then into padded `Batch`es (see `deep_mermaid/contracts.py`) that the model (PR 3) and training loop (PR 5) can use directly. The diagram-type labels this produces drive filtering, the stratified split, and per-type metrics in PR 4.

## Scope
**In**
- Diagram-type inference (a pure, reusable function, also used by PR 4 on generated code)
- Code/text normalization, type filtering, exact-duplicate removal
- Seeded split stratified by diagram type, for datasets that have no val/test split
- Tokenization with the Qwen3-Embedding tokenizer, a length filter, `Dataset` + collate → `Batch`
- `get_dataloaders(cfg)`, the single entry point PR 5 calls
- `scripts/inspect_data.py`: a stats report + optional JSONL dump of the splits
- Unit tests that run offline, plus one test that downloads the real tokenizer

**Out**
- Model, training, metrics (PRs 3–5)
- Any filtering based on reference validity (the roadmap decision was to *report* it in PR 4/6, not filter on it)
- Cross-split leakage checks (near-duplicate code/text across train/val/test): we trust the dataset for now. This can be added later if eval numbers look suspicious.

## Facts this plan relies on
Checked on 2026-11-14 against `Qwen/Qwen3-Embedding-0.6B` and `Celiadraw/text-to-mermaid`:

**Tokenizer**
- `len(tokenizer)` = 151,669. `padding_side="right"`.
- `bos_token` is **None**. `eos_token` = `<|im_end|>` (151645). `pad_token` = `<|endoftext|>` (151643). `<|im_start|>` = 151644.
- `tokenizer(text)` appends `<|endoftext|>` (151643), the **same id as pad**. Qwen3-Embedding was trained with this trailing token, so we keep it on the source side.

**Lengths** (source includes the instruct prefix; target includes EOS)

| | median | p95 | p99 | max | Config limit |
|---|---|---|---|---|---|
| Source tokens | 46 | 65 | 72 | 103 | 128 |
| Target tokens | 61 | 175 | 247 | 304 | 512 |

Nothing is dropped by the length limits today.

**Round trip:** all 9,748 outputs decode back to the identical string. There are no tabs, `\r` or trailing whitespace in the data.

## Design decisions to review
Simplified in review for a class-project scope. Each item below is cheap; the heavier variants (train-only length filtering, `Batch.ids`, a shared drop counter, `--dump`) were cut.

1. **Decoder special tokens** reuse existing Qwen tokens, so no new vocab entries or embedding resizing are needed:
   - **start (BOS)** = `<|im_start|>`
   - **end (EOS)** = `<|im_end|>`
   - **pad** = `<|endoftext|>`

   `tgt_in = [BOS] + code`, and `labels = code + [EOS]`.
2. **The source mask comes from sequence lengths, not from `ids != pad_id`.** Qwen's appended source token has the same id as pad, so comparing ids would mask it out.
3. **Contract change: add `id: str` to `Example`.** It's a stable hash, `sha1(source + "\x00" + text + "\x00" + code)[:12]`, so predictions and LLM-as-judge results can be joined back to examples.
4. **Config change: add `revision: Optional[str]` to `DatasetSpec`.** It pins the HF dataset commit (`ad67c9eda53c5d95c5968fe1b10995e23f42fa67`), so upstream edits can't silently change our splits.
5. **Overlong pairs are dropped (not truncated) in every split, with a loud warning for val/test.** The limits are targets over `max_tgt_len` and sources over `max_src_len`. If any val/test example gets dropped, a `WARNING` is printed with the count. Today nothing is dropped (the longest target is 304 tokens, the limit 512).
6. **No disk cache.** The dataset is about 5 MB and tokenizes in a few seconds, so everything is rebuilt in memory on each run.
7. **Config change: a separate split seed, `data.split_seed: int = 0`.** The split no longer uses `cfg.seed`, so re-running training with a different seed keeps the same test set.
8. **Config change: the instruct prefix matches Qwen3-Embedding's documented format** (`Instruct: {task}\nQuery:{query}`, with no space after `Query:`). The default becomes `"Instruct: Describe a Mermaid diagram to generate\nQuery:"`, and PR 1's test assertion is updated to match.

Eval code (PRs 5/6) matches generations to examples **by position**, since the val/test loaders don't shuffle.

## Files
```
deep_mermaid/contracts.py           (+ Example.id)
deep_mermaid/config.py              (+ DatasetSpec.revision, + DataConfig.split_seed, prefix fix)
configs/baseline.yaml               (+ revision pin, + split_seed, prefix fix)
tests/test_config.py, test_contracts.py   (updated for the above)
deep_mermaid/data/diagram_types.py  type inference + canonical names
deep_mermaid/data/preprocess.py     normalization, filtering, dedupe
deep_mermaid/data/splits.py         stratified split
deep_mermaid/data/registry.py       HF loading → split lists of Examples
deep_mermaid/data/dataset.py        tokenizer, special ids, Dataset, length filter
deep_mermaid/data/collate.py        Collator → Batch
deep_mermaid/data/__init__.py       get_dataloaders(), load_examples()
scripts/inspect_data.py
tests/test_diagram_types.py, test_preprocess.py, test_splits.py, test_collate.py, test_dataset.py
tests/conftest.py                   (real-tokenizer fixture that skips when offline)
pytest.ini                          (+ "network" marker)
```

## Interfaces provided

### `diagram_types.py`
```python
CANONICAL_TYPES: dict[str, str]   # keyword -> canonical name
def infer_diagram_type(code: str) -> str
```
The function:
- **Skips** leading blank lines, ```` ``` ```` / ```` ```mermaid ```` fences, `%%` comment lines, `%%{init: …}%%` directives (including multi-line ones) and YAML front matter (`---` … `---`).
- **Reads** the first whitespace-separated token and strips a trailing `;`.
- **Maps** the keyword:
  - `graph`, `flowchart` → `flowchart`
  - `stateDiagram`, `stateDiagram-v2` → `stateDiagram`
  - `classDiagram`, `classDiagram-v2` → `classDiagram`
  - `sankey-beta` → `sankey`, `xychart-beta` → `xychart`, `block-beta` → `block`, `packet-beta` → `packet`, `architecture-beta` → `architecture`
  - these keep their keyword: `sequenceDiagram`, `erDiagram`, `gantt`, `pie`, `mindmap`, `journey`, `gitGraph`, `timeline`, `quadrantChart`, `requirementDiagram`, `kanban`, `C4Context`/`C4Container`/`C4Component`/`C4Dynamic`/`C4Deployment`
  - anything else → `other:<keyword>`; no keyword at all → `other:empty`

It's pure, with no I/O. PR 4 applies the same function to generated code.

### `preprocess.py`
```python
def normalize_code(code: str, strip_init_directives: bool = False) -> str
def normalize_text(text: str) -> str
def build_examples(rows: Iterable[dict], spec: DatasetSpec, strip_init_directives: bool) -> list[Example]
def filter_by_type(examples, include_types, exclude_types) -> list[Example]
def dedupe(examples) -> list[Example]      # exact (text, code) duplicates, first one wins
```
- `normalize_code`:
  - unwraps a ```` ```mermaid … ``` ```` fence if present
  - converts `\r\n`/`\r` to `\n`
  - strips trailing whitespace on each line
  - strips leading/trailing blank lines
  - **never touches leading indentation**
- `normalize_text`: strips the text and collapses runs of whitespace into single spaces
- `build_examples`: if the spec sets `type_field`, takes the type from that column, otherwise uses `infer_diagram_type`. Rows with empty text or code after normalization are dropped.
- **Drop counts:** each step logs how many rows it dropped and why, e.g. `filter_by_type: dropped 315 (other:usecase=188, …)`, through `logging.info`. `registry.load_examples` also returns them as a plain `dict[str, int]` for `inspect_data.py`.

### `splits.py`
```python
def stratified_split(examples, ratios: tuple[float, float, float], seed: int) -> dict[str, list[Example]]
```
- `stratified_split` groups examples by `diagram_type`, shuffles each group with `random.Random(seed)` (called with `data.split_seed`, **not** `cfg.seed`), and slices it by ratio. Any type with at least 3 examples gets at least 1 each in val and test. The result is deterministic for a given seed and input order.
- If a dataset already has HF val/test splits, they're used as-is.

### `registry.py`
```python
def load_examples(data_cfg: DataConfig) -> tuple[dict[str, list[Example]], dict[str, int]]   # (splits, drop counts)
```
For each `DatasetSpec`:
1. `load_dataset(name, config, revision=...)`
2. `build_examples`
3. `filter_by_type`
4. `dedupe`
5. use the HF splits, or `stratified_split(..., seed=data_cfg.split_seed)` if none

Then it concatenates each split across datasets.

### `dataset.py`
```python
@dataclass(frozen=True)
class SpecialTokens: pad_id: int; bos_id: int; eos_id: int
def load_tokenizer(model_cfg: ModelConfig) -> PreTrainedTokenizerBase      # forces padding_side="right"
def special_tokens(tokenizer) -> SpecialTokens                              # BOS=<|im_start|>, EOS=<|im_end|>, pad=<|endoftext|>; raises if any is missing
class MermaidDataset(torch.utils.data.Dataset):
    def __init__(self, examples, tokenizer, data_cfg, specials, split: str): ...   # tokenizes eagerly, drops overlong
    def __getitem__(i) -> dict  # {"src_ids": list[int], "tgt_ids": list[int], "diagram_type": str}
    examples: list[Example]     # kept examples, aligned with indices, for eval/PR 6
    n_dropped: int              # overlong pairs dropped
```
- **Source:** `tokenizer(instruct_prefix + text)["input_ids"]`, which includes Qwen's trailing `<|endoftext|>`.
- **Target:** `tokenizer(code, add_special_tokens=False)["input_ids"]`. BOS and EOS are added in collate. The target length check is `len(tgt_ids) + 1 <= max_tgt_len`, which counts the EOS that collate appends.
- **Overlong pairs** are dropped in every split. For `split in ("val", "test")` with `n_dropped > 0`, it logs `WARNING: dropped N/M val examples longer than max_src_len/max_tgt_len; eval set is smaller than the full split`.

### `collate.py`
```python
class Collator:
    def __init__(self, specials: SpecialTokens): ...
    def __call__(self, items: list[dict]) -> Batch
```
Pads each batch to its longest sequence:
- `src_mask` is built from the sequence lengths
- `tgt_in = [BOS] + tgt`, padded with pad
- `labels = tgt + [EOS]`, padded with `IGNORE_INDEX`
- `diagram_type` is passed through in batch order

Every batch it returns satisfies `Batch.validate()`.

### `data/__init__.py`
```python
def get_dataloaders(cfg: Config, tokenizer=None) -> dict[str, DataLoader]   # {"train","val","test"}
```
- `train` uses `shuffle=True` with a `torch.Generator` seeded from `cfg.seed`.
- `val` and `test` are **not shuffled**, so batch order matches `loader.dataset.examples`.
- All three use `batch_size=cfg.train.batch_size` and `num_workers=0`, since tokenization happens up front.

### `scripts/inspect_data.py`
```
python scripts/inspect_data.py --config configs/baseline.yaml [overrides...] [--samples N]
```
Prints:
- drop counts per stage
- per-split × per-type counts
- source/target token-length percentiles per type
- N random samples per type

## Tests
- **`test_diagram_types.py`**: a table of inputs to expected types, covering:
  - every keyword in the map, plus `;` suffixes, `%%` comments, a multi-line `%%{init}%%`, front matter and fences
  - leading whitespace, empty input, and an unknown type (`other:usecase`)
- **`test_preprocess.py`**:
  - fence unwrapping
  - CRLF handling
  - trailing-space stripping that **keeps indentation** (a mindmap fixture)
  - type include/exclude filtering
  - dedupe
  - empty-row drops
  - `Example.id` stays stable across runs
- **`test_splits.py`**:
  - the same seed gives identical splits; a different seed gives different ones
  - changing `cfg.seed` (the training seed) does **not** change the split
  - ratios hold within ±1 per type
  - small types still land in val/test
  - existing HF splits are used unchanged
- **`test_collate.py`**: uses a fake tokenizer (no network). Checks shapes, pad and `-100` placement, BOS/EOS positions, the label shift, `Batch.validate()` passing, and that `src_mask` keeps a trailing pad-id token.
- **`test_dataset.py`**:
  - offline, with the fake tokenizer:
    - overlong pairs are dropped
    - the target limit counts EOS
    - a val-split drop logs a warning (checked with `caplog`)
  - `@pytest.mark.network`, with the real Qwen tokenizer: the special ids match the facts above, and a real example round-trips through dataset → collate → `decode(labels)` back to the original code

  Network tests **skip automatically** when the tokenizer can't be downloaded: a `conftest.py` fixture calls `pytest.skip` on connection errors.

## Acceptance criteria
- `pytest` passes, both online and offline (network tests skip when offline).
- `python scripts/inspect_data.py --config configs/baseline.yaml` runs end to end and reports:
  - 0 overlong drops at the current limits
  - about 9.4k examples after the type filter (the ~300 rows of made-up types are removed)
  - an 80/10/10 split with every kept type present in all three splits
- Running it twice gives identical split `id` sets, and so does running it with `seed=7`, because the split depends only on `data.split_seed`.

## Review checklist
- [ ] OK with the BOS/EOS/pad choice (decision 1)
- [ ] OK with the small additions: `Example.id` (3), `DatasetSpec.revision` (4), `data.split_seed` (7), prefix fix (8)
- [ ] OK with overlong pairs being dropped everywhere, with a warning for val/test (decision 5)
