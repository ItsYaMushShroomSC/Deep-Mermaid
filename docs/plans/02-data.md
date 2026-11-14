# PR 2: Data pipeline

Branch: `baseline/02-data` · Depends on: PR 1 (merged) · Roadmap: [00-roadmap.md](00-roadmap.md)

## Goal
Turn the HF datasets in `configs/baseline.yaml` into reproducible train/val/test splits of `Example`s, then into padded `Batch`es (see `deep_mermaid/contracts.py`) that the model (PR 3) and training loop (PR 5) can use directly. The diagram-type labels this produces drive filtering, the stratified split, and per-type metrics in PR 4.

## Scope
**In**
- Diagram-type inference (a pure, reusable function, also used by PR 4 on generated code)
- Code/text normalization, type filtering, deduplication, cross-split leak removal
- Seeded split stratified by diagram type, for datasets that have no val/test split
- Tokenization with the Qwen3-Embedding tokenizer, a length filter, `Dataset` + collate → `Batch`
- `get_dataloaders(cfg)`, the single entry point PR 5 calls
- `scripts/inspect_data.py`: a stats report + optional JSONL dump of the splits
- Unit tests that run offline, plus one test that downloads the real tokenizer

**Out**
- Model, training, metrics (PRs 3–5)
- Any filtering based on reference validity (the roadmap decision was to *report* it in PR 4/6, not filter on it)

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
1. **Decoder special tokens** reuse existing Qwen tokens, so no new vocab entries or embedding resizing are needed:
   - **start (BOS)** = `<|im_start|>`
   - **end (EOS)** = `<|im_end|>`
   - **pad** = `<|endoftext|>`

   `tgt_in = [BOS] + code`, and `labels = code + [EOS]`.
2. **The source mask comes from sequence lengths, not from `ids != pad_id`.** Qwen's appended source token has the same id as pad, so comparing ids would mask it out. (The target side never contains `<|endoftext|>`, so this only matters for the source.)
3. **Proposed contract change: add `id: str` to `Example`.** It's a stable hash: `sha1(source + "\x00" + text + "\x00" + code)[:12]`. PR 6 predictions, LLM-as-judge and any error analysis can join on it, and split membership becomes easy to diff. This is a one-line change to `contracts.py` plus its test.
4. **Proposed config change: add `revision: Optional[str]` to `DatasetSpec`.** It pins the HF dataset commit (currently `ad67c9eda53c5d95c5968fe1b10995e23f42fa67`), so the dataset changing upstream can't silently change our splits.
5. **Overlong pairs are dropped, not truncated.** This applies to targets over `max_tgt_len` *and* sources over `max_src_len`. A truncated source could describe a different diagram than the target. Drop counts are reported by `inspect_data.py`.
6. **No disk cache.** The dataset is about 5 MB and tokenizes in a few seconds, so everything is rebuilt in memory on each run. HF's own download cache still applies.

## Files
```
deep_mermaid/contracts.py           (+ id field on Example)
deep_mermaid/config.py              (+ DatasetSpec.revision)
configs/baseline.yaml               (+ revision pin)
deep_mermaid/data/diagram_types.py  type inference + canonical names
deep_mermaid/data/preprocess.py     normalization, filtering, dedupe
deep_mermaid/data/splits.py         stratified split + leak removal
deep_mermaid/data/registry.py       HF loading → split lists of Examples
deep_mermaid/data/dataset.py        tokenizer, special ids, Dataset, length filter
deep_mermaid/data/collate.py        Collator → Batch
deep_mermaid/data/__init__.py       get_dataloaders(), load_examples()
scripts/inspect_data.py
tests/test_diagram_types.py, test_preprocess.py, test_splits.py, test_collate.py, test_dataset.py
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
def dedupe(examples) -> list[Example]          # exact (text, code) duplicates, first one wins
```
- `normalize_code`:
  - unwraps a ```` ```mermaid … ``` ```` fence if present
  - converts `\r\n`/`\r` to `\n`
  - strips trailing whitespace on each line
  - strips leading/trailing blank lines
  - **never touches leading indentation**
- `normalize_text`: strips the text and collapses runs of whitespace into single spaces
- `build_examples`: if the spec sets `type_field`, takes the type from that column, otherwise uses `infer_diagram_type`. Rows with empty text or code after normalization are dropped and counted.
- Every function returns its drop counts through a `DropStats` counter, so `inspect_data.py` can show why rows were removed.

### `splits.py`
```python
def stratified_split(examples, ratios: tuple[float, float, float], seed: int) -> dict[str, list[Example]]
def remove_leakage(splits: dict[str, list[Example]]) -> dict[str, list[Example]]
```
- `stratified_split` groups examples by `diagram_type`, shuffles each group with `random.Random(seed)`, and slices it by ratio. Any type with at least 3 examples gets at least 1 each in val and test. Groups are processed in sorted type order, so the result is deterministic for a given seed and input order.
- `remove_leakage` drops val/test examples whose normalized `code` *or* normalized `text` also appears in train. Val/test overlap is removed from test. Counts are reported.
- If a dataset already has HF val/test splits, they're used as-is and only `remove_leakage` runs.

### `registry.py`
```python
def load_examples(data_cfg: DataConfig, seed: int) -> tuple[dict[str, list[Example]], DropStats]
```
For each `DatasetSpec`:
1. `load_dataset(name, config, revision=...)`
2. `build_examples`
3. `filter_by_type`
4. `dedupe`
5. use the HF splits, or `stratified_split` if none

Then it concatenates each split across datasets and runs `remove_leakage`.

### `dataset.py`
```python
@dataclass(frozen=True)
class SpecialTokens: pad_id: int; bos_id: int; eos_id: int
def load_tokenizer(model_cfg: ModelConfig) -> PreTrainedTokenizerBase      # forces padding_side="right"
def special_tokens(tokenizer) -> SpecialTokens                              # BOS=<|im_start|>, EOS=<|im_end|>, pad=<|endoftext|>; raises if any is missing
class MermaidDataset(torch.utils.data.Dataset):
    def __init__(self, examples, tokenizer, data_cfg, specials): ...       # tokenizes eagerly, drops overlong (counted)
    def __getitem__(i) -> dict  # {"src_ids": list[int], "tgt_ids": list[int], "diagram_type": str, "id": str}
    examples: list[Example]     # kept examples, aligned with indices, for eval/PR 6
```
- **Source:** `tokenizer(instruct_prefix + text)["input_ids"]`, which includes Qwen's trailing `<|endoftext|>`.
- **Target:** `tokenizer(code, add_special_tokens=False)["input_ids"]`. BOS and EOS are added in collate. The target length check is `len(tgt_ids) + 1 <= max_tgt_len`, which counts the EOS that collate appends.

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

Every batch it returns satisfies `Batch.validate()`.

### `data/__init__.py`
```python
def get_dataloaders(cfg: Config, tokenizer=None) -> dict[str, DataLoader]   # {"train","val","test"}
```
- `train` uses `shuffle=True` with a `torch.Generator` seeded from `cfg.seed`.
- `val` and `test` are not shuffled.
- All three use `batch_size=cfg.train.batch_size` and `num_workers=0`, since tokenization happens up front.
- Each loader's `.dataset` is a `MermaidDataset`, so its `.examples` are available to eval.

### `scripts/inspect_data.py`
```
python scripts/inspect_data.py --config configs/baseline.yaml [overrides...] [--dump DIR] [--samples N]
```
Prints:
- drop stats per stage
- per-split × per-type counts
- source/target token-length percentiles per type
- N random samples per type

`--dump` writes `DIR/{train,val,test}.jsonl` with full `Example` records.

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
  - empty-row drops with correct counts
  - `Example.id` stays stable across runs
- **`test_splits.py`**:
  - the same seed gives identical splits; a different seed gives different ones
  - ratios hold within ±1 per type
  - small types still land in val/test
  - `remove_leakage` drops a planted train/test duplicate (one by code, one by text)
- **`test_collate.py`**: uses a fake tokenizer (no network). Checks shapes, pad and `-100` placement, BOS/EOS positions, the label shift, `Batch.validate()` passing, and that `src_mask` keeps a trailing pad-id token.
- **`test_dataset.py`**:
  - offline, with the fake tokenizer: overlong pairs are dropped and counted, and the target limit counts EOS
  - `@pytest.mark.network`, with the real Qwen tokenizer: the special ids match the facts above, and a real example round-trips through dataset → collate → `decode(labels)` back to the original code

  `pytest -m "not network"` runs offline.

## Acceptance criteria
- `pytest` passes, both with and without network tests.
- `python scripts/inspect_data.py --config configs/baseline.yaml` runs end to end and reports:
  - 0 overlong drops at the current limits
  - about 9.4k examples after the type filter (the ~300 rows of made-up types are removed)
  - an 80/10/10 split with every kept type present in all three splits
- Running it twice gives identical split `id` sets.

## Review checklist
- [ ] OK with the BOS/EOS/pad choice (decision 1)
- [ ] OK with adding `Example.id` (decision 3) and `DatasetSpec.revision` (decision 4)
- [ ] Leakage rule: dropping val/test items whose code *or* text matches train is the right strictness
- [ ] Dropping overlong sources (not only targets) is fine
