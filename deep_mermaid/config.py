"""Typed experiment config loaded from YAML, with CLI dot-overrides.

Usage:
    cfg = load_config("configs/baseline.yaml", ["train.lr=1e-4", "model.n_layers=4"])

Unknown keys (in YAML or overrides) raise ``ConfigError`` so typos are caught early.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional, Union

import yaml


class ConfigError(ValueError):
    pass


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


@dataclass
class DatasetSpec:
    name: str
    text_field: str
    code_field: str
    config: Optional[str] = None
    # Map of our split name -> HF split name. A None value means "carve this
    # split out of train" using DataConfig.split_ratios (seeded, stratified).
    splits: dict[str, Optional[str]] = field(
        default_factory=lambda: {"train": "train", "val": None, "test": None}
    )
    type_field: Optional[str] = None  # None -> infer diagram type from code
    revision: Optional[str] = None  # HF dataset commit to pin; None -> latest
    # Column holding each row's frozen split ("train"/"val"/"test"). When set, rows are
    # assigned by this column and split_ratios/split_seed are not used for this dataset.
    split_field: Optional[str] = None
    # Structure-aware model (v7+): columns copied into Example["graph"] / Example["code_renamed"].
    graph_field: Optional[str] = None
    renamed_code_field: Optional[str] = None


@dataclass
class DataConfig:
    datasets: list[DatasetSpec] = field(default_factory=list)
    split_ratios: tuple[float, float, float] = (0.8, 0.1, 0.1)
    split_seed: int = 0  # independent of Config.seed so the test set never moves
    max_src_len: int = 128
    max_tgt_len: int = 512
    include_types: Optional[list[str]] = None  # None -> keep all types
    exclude_types: list[str] = field(default_factory=list)
    strip_init_directives: bool = False
    instruct_prefix: str = "Instruct: Describe a Mermaid diagram to generate\nQuery:"


@dataclass
class ModelConfig:
    encoder_name: str = "Qwen/Qwen3-Embedding-0.6B"
    freeze_encoder: bool = True
    d_model: int = 512
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 2048
    dropout: float = 0.1
    max_tgt_positions: int = 512
    tie_embeddings: bool = True
    arch: Literal["baseline", "part1", "part2"] = "baseline"  # part1: structural predictor; part2: renderer


@dataclass
class TrainConfig:
    batch_size: int = 16
    grad_accum: int = 1
    lr: float = 3e-4
    weight_decay: float = 0.01
    betas: tuple[float, float] = (0.9, 0.98)
    warmup_steps: int = 1000
    max_steps: int = 10000  # every run trains this long; no early stopping (docs/plans/05-train.md)
    grad_clip: float = 1.0
    label_smoothing: float = 0.0  # >0 + T=1.0 sampling injects random tokens; see docs/plans/03-model.md
    mixed_precision: Literal["no", "fp16", "bf16"] = "bf16"
    eval_every: int = 500
    gen_eval_every: int = 2000
    gen_eval_samples: int = 200
    gradient_checkpointing: bool = False  # unused: the frozen encoder stores no activations
    log_every: int = 50
    cache_encoder: bool = True  # encode train/val sources once and train from the cache
    encoder_cache_dir: str = "outputs/encoder_cache"
    log_with: Literal["wandb", "tensorboard", "none"] = "wandb"


@dataclass
class WandbConfig:
    project: str = "deep-mermaid"
    entity: Optional[str] = None  # None -> your default entity; set to a team to share runs
    run_name: Optional[str] = None  # None -> auto-generated
    tags: list[str] = field(default_factory=lambda: ["baseline"])
    log_model: bool = True  # upload checkpoints as artifacts in the same run
    log_model_aliases: list[str] = field(default_factory=lambda: ["best"])  # step-<N> added automatically
    upload_every: int = 2000  # min steps between uploads of an improved best/
    keep_old_versions: bool = False  # False -> delete superseded model versions at the end of a run


@dataclass
class GenerationConfig:
    temperature: float = 1.0  # 0 -> greedy
    top_p: Optional[float] = None
    max_new_tokens: int = 512
    n_samples: int = 1
    seed: int = 0


@dataclass
class JudgeConfig:
    """LLM judge settings (see docs/plans/04-eval-tools.md, decisions 8-17)."""

    enabled: bool = True
    model: str = "claude-haiku-5-5"
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    mode: Literal["batch", "sync"] = "batch"
    max_tokens: int = 16000
    max_concurrency: int = 4  # sync mode only
    limit: Optional[int] = None  # judge only N records, spread across types (dry runs)
    max_cost_usd: float = 2.0  # projected cost above this needs --yes
    confirm_above: int = 50  # runs with at most this many records never ask
    cache_dir: str = "outputs/judge_cache"


@dataclass
class EvalConfig:
    split: Literal["val", "test"] = "test"
    validator_dir: str = "tools/mermaid_validator"
    report_reference_validity: bool = True
    judge: JudgeConfig = field(default_factory=JudgeConfig)


@dataclass
class Part1Config:
    """Structural predictor (docs/plans/structured/005-part1-predictor.md). Unused by the baseline."""

    n_queries: int = 60  # entity slots; one more query is the graph slot
    d_model: int = 512
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 2048
    dropout: float = 0.1
    label_layers: int = 2  # label decoder depth
    label_max_positions: int = 66  # prefix + 64 free-text tokens + EOS
    vocab_path: str = "deep_mermaid/graph/vocab.yaml"
    # matching cost: -cost_exist*p_exist - cost_kind*p(kind) + cost_label*(1 - cos)
    cost_exist: float = 1.0
    cost_kind: float = 1.0
    cost_label: float = 2.0
    # loss weights
    w_exist: float = 1.0
    no_object_weight: float = 0.1
    w_kind: float = 1.0
    w_attr: float = 1.0
    w_label_cos: float = 1.0
    # label-embedding loss. cos: 1 - cos to the matched gold label. nce: contrastive, each matched slot's
    # embedding must pick its own gold label out of every label in the batch (temperature label_tau),
    # so predicting the average label no longer scores well.
    label_loss: Literal["cos", "nce"] = "cos"
    label_tau: float = 0.07
    # relation labels. none: token loss only. nce: also a contrastive loss on a relation-label embedding
    # of each gold relation's pair vector (same as label_loss=nce), so relations stop sharing one label.
    rel_label_loss: Literal["none", "nce"] = "none"
    w_rel_label: float = 1.0
    w_has_label: float = 1.0  # whether an entity / relation has a label (decides what decoding writes)
    w_text: float = 1.0
    w_rel: float = 1.0
    none_weight: float = 0.2
    w_rel_attr: float = 1.0
    w_graph_attr: float = 1.0
    w_type: float = 1.0
    aux_weight: float = 1.0  # weight of each earlier decoder layer's slot losses (DETR: 1)
    label_cache_dir: str = "outputs/encoder_cache"
    exist_threshold: float = 0.5  # decoding keeps slots with p_exist above this
    # decoding: a relation when P(any relation) > link_threshold (None: argmax over none + kinds)
    link_threshold: Optional[float] = None
    merge_duplicates: bool = False  # decoding: merge entities with the same kind and label
    # decoding: an entity left with no relation gets its most likely one if P(any relation) > link_floor
    link_floor: Optional[float] = None
    text_chunk: int = 512  # label-decoder rows per checkpointed chunk in the loss (bounds activation memory)
    # ablation A3 (plan 008): false -> no pair head, no relation losses, decoding writes no relations
    predict_relations: bool = True


@dataclass
class Part2Config:
    """Renderer: gold graph -> code (docs/plans/structured/006-renderer.md). Unused by the other models.

    The decoder is the baseline's (model.d_model, n_layers, ...); the graph encoder shares its width.
    """

    enc_layers: int = 3  # graph encoder depth
    max_graph_len: int = 1024  # input positions (decision 2); longer graphs are dropped from training
    max_slots: int = 60  # entity slots <n0>..<n59>, as many as Part 1 has
    vocab_path: str = "deep_mermaid/graph/vocab.yaml"
    temperature: float = 0.0  # decoding default (decision 3): greedy
    # ablations (plan 008). use_description: the decoder also cross-attends to the frozen Qwen description
    # states (A1, A3). drop_relations: the input graph has its relations removed (A3).
    use_description: bool = False
    drop_relations: bool = False


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)
    part1: Part1Config = field(default_factory=Part1Config)
    part2: Part2Config = field(default_factory=Part2Config)
    seed: int = 42
    output_dir: str = "outputs/baseline"


# ---------------------------------------------------------------------------
# Building / coercion
# ---------------------------------------------------------------------------


def _coerce(value: Any, tp: Any, path: str) -> Any:
    """Convert a YAML/CLI value to the annotated type ``tp``, recursively."""
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)

    if tp is Any:
        return value

    # Optional[X] / Union[X, None]
    if origin in (Union, types.UnionType):
        if value is None and type(None) in args:
            return None
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) == 1:
            return _coerce(value, non_none[0], path)
        raise ConfigError(f"{path}: unsupported union type {tp}")

    if origin is Literal:
        if isinstance(value, bool):
            # YAML 1.1 turns unquoted no/off/false (yes/on/true) into bools.
            spellings = ("yes", "on", "true") if value else ("no", "off", "false")
            value = next((a for a in args if a in spellings), value)
        if value not in args:
            raise ConfigError(f"{path}: {value!r} is not one of {list(args)}")
        return value

    if dataclasses.is_dataclass(tp):
        if isinstance(tp, type) and isinstance(value, tp):
            return value
        if not isinstance(value, dict):
            raise ConfigError(f"{path}: expected a mapping, got {type(value).__name__}")
        return _build(tp, value, path)

    if origin is list:
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{path}: expected a list, got {type(value).__name__}")
        (item_tp,) = args or (Any,)
        return [_coerce(v, item_tp, f"{path}[{i}]") for i, v in enumerate(value)]

    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise ConfigError(f"{path}: expected a list, got {type(value).__name__}")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce(v, args[0], f"{path}[{i}]") for i, v in enumerate(value))
        if len(value) != len(args):
            raise ConfigError(f"{path}: expected {len(args)} items, got {len(value)}")
        return tuple(_coerce(v, a, f"{path}[{i}]") for i, (v, a) in enumerate(zip(value, args)))

    if origin is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{path}: expected a mapping, got {type(value).__name__}")
        k_tp, v_tp = args or (Any, Any)
        return {
            _coerce(k, k_tp, path): _coerce(v, v_tp, f"{path}.{k}") for k, v in value.items()
        }

    if tp is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.lower() in ("true", "false"):
            return value.lower() == "true"
        raise ConfigError(f"{path}: expected a bool, got {value!r}")

    if tp in (int, float, str):
        if isinstance(value, bool) and tp is not str:
            raise ConfigError(f"{path}: expected {tp.__name__}, got bool")
        try:
            # YAML 1.1 parses "1e-4" (no dot) as a string; float() handles it.
            out = tp(value)
        except (TypeError, ValueError) as e:
            raise ConfigError(f"{path}: expected {tp.__name__}, got {value!r}") from e
        if tp is int and isinstance(value, float) and not value.is_integer():
            raise ConfigError(f"{path}: expected int, got {value!r}")
        return out

    raise ConfigError(f"{path}: unsupported type {tp}")


def _build(cls: type, data: dict, path: str = "") -> Any:
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        where = path or "config"
        raise ConfigError(f"{where}: unknown key(s) {sorted(unknown)}; valid: {sorted(names)}")
    kwargs = {}
    for f in dataclasses.fields(cls):
        if f.name in data:
            sub = f"{path}.{f.name}" if path else f.name
            kwargs[f.name] = _coerce(data[f.name], hints[f.name], sub)
    try:
        return cls(**kwargs)
    except TypeError as e:  # missing required fields
        raise ConfigError(f"{path or 'config'}: {e}") from e


def _apply_override(tree: dict, override: str) -> None:
    if "=" not in override:
        raise ConfigError(f"override {override!r} must look like key.path=value")
    key, raw = override.split("=", 1)
    parts = key.strip().split(".")
    value = yaml.safe_load(raw) if raw.strip() else ""
    node: Any = tree
    for i, part in enumerate(parts[:-1]):
        if isinstance(node, list):
            node = node[_list_index(node, part, key)]
        else:
            node = node.setdefault(part, {})
        if not isinstance(node, (dict, list)):
            raise ConfigError(f"override {key!r}: {'.'.join(parts[: i + 1])} is not a section")
    last = parts[-1]
    if isinstance(node, list):
        node[_list_index(node, last, key)] = value
    else:
        node[last] = value


def _list_index(node: list, part: str, key: str) -> int:
    try:
        idx = int(part)
    except ValueError:
        raise ConfigError(f"override {key!r}: {part!r} must be a list index") from None
    if not 0 <= idx < len(node):
        raise ConfigError(f"override {key!r}: index {idx} out of range (list has {len(node)} items)")
    return idx


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def config_from_dict(data: dict, overrides: list[str] | None = None) -> Config:
    tree = config_to_dict(Config())  # start from defaults
    _deep_update(tree, data or {})
    for ov in overrides or []:
        _apply_override(tree, ov)
    return _build(Config, tree)


def load_config(path: str | Path, overrides: list[str] | None = None) -> Config:
    return config_from_dict(_load_yaml(Path(path)), overrides)


def _load_yaml(path: Path, seen: tuple = ()) -> dict:
    """A config file's mapping. ``base: <file>`` (relative to this file) loads that file first and
    puts this one's values on top, so an ablation config lists only what it changes (plan 008)."""
    if path.resolve() in seen:
        raise ConfigError(f"{path}: base configs form a cycle")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    base = data.pop("base", None)
    if base is None:
        return data
    tree = _load_yaml(path.parent / base, seen + (path.resolve(),))
    _deep_update(tree, data)
    return tree


def config_to_dict(cfg: Any) -> dict:
    """Plain-dict view (tuples become lists) suitable for YAML/JSON/W&B."""

    def conv(x: Any) -> Any:
        if dataclasses.is_dataclass(x) and not isinstance(x, type):
            return {f.name: conv(getattr(x, f.name)) for f in dataclasses.fields(x)}
        if isinstance(x, (list, tuple)):
            return [conv(v) for v in x]
        if isinstance(x, dict):
            return {k: conv(v) for k, v in x.items()}
        return x

    return conv(cfg)


def save_config(cfg: Config, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config_to_dict(cfg), f, sort_keys=False, allow_unicode=True)


def _deep_update(base: dict, new: dict) -> None:
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
