from pathlib import Path

import pytest
import yaml

from deep_mermaid.config import (
    Config,
    ConfigError,
    DatasetSpec,
    config_from_dict,
    config_to_dict,
    load_config,
    save_config,
)

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "configs" / "baseline.yaml"


def test_baseline_yaml_loads():
    cfg = load_config(BASELINE)
    assert isinstance(cfg, Config)
    (ds,) = cfg.data.datasets
    assert isinstance(ds, DatasetSpec)
    assert ds.name == "Deep-Mermaid-SCJ/MermaidDatasetFixed"
    assert (ds.text_field, ds.code_field, ds.type_field) == ("prompt", "output", "diagram_type")
    assert ds.splits == {"train": "train", "val": None, "test": None}
    assert cfg.data.split_ratios == (0.8, 0.1, 0.1)
    assert cfg.data.include_types == [
        "flowchart", "sequenceDiagram", "classDiagram", "erDiagram",
        "stateDiagram", "gantt", "mindmap",
    ]
    assert cfg.data.instruct_prefix.endswith("\nQuery:")
    assert cfg.data.split_seed == 0
    assert ds.revision == "b46b187aef7e91f78573c97b6b40bc9ce0d3abbb"  # tag v10
    assert ds.split_field == "split"
    assert cfg.train.lr == pytest.approx(3e-4) and isinstance(cfg.train.lr, float)
    assert cfg.train.betas == (0.9, 0.98)
    assert cfg.train.log_with == "wandb"
    assert cfg.wandb.log_model is True
    assert cfg.model.encoder_name == "Qwen/Qwen3-Embedding-0.6B"


def test_yaml_matches_dataclass_defaults():
    """baseline.yaml should restate the defaults (except the dataset list)."""
    cfg = load_config(BASELINE)
    d = config_to_dict(cfg)
    defaults = config_to_dict(Config())
    d["data"].pop("datasets"); defaults["data"].pop("datasets")
    d["data"].pop("include_types"); defaults["data"].pop("include_types")
    assert d == defaults


def test_overrides_are_cast():
    cfg = load_config(BASELINE, [
        "train.lr=1e-4",          # YAML reads this as a str; must become float
        "model.n_layers=4",
        "train.mixed_precision=no",
        "wandb.entity=my-team",
        "generation.top_p=0.9",
        "train.betas=[0.9,0.95]",
        "data.datasets.0.text_field=description",
        "data.include_types=null",
    ])
    assert cfg.train.lr == pytest.approx(1e-4) and isinstance(cfg.train.lr, float)
    assert cfg.model.n_layers == 4
    assert cfg.train.mixed_precision == "no"
    assert cfg.wandb.entity == "my-team"
    assert cfg.generation.top_p == pytest.approx(0.9)
    assert cfg.train.betas == (0.9, 0.95)
    assert cfg.data.datasets[0].text_field == "description"
    assert cfg.data.include_types is None


@pytest.mark.parametrize("bad", [
    {"trian": {"lr": 1.0}},                     # unknown top-level section
    {"train": {"learning_rate": 1.0}},          # unknown field
    {"data": {"datasets": [{"name": "x", "text_field": "a", "code_field": "b", "foo": 1}]}},
])
def test_unknown_keys_raise(bad):
    with pytest.raises(ConfigError, match="unknown key"):
        config_from_dict(bad)


@pytest.mark.parametrize("override", [
    "train.batch_size=abc",
    "train.log_with=mlflow",
    "train.gradient_checkpointing=maybe",
    "model.n_layers=2.5",
    "train.nope=1",
    "data.datasets.5.name=x",       # list index out of range
    "data.datasets.first.name=x",   # non-integer list index
    "data.datasets.-1.name=x",      # negative index
])
def test_bad_overrides_raise(override):
    with pytest.raises(ConfigError):
        load_config(BASELINE, [override])


def test_missing_required_dataset_field_raises():
    with pytest.raises(ConfigError):
        config_from_dict({"data": {"datasets": [{"name": "x", "text_field": "a"}]}})


def test_config_to_dict_round_trips(tmp_path):
    cfg = load_config(BASELINE, ["train.lr=5e-4"])
    assert config_from_dict(config_to_dict(cfg)) == cfg

    out = tmp_path / "resolved.yaml"
    save_config(cfg, out)
    assert load_config(out) == cfg
    assert isinstance(yaml.safe_load(out.read_text())["train"]["betas"], list)


def test_judge_config_defaults_and_overrides():
    cfg = load_config(BASELINE)
    j = cfg.eval.judge
    assert (j.model, j.effort, j.mode) == ("claude-haiku-5-5", "medium", "batch")
    assert j.max_cost_usd == 2.0 and j.limit is None
    cfg = load_config(BASELINE, ["eval.judge.model=claude-sonnet-5-5", "eval.judge.effort=low",
                                 "eval.judge.limit=10"])
    assert (cfg.eval.judge.model, cfg.eval.judge.effort, cfg.eval.judge.limit) == ("claude-sonnet-5-5", "low", 10)


def test_judge_config_rejects_bad_values():
    with pytest.raises(ConfigError):
        load_config(BASELINE, ["eval.judge.effort=medum"])
    with pytest.raises(ConfigError):
        load_config(BASELINE, ["eval.judge.mode=stream"])
    with pytest.raises(ConfigError):
        load_config(BASELINE, ["eval.judge.modle=claude-haiku-5-5"])
