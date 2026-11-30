"""Structured PR 5b: Part 1 through the shared training loop, checkpoints and the overfit verdict."""

import json

import pytest
import torch

from tests.conftest import FakeTokenizer, make_tiny_model
from deep_mermaid.config import load_config
from deep_mermaid.data import build_datasets
from deep_mermaid.graph.head_vocab import HeadVocab
from deep_mermaid.graph.schema import Entity, Graph, Relation
from deep_mermaid.modeling.part1 import StructuralPredictor
from deep_mermaid.training import train
from deep_mermaid.training.checkpoint import load_best
from deep_mermaid.training.tasks import Part1Task, make_task

LETTERS = ["a", "b", "c", "d", "e"]


def fake_rows(spec, split):
    rows = []
    for x in LETTERS:
        for y in LETTERS[:4]:
            if x != y:
                g = Graph("flowchart", {"direction": "TB"},
                          [Entity("node", x, {"shape": "rect"}), Entity("node", y, {"shape": "rect"})],
                          [Relation(0, 1, "solid", "", {"head": "arrow", "both_ends": False})])
                rows.append({"prompt": f"draw {x} {y}", "output": f"graph TD\n{x} --> {y}",
                             "diagram_type": "flowchart", "graph": g.to_json()})
    return rows  # 16 rows


@pytest.fixture(autouse=True)
def _reset_accelerate():
    yield
    from accelerate.state import AcceleratorState

    AcceleratorState._reset_state(True)


def make_cfg(tmp_path, *overrides):
    base = [
        "train.batch_size=4", "train.max_steps=6", "train.warmup_steps=2", "train.eval_every=2",
        "train.gen_eval_every=6", "train.log_every=1", "train.log_with=none", "train.cache_encoder=false",
        f"train.encoder_cache_dir={tmp_path / 'cache'}", f"part1.label_cache_dir={tmp_path / 'cache'}",
        "train.mixed_precision=no", "train.lr=3e-3", "train.gen_eval_samples=4", "wandb.log_model=false",
        f"output_dir={tmp_path / 'out'}", "data.datasets.0.split_field=null",
        "part1.n_queries=4", "part1.d_model=32", "part1.n_layers=2", "part1.n_heads=4", "part1.d_ff=64",
        "part1.dropout=0.0", "part1.label_layers=1",
    ]
    return load_config("configs/part1.yaml", base + list(overrides))


def tiny_part1(cfg, hv):
    torch.manual_seed(0)
    enc = make_tiny_model().encoder  # tiny random Qwen3, hidden 32
    return StructuralPredictor(cfg.part1, hv, 64, enc.hidden_size, enc)


def test_part1_config_loads():
    cfg = load_config("configs/part1.yaml")
    assert cfg.model.arch == "part1" and cfg.data.datasets[0].graph_field == "graph"
    assert cfg.part1.n_queries == 60 and cfg.output_dir == "outputs/part1"
    assert isinstance(make_task(cfg, FakeTokenizer()), Part1Task)
    assert make_task(load_config("configs/baseline.yaml"), FakeTokenizer()).name == "baseline"


@pytest.mark.parametrize("cache", [False, True])
def test_train_part1_saves_best_with_vocab_and_reloads(tmp_path, cache):
    cfg = make_cfg(tmp_path, f"train.cache_encoder={str(cache).lower()}")
    tok = FakeTokenizer()
    ds = build_datasets(cfg, tok, row_loader=fake_rows)
    hv = HeadVocab.load(cfg.part1.vocab_path)
    model = tiny_part1(cfg, hv)
    # no task passed with the cache on: train() must pick Part1Task from model.arch
    task = None if cache else Part1Task(cfg, tok, hv)
    res = train(cfg, model, tok, {"train": ds["train"], "val": ds["val"]}, run_dir=tmp_path / "run",
                cpu=True, task=task)
    assert res.last_step == 6 and res.best_step is not None and len(res.val_history) == 3
    assert set(res.gen_metrics["overall"]) == {"n", "graph_exact", "type_acc", "entity_f1", "relation_f1",
                                               "rel_label_acc", "rel_label_repeat"}
    best = res.best_dir
    assert json.loads((best / "meta.json").read_text())["step"] == res.best_step
    assert HeadVocab.load(best / "graph_vocab.yaml").types == hv.types
    assert HeadVocab.load(tmp_path / "run" / "last" / "graph_vocab.yaml").raw == hv.raw  # for --resume
    assert list((tmp_path / "cache").glob("labels-*.pt"))  # label embeddings cached
    fresh = tiny_part1(cfg, hv)
    load_best(best, model=fresh)
    sd = model.trainable_state_dict()
    assert all(torch.equal(v, fresh.trainable_state_dict()[k]) for k, v in sd.items())


@pytest.mark.parametrize("label_loss,rel_label_loss", [("cos", "none"), ("nce", "nce")])
def test_part1_overfit_through_train(tmp_path, label_loss, rel_label_loss):
    """The --overfit verdict on 8 rows: every graph exact, through train() and the graph check."""
    import importlib

    cfg = make_cfg(tmp_path, "train.max_steps=300", "train.warmup_steps=10", "train.eval_every=100",
                   "train.gen_eval_every=300", "train.log_every=100", "train.batch_size=8",
                   f"part1.label_loss={label_loss}", f"part1.rel_label_loss={rel_label_loss}")
    tok = FakeTokenizer()
    ds = build_datasets(cfg, tok, row_loader=fake_rows)
    sub = importlib.import_module("scripts.train").overfit_subset(ds["train"], 8, seed=0)
    hv = HeadVocab.load(cfg.part1.vocab_path)
    task = Part1Task(cfg, tok, hv)
    res = train(cfg, tiny_part1(cfg, hv), tok, {"train": sub, "val": sub}, run_dir=tmp_path / "run",
                overfit=True, cpu=True, task=task)
    ok, msg = task.overfit_verdict(res)
    assert ok, msg


def test_val_loss_averages_each_part_over_the_batches_that_had_it():
    from types import SimpleNamespace

    from deep_mermaid.training.part1_eval import part1_val_loss

    class Stub(torch.nn.Module):
        def forward(self, batch, type_ids=None, criterion=None):
            parts = {"exist": torch.tensor(1.0)}
            if batch.has_labels:
                parts["label_cos"] = torch.tensor(0.4)
            return SimpleNamespace(loss=torch.tensor(2.0), parts=parts)

    class B(SimpleNamespace):
        def __len__(self):
            return self.n

    loader = [B(type_ids=None, has_labels=True, n=2), B(type_ids=None, has_labels=False, n=6)]
    v = part1_val_loss(Stub(), loader, crit=None)
    assert v["loss"] == 2.0 and v["exist"] == 1.0
    assert v["label_cos"] == pytest.approx(0.4)  # not 0.4 * 2/8
    assert "kind" not in v  # never reported


def test_part1_cache_needs_an_encoder(tmp_path):
    cfg = make_cfg(tmp_path, "train.cache_encoder=true")
    tok = FakeTokenizer()
    ds = build_datasets(cfg, tok, row_loader=fake_rows)
    hv = HeadVocab.load(cfg.part1.vocab_path)
    model = StructuralPredictor(cfg.part1, hv, 64, 32, encoder=None)
    with pytest.raises(ValueError, match="needs the frozen encoder"):
        Part1Task(cfg, tok, hv).prepare(model, ds, accelerator=None)
