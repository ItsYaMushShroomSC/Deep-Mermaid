"""Training loop, evaluation, checkpoints, encoder cache and W&B uploads (docs/plans/05-train.md).

Everything runs on CPU with the tiny model and FakeTokenizer from conftest.py.
"""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tests.conftest import FakeTokenizer, make_tiny_model
from deep_mermaid.config import load_config
from deep_mermaid.contracts import IGNORE_INDEX
from deep_mermaid.data import build_datasets
from deep_mermaid.data.collate import Collator
from deep_mermaid.training import (
    BestUploader, CachedDataset, build_or_load, cache_key, gen_eval, load_best, pick_gen_subset,
    prune_artifact_versions, train, val_loss, warmup_cosine,
)
from deep_mermaid.training import loop as loop_mod

LETTERS = ["a", "b", "c", "d", "e"]


def fake_rows(spec, split):
    rows = []
    for kind, code in (("flow", "graph {x} --> {y}"), ("seq", "sequenceDiagram {x} ->> {y}")):
        for x in LETTERS:
            for y in LETTERS[:4]:
                if x != y:
                    rows.append({"prompt": f"draw {kind} {x} {y}", "output": code.format(x=x, y=y),
                                 "diagram_type": "flowchart" if kind == "flow" else "sequenceDiagram"})
    return rows  # 2 x 16 = 32 unique pairs


@pytest.fixture(autouse=True)
def _reset_accelerate():
    yield
    from accelerate.state import AcceleratorState

    AcceleratorState._reset_state(True)


def make_cfg(tmp_path, *overrides):
    base = [
        "train.batch_size=4", "train.max_steps=6", "train.warmup_steps=2", "train.eval_every=2",
        "train.gen_eval_every=1000", "train.log_every=1", "train.log_with=none", "train.cache_encoder=false",
        f"train.encoder_cache_dir={tmp_path / 'cache'}", "train.mixed_precision=no", "train.lr=3e-3",
        "train.gen_eval_samples=4", "wandb.log_model=false", f"eval.validator_dir={tmp_path / 'no-validator'}",
        f"output_dir={tmp_path / 'out'}", "generation.max_new_tokens=16", "data.max_tgt_len=30",
        "data.datasets.0.split_field=null",  # fake_rows have no split column; use the seeded split
    ]
    return load_config("configs/baseline.yaml", base + list(overrides))


@pytest.fixture
def setup(tmp_path):
    tok = FakeTokenizer()
    cfg = make_cfg(tmp_path)
    ds = build_datasets(cfg, tok, row_loader=fake_rows)
    return cfg, tok, ds


def run(cfg, tok, ds, tmp_path, model=None, **kw):
    model = model or make_tiny_model(dropout=0.0)
    return model, train(cfg, model, tok, {"train": ds["train"], "val": ds["val"]},
                        run_dir=tmp_path / "run", cpu=True, **kw)


# ---------------------------------------------------------------- schedule

def test_warmup_cosine_shape():
    assert warmup_cosine(0, 10, 110) == 0.0
    assert warmup_cosine(10, 10, 110) == pytest.approx(1.0)
    assert warmup_cosine(60, 10, 110) == pytest.approx(0.5)
    assert warmup_cosine(110, 10, 110) == pytest.approx(0.0, abs=1e-12)
    assert warmup_cosine(500, 10, 110) == pytest.approx(0.0, abs=1e-12)


def test_steps_count_optimizer_updates_with_grad_accum(tmp_path):
    cfg = make_cfg(tmp_path, "train.grad_accum=2", "train.max_steps=5", "train.eval_every=5")
    tok = FakeTokenizer()
    ds = build_datasets(cfg, tok, row_loader=fake_rows)
    _, res = run(cfg, tok, ds, tmp_path)
    assert res.last_step == 5
    blob = torch.load(tmp_path / "run" / "last" / "train_state.pt", weights_only=False)
    assert blob["scheduler"]["last_epoch"] == 5                      # one scheduler step per update, not per batch
    assert blob["scheduler"]["_last_lr"][0] == pytest.approx(0.0, abs=1e-12)   # cosine ends at max_steps


# ---------------------------------------------------------------- val loss

def test_val_loss_is_token_weighted_and_batch_size_independent(setup):
    cfg, tok, ds = setup
    model = make_tiny_model().eval()
    items = [ds["val"][i] for i in range(len(ds["val"]))]
    full = Collator(ds["val"].specials)(items)
    with torch.no_grad():
        logits = model(full, return_logits=True).logits
    ref = F.cross_entropy(logits.flatten(0, 1), full.labels.flatten(), ignore_index=IGNORE_INDEX).item()
    for bs in (1, 2, len(items)):
        loader = torch.utils.data.DataLoader(ds["val"], batch_size=bs, collate_fn=Collator(ds["val"].specials))
        out = val_loss(model, loader)
        assert out["loss"] == pytest.approx(ref, rel=1e-5)
        assert out["ppl"] == pytest.approx(math.exp(ref), rel=1e-5)
        assert out["n_tokens"] == int((full.labels != IGNORE_INDEX).sum())


# ---------------------------------------------------------------- the loop

def test_training_lowers_loss_keeps_encoder_and_saves_best(setup, tmp_path):
    cfg, tok, ds = setup
    cfg.train.max_steps = 30
    cfg.train.eval_every = 10
    model = make_tiny_model(dropout=0.0)
    enc_before = {k: v.clone() for k, v in model.encoder.state_dict().items()}
    with torch.no_grad():
        start = val_loss(model.eval(), torch.utils.data.DataLoader(
            ds["val"], batch_size=4, collate_fn=Collator(ds["val"].specials)))["loss"]
    _, res = run(cfg, tok, ds, tmp_path, model=model)

    assert res.last_step == 30 and res.best_val_loss < start
    assert all(torch.equal(v, enc_before[k]) for k, v in model.encoder.state_dict().items())
    best = tmp_path / "run" / "best"
    assert {p.name for p in best.iterdir()} == {"model.safetensors", "config.yaml", "meta.json"}
    assert json.loads((best / "meta.json").read_text())["step"] == res.best_step

    # Loss is still falling at step 30, so best/ holds the final weights: a fresh model
    # (different random decoder init) loaded from best/ must reproduce the trained model exactly.
    assert res.best_step == 30
    fresh, _, meta = load_best(best, model=make_tiny_model(seed=0, dropout=0.0))
    b = Collator(ds["val"].specials)([ds["val"][i] for i in range(4)])
    with torch.no_grad():
        assert torch.equal(fresh.eval()(b, return_logits=True).logits, model.eval()(b, return_logits=True).logits)
    assert meta["step"] == 30


def test_no_early_stopping_runs_to_max_steps(setup, tmp_path):
    cfg, tok, ds = setup
    cfg.train.lr = 0.0                       # val loss can't improve after the first eval
    _, res = run(cfg, tok, ds, tmp_path)
    assert res.last_step == cfg.train.max_steps
    assert [s for s, _ in res.val_history] == [2, 4, 6]
    assert res.best_step == 2
    assert res.best_val_loss == min(v for _, v in res.val_history)


def test_resume_continues_step_schedule_and_best(setup, tmp_path):
    cfg, tok, ds = setup
    cfg.train.max_steps = 8
    model, first = run(cfg, tok, ds, tmp_path, stop_at=4)
    assert first.last_step == 4
    last = tmp_path / "run" / "last"
    from safetensors.torch import load_file

    assert not any(k.startswith("encoder.") for k in load_file(last / "model.safetensors"))
    _, res = run(cfg, tok, ds, tmp_path, resume=True)
    assert res.last_step == 8
    assert [s for s, _ in res.val_history] == [2, 4, 6, 8]           # history carried over
    assert res.val_history[:2] == first.val_history
    blob = torch.load(last / "train_state.pt", weights_only=False)
    assert blob["scheduler"]["last_epoch"] == 8


def test_wandb_resume_kwargs_reuse_the_run_id(tmp_path):
    cfg = make_cfg(tmp_path)
    kw = loop_mod.wandb_init_kwargs(cfg, tmp_path / "r", "abc123")
    assert kw["id"] == "abc123" and kw["resume"] == "allow"
    assert "id" not in loop_mod.wandb_init_kwargs(cfg, tmp_path / "r", None)


# ---------------------------------------------------------------- encoder cache

def test_cached_training_matches_uncached(setup, tmp_path):
    cfg, tok, ds = setup
    model = make_tiny_model(dropout=0.0)
    cache = build_or_load(model.encoder, {"train": ds["train"]}, cfg, "fake", "cpu")
    items = [ds["train"][i] for i in range(6)]
    cached_items = [CachedDataset(ds["train"], cache["train"])[i] for i in range(6)]
    collate = Collator(ds["train"].specials)
    plain, cached = collate(items), collate(cached_items)
    assert cached.memory.shape[:2] == cached.src_ids.shape
    assert torch.all(cached.memory[cached.src_mask == 0] == 0)       # padding rows are zeros
    cached.validate()

    losses, grads = [], []
    for b in (plain, cached):
        model.zero_grad()
        out = model(b)
        out.loss.backward()
        losses.append(out.loss.item())
        grads.append([p.grad.clone() for p in model.parameters() if p.requires_grad])
    assert losses[0] == pytest.approx(losses[1], abs=1e-6)
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(*grads))


def test_cache_reused_and_key_changes(setup, tmp_path, monkeypatch):
    cfg, tok, ds = setup
    model = make_tiny_model()
    first = build_or_load(model.encoder, {"val": ds["val"]}, cfg, "fake", "cpu")
    assert len(list((tmp_path / "cache").glob("encoder-*.pt"))) == 1
    monkeypatch.setattr("deep_mermaid.training.encoder_cache._encode_all",
                        lambda *a, **k: pytest.fail("cache should have been loaded from disk"))
    second = build_or_load(model.encoder, {"val": ds["val"]}, cfg, "fake", "cpu")
    assert all(torch.equal(a, b) for a, b in zip(first["val"], second["val"]))

    srcs = {"val": [it["src_ids"] for it in ds["val"]]}
    k = cache_key(cfg, "fake", torch.float32, srcs)
    cfg2 = make_cfg(tmp_path, "data.instruct_prefix=Other:")
    assert cache_key(cfg2, "fake", torch.float32, srcs) != k
    changed = {"val": [list(s) for s in srcs["val"]]}
    changed["val"][0][0] += 1
    assert cache_key(cfg, "fake", torch.float32, changed) != k
    assert cache_key(cfg, "fake", torch.bfloat16, srcs) != k


def test_training_with_cache_end_to_end(setup, tmp_path):
    cfg, tok, ds = setup
    cfg.train.cache_encoder = True
    _, res = run(cfg, tok, ds, tmp_path)
    assert res.last_step == 6 and len(list((tmp_path / "cache").glob("encoder-*.pt"))) == 1


# ---------------------------------------------------------------- generation check

def test_gen_subset_stratified_and_deterministic():
    exs = [{"diagram_type": "flowchart"}] * 80 + [{"diagram_type": "mindmap"}] * 6 + [{"diagram_type": "gantt"}] * 14
    idx = pick_gen_subset(exs, 20, seed=0)
    assert idx == pick_gen_subset(exs, 20, seed=0) and idx != pick_gen_subset(exs, 20, seed=1)
    types = [exs[i]["diagram_type"] for i in idx]
    assert types.count("mindmap") == 5 and types.count("gantt") == 5      # at least 5 per type
    assert types.count("flowchart") == 16                                  # proportional
    assert pick_gen_subset(exs, 1000, seed=0) == list(range(100))


def test_gen_eval_metrics_without_validator(setup, tmp_path, caplog):
    cfg, tok, ds = setup
    model = make_tiny_model()
    idx = list(range(len(ds["val"])))
    metrics, samples = gen_eval(model, ds["val"], idx, tok, cfg.generation,
                                validator_dir=str(tmp_path / "missing"), device="cpu")
    assert {"bleu", "chrf", "exact_match", "type_acc", "n"} <= set(metrics["overall"])
    assert "validity" not in metrics["overall"]
    assert "skipping validity" in caplog.text
    assert samples and {"prompt", "reference", "prediction", "valid"} <= set(samples[0])


def test_overfit_through_train_reproduces_targets(tmp_path):
    cfg = make_cfg(tmp_path, "train.max_steps=300", "train.warmup_steps=10", "train.eval_every=100",
                   "train.gen_eval_every=300", "train.log_every=100", "train.batch_size=8")
    tok = FakeTokenizer()
    ds = build_datasets(cfg, tok, row_loader=fake_rows)
    import importlib

    sub = importlib.import_module("scripts.train").overfit_subset(ds["train"], 8, seed=0)
    model = make_tiny_model(dropout=0.0)
    res = train(cfg, model, tok, {"train": sub, "val": sub}, run_dir=tmp_path / "run", overfit=True, cpu=True)
    assert res.val_history[-1][1] < 0.05
    assert res.gen_metrics["overall"]["exact_match"] == 1.0


# ---------------------------------------------------------------- W&B uploads

class FakeArtifactVersion:
    def __init__(self, aliases):
        self.aliases, self.deleted = aliases, False

    def delete(self, delete_aliases=False):
        self.deleted = True


class FakeRun:
    id, entity, project = "run1", "team", "deep-mermaid"

    def __init__(self):
        self.logged = []

    def log_artifact(self, artifact, aliases):
        self.logged.append((artifact.name, list(aliases)))
        return SimpleNamespace(wait=lambda: None)


def _best_dir(tmp_path, step):
    d = tmp_path / "best"
    d.mkdir(exist_ok=True)
    (d / "meta.json").write_text(json.dumps({"step": step}))
    (d / "model.safetensors").write_bytes(b"x")
    return d


def test_uploader_rate_limit_and_final_upload(tmp_path):
    fake = FakeRun()
    up = BestUploader(fake, "model-run1", every=2000, aliases=["best"])
    d = _best_dir(tmp_path, 500)
    assert up.maybe_upload(d, best_step=500, step=500)              # first improvement: upload
    assert not up.maybe_upload(d, best_step=1000, step=1000)        # improved, but < 2000 steps later
    assert not up.maybe_upload(d, best_step=1000, step=1500)
    assert up.maybe_upload(d, best_step=2500, step=2500)            # 2000 steps later: upload
    assert not up.maybe_upload(d, best_step=2500, step=4500)        # no new best: nothing to upload
    assert up.maybe_upload(d, best_step=3000, step=3500, force=True)   # final upload ignores the limit
    assert not up.maybe_upload(d, best_step=3000, step=3500, force=True)  # unchanged since last upload
    assert [a for _, a in fake.logged] == [["best", "step-500"], ["best", "step-2500"], ["best", "step-3000"]]


def test_final_upload_after_exception_in_loop(setup, tmp_path, monkeypatch):
    cfg, tok, ds = setup
    cfg.wandb.log_model = True
    cfg.wandb.upload_every = 100
    cfg.wandb.keep_old_versions = True
    calls = {"n": 0}
    from deep_mermaid.training import evaluation

    real = evaluation.val_loss

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("boom")
        out = real(*a, **k)
        out["loss"] = 10.0 - calls["n"]          # always a new best
        return out

    monkeypatch.setattr(evaluation, "val_loss", flaky)  # BaselineTask looks it up at call time
    fake = FakeRun()
    with pytest.raises(RuntimeError, match="boom"):
        run(cfg, tok, ds, tmp_path, wandb_run=fake)
    # step 2: first best -> uploaded; step 4: new best within upload_every -> deferred;
    # exception at step 6 -> the final upload sends the step-4 best.
    assert [a for _, a in fake.logged] == [["best", "step-2"], ["best", "step-4"]]


def test_prune_deletes_only_superseded_versions():
    versions = [FakeArtifactVersion(["step-500"]), FakeArtifactVersion(["best", "step-2500"]),
                FakeArtifactVersion([])]
    api = SimpleNamespace(artifacts=lambda type_name, path: versions)
    assert prune_artifact_versions(FakeRun(), "model-run1", api=api) == 2
    assert [v.deleted for v in versions] == [True, False, True]


def test_keep_old_versions_skips_pruning(tmp_path):
    called = []
    api = SimpleNamespace(artifacts=lambda *a: called.append(a) or [])
    up = BestUploader(FakeRun(), "model-run1", every=1, aliases=["best"])
    up.maybe_upload(_best_dir(tmp_path, 1), best_step=1, step=1)
    up.finish(keep_old_versions=True, api=api)
    assert called == []
    up.finish(keep_old_versions=False, api=api)
    assert len(called) == 1


# ---------------------------------------------------------------- scripts/train.py

def test_dataset_subset_keeps_items_and_examples_aligned(setup):
    _, _, ds = setup
    train_ds = ds["train"]
    n = len(train_ds)
    sub = train_ds.subset([3, 0, 5])
    assert len(sub) == 3 and len(train_ds) == n                       # original untouched
    assert [sub[i] for i in range(3)] == [train_ds[3], train_ds[0], train_ds[5]]
    assert sub.examples == [train_ds.examples[3], train_ds.examples[0], train_ds.examples[5]]
    assert sub.specials == train_ds.specials and sub.split == train_ds.split


def test_resume_of_overfit_run_reuses_its_mode(tmp_path):
    from argparse import Namespace

    from scripts.train import resolve_run

    new = Namespace(config="configs/baseline.yaml", overfit=8, resume=None,
                    overrides=[f"output_dir={tmp_path}", "wandb.run_name=r1"])
    cfg, run_dir, overfit = resolve_run(new)
    assert overfit == 8 and run_dir == tmp_path / "r1"
    assert cfg.train.max_steps == 1000 and cfg.model.dropout == 0.0 and "overfit" in cfg.wandb.tags
    from deep_mermaid.config import save_config

    save_config(cfg, run_dir / "config.yaml")                         # train() writes this

    resumed = Namespace(config="configs/baseline.yaml", overfit=None, resume=run_dir, overrides=[])
    cfg2, run_dir2, overfit2 = resolve_run(resumed)
    assert overfit2 == 8 and run_dir2 == run_dir and cfg2.train.max_steps == 1000

    with pytest.raises(SystemExit, match="--resume"):
        resolve_run(Namespace(config="configs/baseline.yaml", overfit=4, resume=run_dir, overrides=[]))

    full = Namespace(config="configs/baseline.yaml", overfit=None, resume=None,
                     overrides=[f"output_dir={tmp_path}", "wandb.run_name=r2"])
    _, run_dir3, _ = resolve_run(full)
    save_config(load_config("configs/baseline.yaml"), run_dir3 / "config.yaml")
    assert resolve_run(Namespace(config="x", overfit=None, resume=run_dir3, overrides=[]))[2] is None
