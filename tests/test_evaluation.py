"""Final evaluation: checkpoints, predictions, metrics, judge wiring, W&B (docs/plans/06-evaluate.md).

CPU only: tiny model, FakeTokenizer, fake judge / W&B objects. No network.
"""

import json
import os
from types import SimpleNamespace

import pytest
import torch

from tests.conftest import FakeTokenizer, make_tiny_model
from tests.test_training import fake_rows, make_cfg
from deep_mermaid.data import build_datasets
from deep_mermaid.eval.judge import CostEstimate, Judgment
from deep_mermaid.eval.judge_prompt import JudgeScores
from deep_mermaid.eval.mermaid_validity import ValidatorError
from deep_mermaid.evaluation import (
    evaluate, generate_predictions, load_checkpoint, log_to_wandb, mean_metrics, output_tag, summary_keys,
)
from deep_mermaid.eval.metrics import compute_metrics
from deep_mermaid.training import save_best, train


@pytest.fixture(autouse=True)
def _reset_accelerate():
    yield
    from accelerate.state import AcceleratorState

    AcceleratorState._reset_state(True)


@pytest.fixture
def setup(tmp_path):
    tok = FakeTokenizer()
    cfg = make_cfg(tmp_path)
    ds = build_datasets(cfg, tok, row_loader=fake_rows)
    return cfg, tok, ds


@pytest.fixture(scope="module")
def memorized(tmp_path_factory):
    """Tiny model trained (through PR 5's train()) to memorize 8 train examples."""
    tmp = tmp_path_factory.mktemp("mem")
    cfg = make_cfg(tmp, "train.max_steps=300", "train.warmup_steps=10", "train.eval_every=300",
                   "train.gen_eval_every=1000", "train.log_every=100", "train.batch_size=8")
    tok = FakeTokenizer()
    ds = build_datasets(cfg, tok, row_loader=fake_rows)
    sub = ds["train"].subset(list(range(8)))
    model = make_tiny_model(dropout=0.0)
    train(cfg, model, tok, {"train": sub, "val": sub}, run_dir=tmp / "run", cpu=True)
    from accelerate.state import AcceleratorState

    AcceleratorState._reset_state(True)
    return cfg, tok, sub, model.eval()


class FakeJudge:
    def __init__(self, overall=4):
        self.overall, self.calls = overall, 0

    def judge(self, records, rejudge_errors=False):
        self.calls += 1
        s = JudgeScores(reasons="ok", completeness=4, relations=3, type_fit=5, overall=self.overall)
        return [Judgment(id=r["id"], scores=s, error=None, model="fake") for r in records]


# ---------------------------------------------------------------- predictions

def test_predictions_shape_determinism_and_samples(setup):
    cfg, tok, ds = setup
    model = make_tiny_model().eval()
    val = ds["val"]
    recs = generate_predictions(model, val, tok, cfg.generation, device="cpu")
    assert len(recs) == len(val)
    assert set(recs[0]) == {"id", "sample", "text", "ref", "pred", "diagram_type", "source"}
    assert [r["id"] for r in recs] == [ex["id"] for ex in val.examples]
    assert generate_predictions(model, val, tok, cfg.generation, device="cpu") == recs   # same seed, same output
    cfg.generation.seed = 1
    assert [r["pred"] for r in generate_predictions(model, val, tok, cfg.generation, device="cpu")] != \
        [r["pred"] for r in recs]
    cfg.generation.n_samples = 2
    two = generate_predictions(model, val, tok, cfg.generation, device="cpu")
    assert len(two) == 2 * len(val) and {r["sample"] for r in two} == {0, 1}


def test_output_tags_separate_greedy_sampled_and_limited(setup):
    cfg, _, _ = setup
    sampled = output_tag(cfg.generation)
    cfg.generation.temperature = 0
    greedy = output_tag(cfg.generation)
    assert sampled == "t1.0-s0" and greedy == "t0.0-s0"
    cfg.generation.n_samples = 3
    assert output_tag(cfg.generation, limit=50) == "t0.0-s0-n3-limit50"


# ---------------------------------------------------------------- metrics + files

def test_evaluate_memorized_model_scores_perfectly(memorized, tmp_path):
    cfg, tok, sub, model = memorized
    cfg.generation.temperature = 0.0
    m = evaluate(model, cfg, sub, tok, out_dir=tmp_path / "ev", validate=False, judge=False, device="cpu",
                 out=lambda s: None)
    assert m["metrics"]["overall"]["exact_match"] == 1.0
    assert m["metrics"]["overall"]["type_acc"] == 1.0
    assert m["loss"] < 0.1 and m["n"] == 8
    on_disk = json.loads((tmp_path / "ev" / "metrics.json").read_text())
    assert {"loss", "ppl", "metrics", "generation", "split", "checkpoint"} <= set(on_disk)
    assert {"overall", "per_type", "confusion"} <= set(on_disk["metrics"])
    lines = (tmp_path / "ev" / "predictions.jsonl").read_text().splitlines()
    assert len(lines) == 8 and "pred_type" in json.loads(lines[0])


def test_multi_sample_metrics_are_means(setup, tmp_path):
    cfg, tok, ds = setup
    cfg.generation.n_samples = 2
    model = make_tiny_model().eval()
    m = evaluate(model, cfg, ds["val"], tok, out_dir=tmp_path / "ev", validate=False, judge=False,
                 device="cpu", out=lambda s: None)
    recs = [json.loads(line) for line in (tmp_path / "ev" / "predictions.jsonl").read_text().splitlines()]
    n = len(ds["val"])
    refs = [ex["code"] for ex in ds["val"].examples]
    types = [ex["diagram_type"] for ex in ds["val"].examples]
    per = [compute_metrics([r["pred"] for r in recs[k * n:(k + 1) * n]], refs, types) for k in range(2)]
    for key in ("bleu", "chrf", "exact_match", "type_acc"):
        assert m["metrics"]["overall"][key] == pytest.approx((per[0]["overall"][key] + per[1]["overall"][key]) / 2)
    assert "sample_spread" in m and set(m["sample_spread"]["bleu"]) == {"min", "max"}
    assert mean_metrics([per[0]]) is per[0]


def test_missing_validator_is_an_error_unless_disabled(setup, tmp_path):
    cfg, tok, ds = setup                       # make_cfg points eval.validator_dir at a missing folder
    with pytest.raises(ValidatorError):
        evaluate(make_tiny_model(), cfg, ds["val"], tok, out_dir=tmp_path / "ev", validate=True, judge=False,
                 device="cpu", out=lambda s: None)


def test_limit_evaluates_a_stratified_subset(setup, tmp_path):
    cfg, tok, ds = setup
    m = evaluate(make_tiny_model(), cfg, ds["train"], tok, out_dir=tmp_path / "ev", validate=False,
                 judge=False, limit=10, device="cpu", out=lambda s: None)
    assert m["n"] <= 12 and set(m["metrics"]["per_type"]) == {"flowchart", "sequenceDiagram"}


# ---------------------------------------------------------------- judge wiring

def test_judge_scores_land_in_metrics(setup, tmp_path):
    cfg, tok, ds = setup
    fake = FakeJudge(overall=4)
    m = evaluate(make_tiny_model(), cfg, ds["val"], tok, out_dir=tmp_path / "ev", validate=False, judge=True,
                 judge_impl=fake, device="cpu", out=lambda s: None)
    assert fake.calls == 1 and m["judge_status"] == "ok"
    assert m["judge"]["overall"]["overall"] == 4 and m["judge"]["model"] == cfg.eval.judge.model
    js = json.loads((tmp_path / "ev" / "judgments.json").read_text())
    assert len(js) == len(ds["val"]) and js[0]["sample"] == 0 and js[0]["scores"]["overall"] == 4


def test_no_credentials_skips_judge_without_crashing(setup, tmp_path, monkeypatch):
    cfg, tok, ds = setup

    def no_creds(*a, **k):
        raise TypeError('Could not resolve authentication method. Expected either api_key or auth_token to be set.')

    monkeypatch.setattr("deep_mermaid.eval.judge.ClaudeJudge", no_creds)
    notes = []
    m = evaluate(make_tiny_model(), cfg, ds["val"], tok, out_dir=tmp_path / "ev", validate=False, judge=True,
                 device="cpu", out=notes.append)
    assert m["judge_status"] == "no_credentials" and "judge" not in m
    assert any("judge.py --predictions" in s for s in notes)
    assert (tmp_path / "ev" / "metrics.json").exists()


def test_cost_guard_stops_over_budget_judge(setup, tmp_path):
    cfg, tok, ds = setup
    cfg.eval.judge.confirm_above = 0

    class Pricey(FakeJudge):
        def estimate_cost(self, records, rejudge_errors=False):
            return CostEstimate(model="m", mode="batch", n_records=len(records), n_cached=0, n_local=0,
                                n_to_send=len(records), avg_input_tokens=1000.0, input_usd=50.0,
                                low_usd=50.0, high_usd=100.0)

    j = Pricey()
    m = evaluate(make_tiny_model(), cfg, ds["val"], tok, out_dir=tmp_path / "a", validate=False, judge=True,
                 judge_impl=j, device="cpu", out=lambda s: None)
    assert m["judge_status"] == "over_budget" and j.calls == 0
    m = evaluate(make_tiny_model(), cfg, ds["val"], tok, out_dir=tmp_path / "b", validate=False, judge=True,
                 judge_impl=j, yes=True, device="cpu", out=lambda s: None)
    assert m["judge_status"] == "ok" and j.calls == 1


# ---------------------------------------------------------------- checkpoints

def _write_best(path, cfg, step, run_id="r1"):
    save_best(make_tiny_model(seed=step), cfg, path, {"step": step, "val_loss": 1.0, "run_id": run_id})


def test_load_checkpoint_local_run_dir_and_newest(setup, tmp_path):
    cfg, _, _ = setup
    _write_best(tmp_path / "runs" / "old" / "best", cfg, 1)
    _write_best(tmp_path / "runs" / "new" / "best", cfg, 2)
    os.utime(tmp_path / "runs" / "old" / "best" / "meta.json", (1, 1))
    _, _, meta, d = load_checkpoint(None, output_dir=tmp_path / "runs", model=make_tiny_model())
    assert meta["step"] == 2 and d == tmp_path / "runs" / "new" / "best"
    _, _, meta, d = load_checkpoint(tmp_path / "runs" / "old", model=make_tiny_model())   # run dir -> best/
    assert meta["step"] == 1 and d.name == "best"
    with pytest.raises(FileNotFoundError):
        load_checkpoint(None, output_dir=tmp_path / "nothing", model=make_tiny_model())


def test_load_checkpoint_from_wandb_artifact(setup, tmp_path, monkeypatch):
    cfg, _, _ = setup
    src = tmp_path / "src" / "best"
    _write_best(src, cfg, 7, run_id="abc")
    calls = []

    class Art:
        def download(self, root):
            import shutil

            shutil.copytree(src, root, dirs_exist_ok=True)
            return root

    api = SimpleNamespace(artifact=lambda ref, type: calls.append((ref, type)) or Art())
    monkeypatch.chdir(tmp_path)
    model, _, meta, d = load_checkpoint("team/deep-mermaid/model-abc:best", api=api, model=make_tiny_model())
    assert calls == [("team/deep-mermaid/model-abc:best", "model")]
    assert meta["step"] == 7 and (d / "model.safetensors").exists()
    ref_model = make_tiny_model(seed=7)
    assert all(torch.equal(a, b) for a, b in zip(model.trainable_state_dict().values(),
                                                  ref_model.trainable_state_dict().values()))


# ---------------------------------------------------------------- W&B

def test_log_to_wandb_writes_summary_and_table(setup, tmp_path):
    cfg, tok, ds = setup
    m = evaluate(make_tiny_model(), cfg, ds["val"], tok, out_dir=tmp_path / "ev", validate=False, judge=True,
                 judge_impl=FakeJudge(), device="cpu", out=lambda s: None)
    recs = [json.loads(line) for line in (tmp_path / "ev" / "predictions.jsonl").read_text().splitlines()]
    judgments = json.loads((tmp_path / "ev" / "judgments.json").read_text())
    run = SimpleNamespace(summary={}, logged=[])
    run.log = lambda d: run.logged.append(d)
    assert log_to_wandb(m, recs, cfg, {"run_id": "r1"}, judgments=judgments, run=run)
    split = m["split"]
    assert run.summary[f"{split}/loss"] == m["loss"] and f"{split}/bleu" in run.summary
    assert f"{split}/flowchart/exact_match" in run.summary and run.summary[f"{split}/judge/overall"] == 4
    table = run.logged[0][f"{split}/predictions"]
    assert len(table.data) == len(recs) and table.data[0][-1] == 4
    assert summary_keys(m) == {k: v for k, v in run.summary.items()}


def test_log_to_wandb_resumes_the_training_run_or_skips(setup, tmp_path):
    cfg, _, _ = setup
    metrics = {"split": "test", "n": 0, "loss": 1.0, "ppl": 2.7,
               "metrics": {"overall": {"bleu": 1.0}, "per_type": {}, "confusion": {}}}
    assert log_to_wandb(metrics, [], cfg, {}, init=lambda **k: pytest.fail("no run id: must not init")) is False
    seen = {}

    def fake_init(**kw):
        seen.update(kw)
        run = SimpleNamespace(summary={}, log=lambda d: None, finished=False)
        run.finish = lambda: setattr(run, "finished", True)
        seen["run"] = run
        return run

    assert log_to_wandb(metrics, [], cfg, {"run_id": "abc"}, init=fake_init)
    assert seen["id"] == "abc" and seen["resume"] == "allow" and seen["project"] == cfg.wandb.project
    assert seen["run"].finished and seen["run"].summary["test/bleu"] == 1.0


# ---------------------------------------------------------------- review fixes

def test_only_the_reported_setting_writes_plain_wandb_keys(setup, tmp_path):
    from deep_mermaid.evaluation import wandb_prefix

    cfg, tok, ds = setup
    run = SimpleNamespace(summary={}, logged=[])
    run.log = lambda d: run.logged.append(d)
    reported = evaluate(make_tiny_model(), cfg, ds["val"], tok, out_dir=tmp_path / "a", validate=False,
                        judge=False, device="cpu", out=lambda s: None)
    assert reported["tag"] == "t1.0-s0" and wandb_prefix(reported) == "val"
    cfg.generation.temperature = 0.0
    greedy = evaluate(make_tiny_model(), cfg, ds["val"], tok, out_dir=tmp_path / "b", validate=False,
                      judge=False, device="cpu", out=lambda s: None)
    limited = evaluate(make_tiny_model(), cfg, ds["train"], tok, out_dir=tmp_path / "c", validate=False,
                       judge=False, limit=10, device="cpu", out=lambda s: None)
    for m in (reported, greedy, limited):
        log_to_wandb(m, [], cfg, {"run_id": "r"}, run=run)
    assert run.summary["val/loss"] == reported["loss"]                      # not overwritten by greedy
    assert run.summary["val@t0.0-s0/loss"] == greedy["loss"]
    assert run.summary["train@t0.0-s0-limit10/loss"] == limited["loss"]
    assert [list(d)[0] for d in run.logged] == ["val/predictions", "val@t0.0-s0/predictions",
                                                 "train@t0.0-s0-limit10/predictions"]


def test_eval_dir_is_per_checkpoint():
    from pathlib import Path

    from deep_mermaid.evaluation import eval_dir

    assert eval_dir(Path("outputs/baseline/run-a/best"), "test", "t1.0-s0") == \
        Path("outputs/baseline/run-a/eval/test-t1.0-s0")
    a = eval_dir(Path("outputs/artifacts/team_dm_model-abc_best"), "test", "t1.0-s0")
    b = eval_dir(Path("outputs/artifacts/team_dm_model-xyz_best"), "test", "t1.0-s0")
    assert a != b and a.parent.parent.name == "team_dm_model-abc_best"


def test_stale_judgments_are_removed_when_not_rejudged(setup, tmp_path):
    cfg, tok, ds = setup
    out = tmp_path / "ev"
    evaluate(make_tiny_model(), cfg, ds["val"], tok, out_dir=out, validate=False, judge=True,
             judge_impl=FakeJudge(), device="cpu", out=lambda s: None)
    assert (out / "judgments.json").exists()
    evaluate(make_tiny_model(seed=5), cfg, ds["val"], tok, out_dir=out, validate=False, judge=False,
             device="cpu", out=lambda s: None)
    assert not (out / "judgments.json").exists()
