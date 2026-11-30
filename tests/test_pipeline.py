"""Structured PR 7: the full pipeline (Part 1 -> Part 2), renamed-code metrics, and the comparison.

CPU only: tiny random Part 1 / Part 2, FakeTokenizer. The renaming tests need Node + the validator.
"""

import json
from pathlib import Path

import pytest
import torch
from types import SimpleNamespace

from tests.conftest import FakeTokenizer
from tests.test_graph_canonical import needs_node
from tests.test_part1_training import make_cfg as part1_cfg, tiny_part1
from tests.test_part2 import SP, fake_rows, flow, tiny_cfg as part2_cfg
from deep_mermaid.config import load_config
from deep_mermaid.data import build_datasets
from deep_mermaid.evaluation import evaluate_pipeline, rename_codes, score_records, summary_keys
from deep_mermaid.graph.canonical import canonicalize_ids
from deep_mermaid.graph.head_vocab import HeadVocab
from deep_mermaid.graph.schema import Entity, Graph
from deep_mermaid.modeling.part2 import Part2Renderer
from deep_mermaid.pipeline import CUT, OK, UNSERIALIZABLE, PipelineError, StructuredPipeline, render_graphs
from scripts.blind_judge import load_runs, parse_runs
from scripts.compare_runs import comparison_md
from scripts.evaluate import pipeline_dir

BASE_VOCAB = 1000  # FakeTokenizer ids (labels Part 1 writes, words of the code) stay below it


@pytest.fixture(scope="module")
def hv():
    return HeadVocab.load("deep_mermaid/graph/vocab.yaml")


@pytest.fixture(autouse=True)
def _reset_accelerate():
    yield
    from accelerate.state import AcceleratorState

    AcceleratorState._reset_state(True)


def tiny_part2(hv, cfg):
    torch.manual_seed(0)
    return Part2Renderer(cfg.part2, cfg.model, hv, BASE_VOCAB, SP).eval()


def big_mindmap(n=30):
    return Graph("mindmap", {}, [Entity("node", f"w{i}", {"shape": "default"}) for i in range(n)], [])


# --- Part 2 on any graphs --------------------------------------------------------------------

def test_render_graphs_keeps_every_graph_and_reports_its_status(hv):
    cfg = part2_cfg()  # max_graph_len 64
    model = tiny_part2(hv, cfg)
    graphs = [flow(), Graph("pie", {}, [], []), big_mindmap()]
    codes, status = render_graphs(model, graphs, FakeTokenizer(), max_len=cfg.part2.max_graph_len, temperature=0.0,
                                  top_p=None, max_new_tokens=8, device="cpu", batch_size=2)
    assert status == [OK, UNSERIALIZABLE, CUT]
    assert len(codes) == 3 and codes[1] == ""  # unserializable: empty (invalid) code, still scored
    again, _ = render_graphs(model, graphs, FakeTokenizer(), max_len=64, temperature=0.0, top_p=None,
                             max_new_tokens=8, device="cpu", batch_size=3)
    assert again == codes  # greedy: batching doesn't change the output


# --- the pipeline ----------------------------------------------------------------------------

@pytest.fixture
def parts(hv, tmp_path):
    c1 = part1_cfg(tmp_path, "data.datasets.0.renamed_code_field=output_renamed")
    c2 = part2_cfg(tmp_path)
    return tiny_part1(c1, hv).eval(), tiny_part2(hv, c2), c1, c2


def test_join_checks_the_two_parts_fit(parts, hv):
    m1, m2, c1, c2 = parts
    StructuredPipeline.join(m1, m2, c1, c2)
    with pytest.raises(PipelineError, match="not Part 1"):
        StructuredPipeline.join(m2, m2, c2, c2)
    other = HeadVocab.load("deep_mermaid/graph/vocab.yaml")
    other.raw = {**other.raw, "types": {}}
    m2.hv = other
    with pytest.raises(PipelineError, match="graph vocabularies"):
        StructuredPipeline.join(m1, m2, c1, c2)


def test_eval_config_takes_the_renderers_decoding(parts):
    m1, m2, c1, c2 = parts
    p = StructuredPipeline.join(m1, m2, c1, c2)
    cfg = p.eval_config(["generation.n_samples=2"])
    assert cfg.model.arch == "part1" and cfg.data.datasets[0].graph_field == "graph"
    assert cfg.generation.temperature == c2.part2.temperature == 0.0 and cfg.generation.n_samples == 2


def test_pipeline_end_to_end(parts, tmp_path):
    m1, m2, c1, c2 = parts
    p = StructuredPipeline.join(m1, m2, c1, c2, {"step": 3, "run_id": "r1"}, {"step": 6}, Path("a/best"), Path("b"))
    cfg = p.eval_config(["generation.n_samples=2", "generation.max_new_tokens=8"])
    tok = FakeTokenizer()
    ds = build_datasets(cfg, tok, row_loader=fake_rows)["val"]
    m = evaluate_pipeline(p, cfg, ds, tok, out_dir=tmp_path / "eval", validate=False, judge=False, device="cpu",
                          out=lambda s: None)
    recs = [json.loads(line) for line in open(tmp_path / "eval" / "predictions.jsonl")]
    assert len(recs) == 2 * len(ds) and [r["sample"] for r in recs] == [0] * len(ds) + [1] * len(ds)
    assert {"graph", "graph_type", "graph_status", "pred", "ref"} <= set(recs[0])
    assert [r["id"] for r in recs[:len(ds)]] == [ex["id"] for ex in ds.examples]
    assert "loss" not in m and m["checkpoint"]["pipeline"] and m["checkpoint"]["part1"]["run_id"] == "r1"
    assert m["pipeline"]["overall"]["n"] == len(ds)
    assert sum(m["pipeline"]["overall"][s] for s in (OK, CUT, UNSERIALIZABLE)) == len(ds)
    keys = summary_keys(m)
    assert "val@t0.0-s0-n2/pipeline/graph_type_acc" in keys and "val@t0.0-s0-n2/loss" not in keys


def test_pipeline_dir_names_both_runs():
    assert pipeline_dir(Path("outputs/part1/r1/best"), Path("outputs/part2/r2")) == Path("outputs/pipeline/r1+r2")


# --- renamed-code metrics --------------------------------------------------------------------

REF = "flowchart TD\n    X[Start] --> Y[End]"
SAME = "flowchart TD\n    A[Start] --> B[End]"  # the same diagram with other IDs
BROKEN = "flowchart TD\n    A[[[ -->"


class DS:
    def __init__(self, examples):
        self.examples, self.split = examples, "test"

    def __len__(self):
        return len(self.examples)


@needs_node
def test_text_metrics_are_on_renamed_code(tmp_path):
    cfg = load_config("configs/baseline.yaml")
    renamed_ref = canonicalize_ids([REF])[0].code
    exs = [{"id": "1", "text": "t", "code": REF, "code_renamed": renamed_ref, "diagram_type": "flowchart", "source": "s"},
           {"id": "2", "text": "t", "code": REF, "diagram_type": "flowchart", "source": "s"},  # renamed here
           {"id": "3", "text": "t", "code": REF, "code_renamed": renamed_ref, "diagram_type": "flowchart", "source": "s"}]
    recs = [{**{k: ex[k] for k in ("id", "text", "diagram_type", "source")}, "sample": 0, "ref": ex["code"], "pred": p}
            for ex, p in zip(exs, [SAME, SAME, BROKEN])]
    m = score_records(recs, cfg, DS(exs), out_dir=tmp_path, judge=False, out=lambda s: None)
    assert m["text_metrics_on"] == "renamed"
    assert m["metrics"]["overall"]["exact_match"] == pytest.approx(2 / 3)  # different IDs, same diagram
    assert m["metrics_raw"]["overall"]["exact_match"] == 0.0
    r = m["rename"]
    assert r["overall"]["renamed"] == pytest.approx(2 / 3) and r["overall"]["invalid_as_written"] == pytest.approx(1 / 3)
    assert r["refs_renamed_here"] == 1
    saved = [json.loads(line) for line in open(tmp_path / "predictions.jsonl")]
    assert saved[2]["pred_renamed"] == BROKEN and saved[2]["renamed"] is False  # scored as written
    keys = summary_keys(m)
    assert "test/raw/exact_match" in keys and "test/rename/renamed" in keys


def test_without_node_text_metrics_fall_back_to_raw(tmp_path, monkeypatch):
    import deep_mermaid.evaluation as ev

    monkeypatch.setattr(ev, "rename_codes", lambda codes, d: None)
    cfg = load_config("configs/baseline.yaml")
    exs = [{"id": "1", "text": "t", "code": REF, "code_renamed": "x", "diagram_type": "flowchart", "source": "s"}]
    recs = [{"id": "1", "sample": 0, "text": "t", "ref": REF, "pred": REF, "diagram_type": "flowchart", "source": "s"}]
    m = score_records(recs, cfg, DS(exs), out_dir=tmp_path, validate=False, judge=False, out=lambda s: None)
    assert m["text_metrics_on"] == "raw" and m["metrics"]["overall"]["exact_match"] == 1.0 and m["rename"] is None


def test_rename_codes_empty():
    assert rename_codes([], "tools/mermaid_validator") == ([], [])


# --- blind judge runs and the comparison -----------------------------------------------------

def test_parse_and_load_runs(tmp_path):
    assert parse_runs(["baseline=a.jsonl", "structured=b.jsonl"]) == {"baseline": "a.jsonl", "structured": "b.jsonl"}
    for bad in (["x"], ["reference=a"], ["a=1", "a=2"]):
        with pytest.raises(ValueError):
            parse_runs(bad)

    def write(name, preds, samples=1):
        p = tmp_path / f"{name}.jsonl"
        with open(p, "w") as f:
            for k in range(samples):
                for i, (t, pred) in enumerate(preds):
                    f.write(json.dumps({"id": str(i), "sample": k, "text": "q", "ref": f"ref{i}", "pred": pred,
                                        "diagram_type": t}) + "\n")
        return str(p)

    a = write("a", [("flowchart", "x"), ("gantt", "y"), ("flowchart", "z")])
    b = write("b", [("flowchart", "u"), ("gantt", "v"), ("flowchart", "w")], samples=2)
    runs = load_runs({"baseline": a, "structured": b})
    assert list(runs) == ["reference", "baseline", "structured"]
    assert len(runs["structured"]) == 3  # sample 0 only
    assert [r["pred"] for r in runs["reference"]] == ["ref0", "ref1", "ref2"]
    lim = load_runs({"baseline": a, "structured": b}, limit=2, reference=False)
    assert list(lim) == ["baseline", "structured"]
    assert [r["id"] for r in lim["baseline"]] == [r["id"] for r in lim["structured"]] and len(lim["baseline"]) == 2


def _metrics(bleu, pipeline=None):
    block = {"n": 2, "validity": 1.0, "type_acc": 1.0, "bleu": bleu, "chrf": 50.0, "exact_match": 0.5}
    m = {"split": "test", "tag": "t0.0-s0", "n": 2, "text_metrics_on": "renamed",
         "metrics": {"overall": block, "per_type": {"flowchart": block}},
         "metrics_raw": {"overall": {**block, "bleu": 1.0}, "per_type": {"flowchart": {**block, "bleu": 1.0}}},
         "rename": {"overall": {"n": 2, "renamed": 1.0}, "per_type": {"flowchart": {"n": 2, "renamed": 1.0}}}}
    if pipeline:
        m["pipeline"] = pipeline
    return m


def test_comparison_md():
    health = {"overall": {"n": 2, "graph_type_acc": 0.5, "ok": 1, "cut": 1, "unserializable": 0},
              "per_type": {"flowchart": {"n": 2, "graph_type_acc": 0.5, "ok": 1, "cut": 1, "unserializable": 0}}}
    runs = {"baseline": {"dir": "b", "metrics": _metrics(20.0), "ids": ["1", "2"]},
            "structured": {"dir": "s", "metrics": _metrics(30.0, health), "ids": ["1", "2"]}}
    jblock = {"n": 2, "prompt_adherence": {"mean": 3.0}, "logical_coherence": {"mean": 4.0},
              "readability": {"mean": 2.5}}
    judge = {n: {"overall": jblock, "per_type": {"flowchart": jblock}} for n in ("reference", "baseline", "structured")}
    md = comparison_md(runs, judge)
    assert "| **overall** | 2 / 2 | 100.0% / 100.0% | 100.0% / 100.0% | 20.0 / 30.0 |" in md
    assert "## Blind judge (v2), all diagrams" in md and "3.00 / 3.00 / 3.00" in md
    assert "## Pipeline health: structured" in md and "50.0%" in md
    assert "Appendix" in md and "1.0 / 1.0" in md and "Warning" not in md
    runs["structured"]["ids"] = ["1", "3"]
    assert "Warning: the runs were not evaluated on the same examples" in comparison_md(runs, {})


# --- handoff: W&B refs for the full model, re-scoring saved predictions -----------------------

def test_pipeline_load_resolves_wandb_artifacts(tmp_path, monkeypatch):
    calls = []

    class Art:
        def __init__(self, ref):
            self.ref = ref

        def download(self, root):
            Path(root).mkdir(parents=True, exist_ok=True)
            return root

    api = SimpleNamespace(artifact=lambda ref, type: calls.append(ref) or Art(ref))
    loaded = []
    monkeypatch.setattr("deep_mermaid.training.checkpoint.load_best",
                        lambda d, device=None: loaded.append(Path(d)) or (None, None, {}))
    monkeypatch.setattr(StructuredPipeline, "join", classmethod(lambda cls, *a: a))
    monkeypatch.chdir(tmp_path)
    StructuredPipeline.load("team/dm/model-p1:best", "team/dm/model-p2:best", api=api)
    assert calls == ["team/dm/model-p1:best", "team/dm/model-p2:best"]
    assert [d.name for d in loaded] == ["team_dm_model-p1_best", "team_dm_model-p2_best"]


@needs_node
def test_rescore_reproduces_the_scores_without_the_dataset(tmp_path):
    from deep_mermaid.evaluation import rescore

    cfg = load_config("configs/baseline.yaml")
    renamed_ref = canonicalize_ids([REF])[0].code
    exs = [{"id": str(i), "text": "t", "code": REF, "code_renamed": renamed_ref, "diagram_type": t, "source": "s"}
           for i, t in enumerate(["flowchart", "flowchart", "gantt"])]
    recs = [{**{k: ex[k] for k in ("id", "text", "diagram_type", "source")}, "sample": 0, "ref": ex["code"], "pred": p}
            for ex, p in zip(exs, [SAME, BROKEN, ""])]
    # as on SageMaker: no validator, so validity is missing and text metrics are raw
    gpu = score_records([dict(r) for r in recs], cfg, DS(exs), out_dir=tmp_path, validate=False, judge=False,
                        extra={"pipeline": {"overall": {"n": 3}}, "loss": 1.5}, out=lambda s: None)
    assert "validity" not in gpu["metrics"]["overall"]
    again = rescore(tmp_path, cfg, out=lambda s: None)
    full = score_records([dict(r) for r in recs], cfg, DS(exs), out_dir=tmp_path / "direct", judge=False,
                         out=lambda s: None)
    assert again["metrics"] == full["metrics"] and again["metrics_raw"] == full["metrics_raw"]
    assert again["rename"] == full["rename"] and again["text_metrics_on"] == "renamed"
    assert again["pipeline"] == {"overall": {"n": 3}} and again["loss"] == 1.5  # kept from the first scoring
    saved = [json.loads(line) for line in open(tmp_path / "predictions.jsonl")]
    assert saved[0]["ref_renamed"] == renamed_ref and "valid" in saved[0]


def test_sagemaker_eval_jobs_are_wandb_refs():
    import importlib

    entry = importlib.import_module("sagemaker_eval_entry")
    assert set(entry.JOBS) == {"baseline-v10", "part1-v10-r2", "part1-v10-combined", "part1-v10-combined2",
                               "part1-v10-relnce"}
    for name, args in entry.JOBS.items():
        refs = [a for a in args if a.startswith("deep-mermer/deep-mermaid/model-")]
        assert all(r.endswith(":best") for r in refs) and len(refs) == (1 if name.startswith("baseline") else 2)
