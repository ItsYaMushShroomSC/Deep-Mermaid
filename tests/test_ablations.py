"""Structured PR 8: the ablations (docs/plans/structured/008-ablations.md).

A1: the renderer also reads the description. A2: the rule-based renderer in place of Part 2.
A3: Part 1 without relations, and a renderer whose input graph has none.
CPU only: tiny random models, FakeTokenizer.
"""

import importlib
import json
from pathlib import Path

import pytest
import torch

from tests.conftest import FakeTokenizer, make_tiny_model
from tests.test_part1_training import fake_rows as part1_rows, make_cfg as part1_cfg, tiny_part1
from tests.test_part2 import SP, V, fake_rows, flow, tiny_cfg as part2_cfg
from deep_mermaid.config import ConfigError, load_config
from deep_mermaid.data import build_datasets
from deep_mermaid.data.graph_inputs import RenderCollator, RenderDataset
from deep_mermaid.evaluation import evaluate_pipeline
from deep_mermaid.graph.head_vocab import HeadVocab
from deep_mermaid.graph.schema import Graph
from deep_mermaid.graph.serialize import GraphTokens
from deep_mermaid.modeling.part1_decode import predict, source_batch
from deep_mermaid.modeling.part2 import Part2Renderer
from deep_mermaid.pipeline import OK, UNSERIALIZABLE, StructuredPipeline, rule_render, serialize_graphs
from deep_mermaid.training import train
from deep_mermaid.training.checkpoint import load_best
from deep_mermaid.training.part1_loss import Part1Criterion
from deep_mermaid.training.tasks import Part1Task, RendererTask

BASE_VOCAB = 1000


@pytest.fixture(scope="module")
def hv():
    return HeadVocab.load("deep_mermaid/graph/vocab.yaml")


@pytest.fixture(autouse=True)
def _reset_accelerate():
    yield
    from accelerate.state import AcceleratorState

    AcceleratorState._reset_state(True)


def words(s):
    return [3 + (sum(map(ord, w)) % (V - 3)) for w in s.split()]


# --- configs ---------------------------------------------------------------------------------

def test_ablation_configs_change_only_their_flags():
    p1, p2 = load_config("configs/part1.yaml"), load_config("configs/part2.yaml")
    assert p1.part1.predict_relations and not p2.part2.use_description and not p2.part2.drop_relations
    a1 = load_config("configs/ablations/a1_desc.yaml")
    a3p1 = load_config("configs/ablations/a3_part1_noedge.yaml")
    a3p2 = load_config("configs/ablations/a3_part2_noedge.yaml")
    assert a1.part2.use_description and not a1.part2.drop_relations and a1.train.cache_encoder
    assert a3p2.part2.use_description and a3p2.part2.drop_relations
    assert not a3p1.part1.predict_relations and a3p1.model.arch == "part1"
    # everything else comes from the base config
    for abl, base in ((a1, p2), (a3p2, p2), (a3p1, p1)):
        assert abl.data == base.data and abl.model == base.model
        assert abl.train.max_steps == base.train.max_steps and abl.output_dir != base.output_dir


def test_base_config_overrides_and_cycles(tmp_path):
    (tmp_path / "a.yaml").write_text("base: b.yaml\nseed: 7\ntrain: {lr: 0.5}\n")
    (tmp_path / "b.yaml").write_text("seed: 1\ntrain: {lr: 0.1, max_steps: 9}\n")
    cfg = load_config(tmp_path / "a.yaml", ["train.max_steps=3"])
    assert cfg.seed == 7 and cfg.train.lr == 0.5 and cfg.train.max_steps == 3
    (tmp_path / "b.yaml").write_text("base: a.yaml\n")
    with pytest.raises(ConfigError, match="cycle"):
        load_config(tmp_path / "a.yaml")


# --- A3: no relations ------------------------------------------------------------------------

def test_without_relations_keeps_entities_and_attrs():
    g = flow(label="yes")
    h = g.without_relations()
    assert h.relations == [] and h.entities == g.entities and h.attrs == g.attrs
    assert g.relations  # the original is untouched


def test_render_dataset_drops_relations_and_keeps_descriptions(hv, tmp_path):
    cfg = part2_cfg(tmp_path)
    tok = FakeTokenizer()
    base = build_datasets(cfg, tok, row_loader=fake_rows)["train"]
    gt = GraphTokens(hv, BASE_VOCAB)
    full = RenderDataset(base, gt, tok, 64, 32)
    bare = RenderDataset(base, gt, tok, 64, 32, drop_relations=True, use_description=True)
    rel_ids = {i for k, i in gt._ids.items() if k[0] in ("rel", "rel_attr", "lbl")}
    assert all(not rel_ids & set(it["src_ids"]) for it in bare._items)
    assert any(rel_ids & set(it["src_ids"]) for it in full._items)
    assert all(it["tgt_ids"] == f["tgt_ids"] for it, f in zip(bare._items, full._items))  # target keeps edges
    assert [it["desc_ids"] for it in bare._items] == [base[i]["src_ids"] for i in range(len(base))]
    assert "desc_ids" not in full._items[0]
    b = RenderCollator(SP)(bare._items[:3])
    assert b.desc_ids.shape == b.desc_mask.shape and b.desc_memory is None
    assert RenderCollator(SP)(full._items[:3]).desc_ids is None


def test_part1_without_relations_has_no_pair_head_or_relation_loss(tmp_path, hv):
    cfg = part1_cfg(tmp_path, "part1.predict_relations=false")
    model = tiny_part1(cfg, hv)
    assert model.pair_mlp is None and model.rel_kind_head is None and len(model.rel_attr_heads) == 0
    default = tiny_part1(part1_cfg(tmp_path), hv)
    assert {k for k in default.state_dict() if k.startswith(("pair_mlp", "rel_"))}
    assert not {k for k in model.state_dict() if k.startswith(("pair_mlp", "rel_"))}

    tok = FakeTokenizer()
    ds = build_datasets(cfg, tok, row_loader=part1_rows)
    task = Part1Task(cfg, tok, hv)

    class Acc:  # what prepare() needs from an Accelerator
        device = "cpu"

        def main_process_first(self):
            import contextlib
            return contextlib.nullcontext()

    train_g, _, collate = task.prepare(model, {"train": ds["train"], "val": ds["val"]}, Acc())
    batch = collate([train_g[i] for i in range(4)])
    out = model(batch, type_ids=batch.type_ids, criterion=Part1Criterion(cfg.part1))
    assert out.loss.isfinite() and not {"rel", "rel_attr", "rel_label_nce"} & set(out.parts)
    out.loss.backward()

    sp = ds["train"].specials
    preds = predict(model, source_batch([ds["train"][i] for i in range(3)], sp.pad_id), tok, sp.eos_id, sp.pad_id,
                    threshold=0.0)
    assert all(p.graph.relations == [] and p.graph.entities for p in preds)


def test_part1_without_relations_overfits_on_entities(tmp_path, hv):
    """The graph check scores against gold graphs without relations, so the overfit verdict can pass."""
    cfg = part1_cfg(tmp_path, "part1.predict_relations=false", "train.max_steps=300", "train.warmup_steps=10",
                    "train.eval_every=100", "train.gen_eval_every=300", "train.log_every=100", "train.batch_size=8")
    tok = FakeTokenizer()
    ds = build_datasets(cfg, tok, row_loader=part1_rows)
    sub = importlib.import_module("scripts.train").overfit_subset(ds["train"], 8, seed=0)
    task = Part1Task(cfg, tok, hv)
    res = train(cfg, tiny_part1(cfg, hv), tok, {"train": sub, "val": sub}, run_dir=tmp_path / "run",
                overfit=True, cpu=True, task=task)
    ok, msg = task.overfit_verdict(res)
    assert ok, msg


# --- A1: the renderer reads the description --------------------------------------------------

def desc_cfg(tmp_path=None, *overrides):
    return part2_cfg(tmp_path, "part2.use_description=true", *overrides)


def desc_model(hv, cfg, base_vocab=V):
    torch.manual_seed(0)
    enc = make_tiny_model().encoder  # tiny random Qwen3, hidden 32
    return Part2Renderer(cfg.part2, cfg.model, hv, base_vocab, SP, enc, enc.hidden_size)


def desc_batch(model, graphs, codes, descs):
    items = []
    for g, c, d in zip(graphs, codes, descs):
        ids, slots = model.gt.serialize(model.input_graph(g), words)
        items.append({"src_ids": ids, "src_slots": slots, "tgt_ids": words(c), "diagram_type": g.diagram_type,
                      "desc_ids": words(d)})
    return RenderCollator(SP)(items)


def test_default_renderer_has_no_description_parts(hv):
    cfg = part2_cfg()
    m = Part2Renderer(cfg.part2, cfg.model, hv, V, SP)
    assert m.encoder is None and not hasattr(m, "bridge") and not hasattr(m, "segment_emb")
    assert not any(k.startswith(("encoder.", "bridge.", "segment_emb.")) for k in m.state_dict())


def test_description_renderer_forward_generate_and_checkpoint(hv):
    cfg = desc_cfg()
    model = desc_model(hv, cfg).eval()
    b = desc_batch(model, [flow(), flow("c", "d", "go")], ["graph TD n0 n1", "graph TD n0 go n1 x"],
                   ["draw a b", "draw c then d please"])
    mem, mask = model.encode(b.src_ids, b.src_slots, b.src_mask, b.desc_ids, b.desc_mask)
    assert mem.shape[1] == b.src_ids.shape[1] + b.desc_ids.shape[1] and mask.shape == mem.shape[:2]
    out = model(b)
    assert out.loss.isfinite()
    # cached encoder states give the same loss as running the encoder
    cached = model.encoder(b.desc_ids, b.desc_mask)
    b2 = desc_batch(model, [flow(), flow("c", "d", "go")], ["graph TD n0 n1", "graph TD n0 go n1 x"],
                    ["draw a b", "draw c then d please"])
    b2.desc_memory = cached
    assert torch.allclose(model(b2).loss, out.loss, atol=1e-5)
    kw = dict(desc_ids=b.desc_ids, desc_mask=b.desc_mask, max_new_tokens=12)
    assert model.generate(b.src_ids, b.src_slots, b.src_mask, **kw) == \
        model.generate(b.src_ids, b.src_slots, b.src_mask, use_cache=False, **kw)
    with pytest.raises(ValueError, match="desc_ids"):
        model.generate(b.src_ids, b.src_slots, b.src_mask, max_new_tokens=4)
    sd = model.trainable_state_dict()
    assert not any(k.startswith("encoder.") for k in sd) and "segment_emb.weight" in sd
    fresh = desc_model(hv, cfg)
    with torch.no_grad():
        fresh.segment_emb.weight.zero_()
    fresh.load_trainable_state_dict(sd)
    assert torch.equal(fresh.segment_emb.weight, model.segment_emb.weight)


def test_description_renderer_trains_from_the_encoder_cache_and_overfits(hv, tmp_path):
    cfg = desc_cfg(tmp_path, "train.cache_encoder=true", f"train.encoder_cache_dir={tmp_path / 'cache'}",
                   "train.max_steps=300", "train.warmup_steps=10", "train.eval_every=100", "train.gen_eval_every=300",
                   "train.log_every=100", "train.batch_size=8", "part2.drop_relations=true")
    tok = FakeTokenizer()
    ds = build_datasets(cfg, tok, row_loader=fake_rows)
    sub = importlib.import_module("scripts.train").overfit_subset(ds["train"], 8, seed=0)
    task = RendererTask(cfg, tok)
    model = desc_model(hv, cfg)
    res = train(cfg, model, tok, {"train": sub, "val": sub}, run_dir=tmp_path / "run", overfit=True, cpu=True,
                task=task)
    assert list((tmp_path / "cache").glob("*.pt"))  # descriptions encoded once
    assert "desc_memory" in task.gen_dataset[0]
    ok, msg = task.overfit_verdict(res)
    assert ok, msg  # with no edges in the graph, the edges come from the description
    fresh = desc_model(hv, cfg)
    load_best(res.best_dir, model=fresh)
    assert all(torch.equal(v, fresh.trainable_state_dict()[k]) for k, v in model.trainable_state_dict().items())


# --- the pipeline: A1/A3 renderers, A2 rule-based, gold and empty graphs ---------------------

@pytest.fixture
def p1(hv, tmp_path):
    c1 = part1_cfg(tmp_path, "data.datasets.0.renamed_code_field=output_renamed")
    return tiny_part1(c1, hv).eval(), c1


def run(p, tmp_path, name, graphs="predicted"):
    cfg = p.eval_config(["generation.max_new_tokens=8"])
    tok = FakeTokenizer()
    ds = build_datasets(cfg, tok, row_loader=fake_rows)["val"]
    m = evaluate_pipeline(p, cfg, ds, tok, out_dir=tmp_path / name, validate=False, judge=False, device="cpu",
                          out=lambda s: None, graphs=graphs)
    return ds, m, [json.loads(line) for line in open(tmp_path / name / "predictions.jsonl")]


def test_rule_renderer_pipeline_on_predicted_and_gold_graphs(p1, tmp_path):
    m1, c1 = p1
    p = StructuredPipeline.join(m1, None, c1, None, {"step": 3}, None, Path("a/best"), Path("rule"))
    assert p.meta()["part2"] == {"renderer": "rule"}
    cfg = p.eval_config()
    assert cfg.generation.temperature == 0.0 and cfg.generation.n_samples == 1
    ds, m, recs = run(p, tmp_path, "pred")
    assert len(recs) == len(ds) and m["graphs"] == "predicted"
    ds, m, recs = run(p, tmp_path, "gold", graphs="gold")
    from deep_mermaid.graph.render import render

    for r, ex in zip(recs, ds.examples):  # gold graphs: exactly the rule-based render of each row's graph
        assert r["graph"] == Graph.from_json(ex["graph"]).to_json()
        assert r["pred"] == render(Graph.from_json(ex["graph"])) and r["graph_status"] == OK
    assert m["graphs"] == "gold"


def test_rule_render_marks_graphs_it_cannot_draw():
    codes, status = rule_render([flow(), Graph("pie")])
    assert status == [OK, UNSERIALIZABLE] and codes[1] == "" and codes[0].startswith("flowchart")


def test_description_renderer_in_the_pipeline_with_empty_graphs(p1, hv, tmp_path):
    m1, c1 = p1
    c2 = desc_cfg(tmp_path, "part2.drop_relations=true")
    m2 = desc_model(hv, c2, BASE_VOCAB).eval()
    p = StructuredPipeline.join(m1, m2, c1, c2)
    ds, m, recs = run(p, tmp_path, "a1")
    assert len(recs) == len(ds) and m["pipeline"]["overall"]["n"] == len(ds)
    ds, m, recs = run(p, tmp_path, "empty", graphs="empty")
    assert all(Graph.from_json(r["graph"]).entities == [] for r in recs) and m["graphs"] == "empty"


def test_drop_relations_renderer_ignores_relations(hv):
    cfg = part2_cfg(None, "part2.drop_relations=true")
    m = Part2Renderer(cfg.part2, cfg.model, hv, BASE_VOCAB, SP)
    (with_rel,), _ = serialize_graphs(m, [flow(label="go")], words, 64)
    (without,), _ = serialize_graphs(m, [flow().without_relations()], words, 64)
    assert with_rel == without
