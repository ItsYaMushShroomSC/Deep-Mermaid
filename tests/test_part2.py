"""Structured PR 6: serialization, the renderer model, its data, and training through the shared loop."""

import json

import pytest
import torch

from tests.conftest import FakeTokenizer
from deep_mermaid.config import load_config
from deep_mermaid.data import build_datasets
from deep_mermaid.data.dataset import SpecialTokens
from deep_mermaid.data.graph_inputs import RenderBatch, RenderCollator, RenderDataError, RenderDataset
from deep_mermaid.graph.head_vocab import HeadVocab
from deep_mermaid.graph.schema import Entity, Graph, Relation
from deep_mermaid.graph.serialize import GraphTokens, SerializeError
from deep_mermaid.modeling.part2 import Part2Renderer
from deep_mermaid.training import train
from deep_mermaid.training.checkpoint import load_best
from deep_mermaid.training.part2_eval import format_render_table, merge_rule
from deep_mermaid.training.tasks import RendererTask, make_task

V = 64  # tiny base vocab (FakeTokenizer ids stay below it in these tests)
SP = SpecialTokens(pad_id=0, bos_id=1, eos_id=2)


@pytest.fixture(scope="module")
def hv():
    return HeadVocab.load("deep_mermaid/graph/vocab.yaml")


def words(s):
    return [100 + len(w) for w in s.split()]  # stand-in tokenizer: one id per word


def flow(a="a", b="b", label=""):
    return Graph("flowchart", {"direction": "TB"},
                 [Entity("node", a, {"shape": "rect"}), Entity("node", b, {"shape": "diamond"})],
                 [Relation(0, 1, "solid", label, {"head": "arrow", "both_ends": False})])


# --- serialization --------------------------------------------------------------------------

def test_relations_sit_in_their_source_block_with_slot_ids(hv):
    gt = GraphTokens(hv, 1000)
    ids, slots = gt.serialize(flow(label="yes no"), words)
    names = gt.describe(ids, lambda t: f"[{len(t)}w]")
    assert names == ("<type:flowchart> <g:direction=TB> <n0> <kind:node> <e:shape=rect> [1w] <rel:solid> <n1> "
                     "<r:both_ends=False> <r:head=arrow> <lbl> [2w] <n1> <kind:node> <e:shape=diamond> [1w]")
    assert len(ids) == len(slots)
    n1_target = ids.index(gt.id("slot", 1))
    assert slots[:2] == [0, 0] and slots[n1_target] == 2  # target token <n1> carries entity 1's slot
    assert slots[n1_target - 1] == 1 and slots[-1] == 2  # <rel:solid> is in entity 0's block


def test_free_text_and_unknown_values(hv):
    gt = GraphTokens(hv, 1000)
    g = Graph("classDiagram", {"direction": "SIDEWAYS"},
              [Entity("class", "Car", {"annotation": "weird", "members": "+id: int"})], [])
    text = gt.describe(gt.serialize(g, words)[0], lambda t: "T")
    assert text == "<type:classDiagram> <g:direction=other> <n0> <kind:class> <e:annotation=other> T <f:members> T"
    # bools and strings that look alike get different tokens
    assert gt.id("rel_attr", "both_ends", ("bool", False)) != gt.id("graph", "autonumber", ("bool", True))


def test_serialize_rejects_what_it_cannot_express(hv):
    gt = GraphTokens(hv, 1000, max_slots=2)
    with pytest.raises(SerializeError, match="slots"):
        gt.serialize(Graph("mindmap", {}, [Entity("node", str(i), {"shape": "default"}) for i in range(3)], []), words)
    with pytest.raises(SerializeError, match="neither"):
        gt.serialize(Graph("mindmap", {}, [Entity("node", "x", {"colour": "red"})], []), words)
    with pytest.raises(SerializeError, match="outside"):
        gt.serialize(Graph("mindmap", {}, [Entity("node", "x", {})], [Relation(0, 5, "child")]), words)
    with pytest.raises(SerializeError, match="not in the vocab"):
        gt.serialize(Graph("pie", {}, [], []), words)


def test_structural_ids_follow_the_base_vocab(hv):
    gt = GraphTokens(hv, 1000)
    assert min(gt._ids.values()) == 1000 and max(gt._ids.values()) == 1000 + len(gt) - 1
    assert len(set(gt._ids.values())) == len(gt)


# --- model ----------------------------------------------------------------------------------

def tiny_cfg(tmp_path=None, *overrides):
    base = ["model.d_model=32", "model.n_layers=2", "model.n_heads=4", "model.d_ff=64", "model.dropout=0.0",
            "model.max_tgt_positions=32", "part2.enc_layers=1", "part2.max_graph_len=64"]
    if tmp_path is not None:
        base += ["train.batch_size=4", "train.max_steps=6", "train.warmup_steps=2", "train.eval_every=2",
                 "train.gen_eval_every=6", "train.log_every=1", "train.log_with=none", "train.mixed_precision=no",
                 "train.lr=3e-3", "train.gen_eval_samples=4", "wandb.log_model=false",
                 f"output_dir={tmp_path / 'out'}", "data.datasets.0.split_field=null", "data.max_tgt_len=32"]
    return load_config("configs/part2.yaml", base + list(overrides))


def tiny_model(hv, cfg=None):
    torch.manual_seed(0)
    cfg = cfg or tiny_cfg()
    return Part2Renderer(cfg.part2, cfg.model, hv, V, SP)


def batch_of(model, graphs, codes):
    tok = lambda s: [3 + (sum(map(ord, w)) % (V - 3)) for w in s.split()]  # noqa: E731
    items = []
    for g, c in zip(graphs, codes):
        ids, slots = model.gt.serialize(g, tok)
        items.append({"src_ids": ids, "src_slots": slots, "tgt_ids": tok(c), "diagram_type": g.diagram_type})
    return RenderCollator(SP)(items)


def test_forward_and_generate_stay_in_the_code_vocab(hv):
    model = tiny_model(hv)
    b = batch_of(model, [flow(), flow("c", "d", "go")], ["graph TD n0 n1", "graph TD n0 -- go n1 x"])
    out = model(b, return_logits=True)
    assert out.loss.isfinite() and out.logits.shape == (2, b.tgt_in.shape[1], V)
    ids = model.generate(b.src_ids, b.src_slots, b.src_mask, temperature=1.0, max_new_tokens=20,
                         generator=torch.Generator().manual_seed(0))
    assert all(t < V for row in ids for t in row)
    cached = model.generate(b.src_ids, b.src_slots, b.src_mask, max_new_tokens=20)
    assert cached == model.generate(b.src_ids, b.src_slots, b.src_mask, max_new_tokens=20, use_cache=False)


def test_padding_does_not_change_the_loss(hv):
    model = tiny_model(hv).eval()
    short, long_ = flow(), Graph("flowchart", {"direction": "LR"}, [Entity("node", "x y z w", {"shape": "rect"})
                                                                     for _ in range(5)], [])
    alone = batch_of(model, [short], ["graph TD n0 n1"])
    padded = batch_of(model, [short, long_], ["graph TD n0 n1", "graph TD n0 n1"])
    assert padded.src_ids.shape[1] > alone.src_ids.shape[1]
    first = RenderBatch(padded.src_ids[:1], padded.src_slots[:1], padded.src_mask[:1], padded.tgt_in[:1],
                        padded.labels[:1], padded.diagram_type[:1])  # the short graph, padded to the long one
    assert torch.allclose(model(first).loss, model(alone).loss, atol=1e-5)


def test_tiny_overfit_on_cpu(hv):
    model = tiny_model(hv)
    graphs = [flow(), flow("c", "d", "go"), flow("e", "f"), flow("a", "f", "no")]
    codes = ["graph TD n0 n1", "graph TD n0 go n1", "graph LR n0 n1 e", "graph TD n0 no n1 f"]
    b = batch_of(model, graphs, codes)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(150):
        loss = model(b).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05
    targets = [b.labels[i][b.labels[i] != -100].tolist()[:-1] for i in range(4)]
    assert model.generate(b.src_ids, b.src_slots, b.src_mask, max_new_tokens=20) == targets


# --- data and training ----------------------------------------------------------------------

LETTERS = ["a", "b", "c", "d", "e"]


def fake_rows(spec, split):
    rows = []
    for x in LETTERS:
        for y in LETTERS[:4]:
            if x != y:
                # one line: FakeTokenizer splits on whitespace, so it can't give newlines back
                rows.append({"prompt": f"draw {x} {y}", "output": f"graph TD\n{x} --> {y}",
                             "output_renamed": f'graph TD; n0["{x}"] --> n1{{"{y}"}}',
                             "diagram_type": "flowchart", "graph": flow(x, y).to_json()})
    return rows  # 16 rows


@pytest.fixture(autouse=True)
def _reset_accelerate():
    yield
    from accelerate.state import AcceleratorState

    AcceleratorState._reset_state(True)


def test_config_and_task():
    cfg = load_config("configs/part2.yaml")
    assert cfg.model.arch == "part2" and cfg.part2.max_graph_len == 1024 and cfg.part2.temperature == 0.0
    assert cfg.data.datasets[0].renamed_code_field == "output_renamed" and not cfg.train.cache_encoder
    assert isinstance(make_task(cfg, FakeTokenizer()), RendererTask)


def test_render_dataset_drops_long_rows_and_maps_positions(hv, tmp_path):
    cfg = tiny_cfg(tmp_path)
    tok = FakeTokenizer()
    base = build_datasets(cfg, tok, row_loader=fake_rows)["train"]
    gt = GraphTokens(hv, V)
    full = RenderDataset(base, gt, tok, max_graph_len=64, max_tgt_len=32)
    assert len(full) == len(base) and full.base_pos == {i: i for i in range(len(base))}
    none = RenderDataset(base, gt, tok, max_graph_len=3, max_tgt_len=32)
    assert len(none) == 0 and none.drops["overlong_graph"] == len(base)
    base.examples[0] = {k: v for k, v in base.examples[0].items() if k != "code_renamed"}
    with pytest.raises(RenderDataError, match="renamed_code_field"):
        RenderDataset(base, gt, tok, 64, 32)


def test_train_saves_best_with_vocab_and_reloads(hv, tmp_path):
    cfg = tiny_cfg(tmp_path)
    tok = FakeTokenizer()
    ds = build_datasets(cfg, tok, row_loader=fake_rows)
    model = tiny_model(hv, cfg)
    res = train(cfg, model, tok, {"train": ds["train"], "val": ds["val"]}, run_dir=tmp_path / "run", cpu=True)
    assert res.last_step == 6 and len(res.val_history) == 3
    m = res.gen_metrics["overall"]
    assert {"bleu", "chrf", "exact_match"} <= set(m)
    best = res.best_dir
    assert json.loads((best / "meta.json").read_text())["step"] == res.best_step
    assert HeadVocab.load(best / "graph_vocab.yaml").raw == hv.raw
    fresh = tiny_model(hv, cfg)
    load_best(best, model=fresh)
    assert all(torch.equal(v, fresh.state_dict()[k]) for k, v in model.state_dict().items())


def test_overfit_through_train(hv, tmp_path):
    import importlib

    cfg = tiny_cfg(tmp_path, "train.max_steps=300", "train.warmup_steps=10", "train.eval_every=100",
                   "train.gen_eval_every=300", "train.log_every=100", "train.batch_size=8")
    tok = FakeTokenizer()
    ds = build_datasets(cfg, tok, row_loader=fake_rows)
    sub = importlib.import_module("scripts.train").overfit_subset(ds["train"], 8, seed=0)
    task = RendererTask(cfg, tok)
    res = train(cfg, tiny_model(hv, cfg), tok, {"train": sub, "val": sub}, run_dir=tmp_path / "run",
                overfit=True, cpu=True, task=task)
    ok, msg = task.overfit_verdict(res)
    assert ok, msg
    m = res.gen_metrics["overall"]
    if "faithful" in m:  # needs Node + the validator; the rule-based column comes with it
        assert m["faithful"] == 1.0 and m["rule_faithful"] == 1.0
    print(format_render_table(res.gen_metrics))


def test_merge_rule_and_table():
    metrics = {"overall": {"n": 2, "validity": 1.0, "bleu": 50.0, "chrf": 60.0, "exact_match": 0.5, "faithful": 1.0},
               "per_type": {"flowchart": {"n": 2, "validity": 1.0, "bleu": 50.0, "chrf": 60.0, "exact_match": 0.5,
                                          "faithful": 1.0}}}
    rule = {"overall": {"validity": 1.0, "exact_match": 0.0, "faithful": 1.0},
            "per_type": {"flowchart": {"validity": 1.0, "exact_match": 0.0, "faithful": 1.0}, "gantt": {}}}
    merge_rule(metrics, rule)
    assert metrics["overall"]["rule_exact_match"] == 0.0 and "gantt" not in metrics["per_type"]
    table = format_render_table(metrics)
    assert "rule_faithful" in table and "100.0%" in table
