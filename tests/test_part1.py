"""Structured PR 5a: head vocab, graph targets, Part 1 model, matching and losses."""

import pytest
import torch

from deep_mermaid.config import Part1Config
from deep_mermaid.contracts import IGNORE_INDEX
from deep_mermaid.data.dataset import SpecialTokens
from deep_mermaid.data.graph_targets import GraphCollator, GraphTargetError, build_target
from deep_mermaid.graph.head_vocab import LABEL, NONE, REL_LABEL, HeadVocab
from deep_mermaid.graph.schema import Entity, Graph, Relation
from deep_mermaid.graph.vocab import OTHER
from deep_mermaid.modeling.part1 import MASKED, StructuralPredictor
from deep_mermaid.training.part1_loss import Part1Criterion, hungarian

VOCAB_SIZE, HIDDEN = 64, 16
SPECIALS = SpecialTokens(pad_id=0, bos_id=1, eos_id=2)


@pytest.fixture(scope="module")
def hv():
    return HeadVocab.load("deep_mermaid/graph/vocab.yaml")


class WordTok:
    """Whitespace tokenizer with ids in [3, VOCAB_SIZE)."""

    def __init__(self):
        self.ids = {}

    def __call__(self, s: str) -> list[int]:
        out = []
        for w in s.split():
            if w not in self.ids:
                self.ids[w] = 3 + len(self.ids)
                assert self.ids[w] < VOCAB_SIZE
            out.append(self.ids[w])
        return out

    def decode(self, ids, skip_special_tokens=False):
        inv = {v: k for k, v in self.ids.items()}
        return " ".join(inv.get(i, f"<{i}>") for i in ids if i >= 3)


def flowchart():
    return Graph("flowchart", {"direction": "TB"}, [
        Entity("node", "Start here", {"shape": "round"}),
        Entity("node", "Check", {"shape": "diamond"}),
        Entity("node", "Done", {"shape": "rect"}),
    ], [
        Relation(0, 1, "solid", "", {"head": "arrow", "both_ends": False}),
        Relation(1, 2, "solid", "yes", {"head": "arrow", "both_ends": False}),
    ])


def class_diagram():
    return Graph("classDiagram", {"direction": "TB"}, [
        Entity("class", "Book", {"annotation": "none", "members": "+title"}),
        Entity("class", "Shelf", {"annotation": "interface", "members": ""}),
    ], [Relation(1, 0, "association", "holds", {"card_src": "1", "card_tgt": "*"})])


def gantt():
    return Graph("gantt", {"dateFormat": "YYYY-MM-DD", "excludes": "", "title": "Plan"}, [
        Entity("section", "Build"),
        Entity("task", "Code", {"active": False, "crit": True, "done": False, "milestone": False, "timing": "3d"}),
    ], [Relation(0, 1, "contains")])


def state():
    return Graph("stateDiagram", {"direction": "TB"}, [
        Entity("start"), Entity("state", "Idle", {"shape": "default"}), Entity("end"),
    ], [Relation(0, 1, "transition"), Relation(1, 1, "transition", "retry"), Relation(1, 2, "transition")])


GRAPHS = [flowchart, class_diagram, gantt, state]


# --------------------------------------------------------------------- head vocab

def test_head_vocab_union_and_masks(hv):
    assert hv.relation_kind.values[0] == NONE
    assert len(hv.types) == 7 and hv.fields[:2] == [LABEL, REL_LABEL]
    for head in [hv.entity_kind, hv.relation_kind, *hv.entity_attrs.values()]:
        other = head.index[("str", OTHER)]
        assert all(bool(m[other]) for m in head.masks.values())  # unseen val/test values keep a target
    kind = hv.entity_kind
    assert kind.masks["classDiagram"][kind.id("class")] and not kind.masks["flowchart"][kind.id("class")]
    shape = hv.entity_attrs["shape"]  # shared by flowchart, state and mindmap
    assert shape.masks["mindmap"][shape.id("cloud")] and not shape.masks["flowchart"][shape.id("cloud")]
    done = hv.entity_attrs["done"]
    assert done.id(True) != done.id("True") and done.id("True") == done.id(OTHER)


# -------------------------------------------------------------------- targets

def test_build_target(hv):
    tok = WordTok()
    t = build_target(flowchart(), hv, tok)
    assert t.type_id == hv.type_id("flowchart")
    assert t.kind == [hv.entity_kind.id("node")] * 3
    assert t.ent_attrs["shape"] == [hv.entity_attrs["shape"].id(s) for s in ("round", "diamond", "rect")]
    assert t.ent_attrs["annotation"] == [IGNORE_INDEX] * 3
    assert [(i, f) for i, f, _ in t.ent_text] == [(0, 0), (1, 0), (2, 0)]
    assert t.ent_text[0][2] == tok("Start here")
    assert t.rel_text == [(1, hv.field_id(REL_LABEL), tok("yes"))]
    assert t.graph_attrs["direction"] == hv.graph_attrs["direction"].id("TB")
    assert t.graph_attrs["dateFormat"] == IGNORE_INDEX

    c = build_target(class_diagram(), hv, tok)
    members = hv.field_id("members")
    assert [(i, f) for i, f, _ in c.ent_text] == [(0, 0), (0, members), (1, 0), (1, members)]
    assert c.ent_text[-1][2] == []  # empty members: the decoder must learn to write just EOS
    g = build_target(gantt(), hv, tok)
    assert {f for f, _ in g.graph_text} == {hv.field_id("title"), hv.field_id("excludes")}


def test_build_target_rejects_broken_graphs(hv):
    g = flowchart()
    g.relations.append(Relation(0, 1, "solid", "again", {"head": "arrow", "both_ends": False}))
    with pytest.raises(GraphTargetError, match="same ordered pair"):
        build_target(g, hv, WordTok())
    g = flowchart()
    g.entities[0].label = " ".join(f"w{i}" for i in range(17))
    with pytest.raises(GraphTargetError, match="cap 16"):
        build_target(g, hv, WordTok())


def items(hv, graphs=GRAPHS, seed=0, tok=None):
    tok, gen = tok or WordTok(), torch.Generator().manual_seed(seed)
    out = []
    for k, make in enumerate(graphs):
        g = make()
        S = 4 + k
        out.append({"src_ids": list(range(3, 3 + S)), "diagram_type": g.diagram_type,
                    "memory": torch.randn(S, HIDDEN, generator=gen), "target": build_target(g, hv, tok)})
    return out


def label_table(its):
    labels = sorted({lbl for it in its for lbl in it["target"].labels if lbl})
    gen = torch.Generator().manual_seed(1)
    table = torch.nn.functional.normalize(torch.randn(len(labels), HIDDEN, generator=gen), dim=-1)
    return table, {s: i for i, s in enumerate(labels)}


def test_collate(hv):
    its = items(hv)
    table, index = label_table(its)
    b = GraphCollator(SPECIALS, table, index)(its)
    assert b.ent_counts == [3, 2, 2, 3] and b.ent_kind.shape == (10,)
    assert b.memory.shape == (4, 7, HIDDEN) and b.src_mask.sum(1).tolist() == [4, 5, 6, 7]
    assert b.rel_batch.tolist() == [0, 0, 1, 2, 3, 3, 3]
    assert b.ent_has_label.tolist() == [True] * 7 + [False, True, False]  # state start/end have no label
    assert torch.all(b.ent_label_emb[7] == 0) and torch.allclose(b.ent_label_emb[8], table[index["Idle"]])
    # text: owners are global indices; tokens_in is shifted right of labels
    et = b.ent_text
    assert et.owner.tolist()[:3] == [0, 1, 2]
    assert et.tokens_in[0, 1:3].tolist() == et.labels[0, :2].tolist() and et.labels[0, 2] == SPECIALS.eos_id
    assert b.rel_text.owner.tolist() == [1, 2, 5]  # "yes", "holds", "retry"
    assert b.rel_has_label.nonzero().squeeze(-1).tolist() == [1, 2, 5]
    assert b.graph_text.owner.tolist() == [2, 2]
    moved = b.to("cpu")
    assert moved.ent_attrs.keys() == b.ent_attrs.keys() and len(moved.ent_text) == len(et)


# ---------------------------------------------------------------------- model

def tiny_cfg(**kw):
    base = dict(n_queries=8, d_model=32, n_layers=2, n_heads=4, d_ff=64, dropout=0.0, label_layers=1)
    return Part1Config(**{**base, **kw})


def tiny_model(hv, seed=0, **kw):
    torch.manual_seed(seed)
    return StructuralPredictor(tiny_cfg(**kw), hv, VOCAB_SIZE, HIDDEN)


def test_forward_shapes_and_masks(hv):
    its = items(hv)
    b = GraphCollator(SPECIALS)(its)
    model = tiny_model(hv)
    out = model(b, type_ids=b.type_ids)
    assert len(out.layers) == 2
    so = out.final
    assert so.q.shape == (4, 8, 32) and so.exist.shape == (4, 8) and so.label_emb.shape == (4, 8, HIDDEN)
    assert out.memory.shape == (4, 8, 32) and out.type_logits.shape == (4, 7)
    cls = hv.entity_kind.id("class")
    assert so.kind[0, :, cls].max() == MASKED and so.kind[1, :, cls].min() > MASKED  # flowchart vs class
    with pytest.raises(ValueError, match="no cached memory"):
        b.memory = None
        model(b)


def test_hungarian_recovers_a_known_assignment(hv):
    its = items(hv, [flowchart])
    table, index = label_table(its)
    b = GraphCollator(SPECIALS, table, index)(its)
    model = tiny_model(hv)
    so = model(b, type_ids=b.type_ids).final
    want = [5, 2, 7]  # gold entity j should land on slot want[j]
    so.label_emb = torch.zeros_like(so.label_emb)
    so.label_emb[0, want] = b.ent_label_emb
    so.exist = torch.full_like(so.exist, -5.0)
    so.exist[0, want] = 5.0
    m = hungarian(so, b, model.cfg)
    assert m.slot.tolist() == want and m.batch.tolist() == [0, 0, 0]


def test_slot_losses_vanish_for_a_perfect_prediction(hv):
    its = items(hv)
    table, index = label_table(its)
    b = GraphCollator(SPECIALS, table, index)(its)
    model = tiny_model(hv)
    so = model(b, type_ids=b.type_ids).final
    big = 50.0
    with torch.no_grad():
        so.exist.fill_(-big)
        so.kind.fill_(-big)
        for lg in [*so.ent_attrs.values(), *so.graph_attrs.values()]:
            lg.fill_(-big)
        start = 0
        for bi, n in enumerate(b.ent_counts):
            for j in range(n):
                g, s = start + j, j  # gold entity j on slot j
                so.exist[bi, s] = big
                so.kind[bi, s, b.ent_kind[g]] = big
                for name, lg in so.ent_attrs.items():
                    if b.ent_attrs[name][g] != IGNORE_INDEX:
                        lg[bi, s, b.ent_attrs[name][g]] = big
                so.label_emb[bi, s] = b.ent_label_emb[g] if b.ent_has_label[g] else so.label_emb[bi, s]
            for name, lg in so.graph_attrs.items():
                if b.graph_attrs[name][bi] != IGNORE_INDEX:
                    lg[bi, b.graph_attrs[name][bi]] = big
            start += n
    crit = Part1Criterion(model.cfg)
    m = hungarian(so, b, model.cfg)
    assert m.slot.tolist() == [j for n in b.ent_counts for j in range(n)]
    with torch.no_grad():
        parts, rel_pv = crit.slot_losses(model, so, b, m)
    for k in ("exist", "kind", "attr", "label_cos", "graph_attr"):
        assert parts[k].item() < 1e-4, (k, parts[k].item())
    assert rel_pv.shape == (7, 32)


def test_loss_backprops_to_every_trainable_part(hv):
    its = items(hv)
    table, index = label_table(its)
    b = GraphCollator(SPECIALS, table, index)(its)
    model = tiny_model(hv)
    out = model(b, type_ids=b.type_ids, criterion=Part1Criterion(model.cfg))
    assert torch.isfinite(out.loss)
    assert set(out.parts) == {"exist", "kind", "attr", "has_label", "label_cos", "rel", "rel_attr", "graph_attr",
                              "text", "type"}
    out.loss.backward()
    for name in ("queries.weight", "bridge.0.weight", "exist_head.weight", "pair_mlp.0.weight",
                 "rel_kind_head.weight", "label_decoder.token_emb.weight", "label_decoder.field_emb.weight",
                 "type_head.weight", "label_emb_head.weight", "has_label_head.weight",
                 "rel_has_label_head.weight"):
        p = dict(model.named_parameters())[name]
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_state_dict_round_trip(hv):
    a, b = tiny_model(hv, seed=0), tiny_model(hv, seed=1)
    b.load_trainable_state_dict(a.trainable_state_dict())
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    assert not any(k.startswith("mask_") for k in a.trainable_state_dict())


# ---------------------------------------------------------------- label cache

def test_label_embeddings_are_normalized_and_padding_free(tmp_path, fake_tokenizer):
    from tests.conftest import make_tiny_model
    from deep_mermaid.training.label_cache import build_or_load, embed_labels

    enc = make_tiny_model().encoder
    labels = ["Start", "a much longer label here", "Done"]
    together = embed_labels(enc, fake_tokenizer, labels, "cpu")
    alone = torch.cat([embed_labels(enc, fake_tokenizer, [s], "cpu") for s in labels])
    assert torch.allclose(together, alone, atol=1e-5)  # right padding never changes a label's embedding
    assert torch.allclose(together.norm(dim=-1), torch.ones(3))
    table, index = build_or_load(enc, fake_tokenizer, labels + ["Start"], "tiny", tmp_path, "cpu")
    assert table.shape[0] == 3 and torch.allclose(table[index["Done"]], together[2], atol=1e-5)
    again, _ = build_or_load(enc, fake_tokenizer, labels, "tiny", tmp_path, "cpu")  # from disk
    assert torch.equal(table, again) and len(list(tmp_path.glob("labels-*.pt"))) == 1


# ---------------------------------------------------------------- tiny overfit

@pytest.fixture(scope="module")
def trained(hv):
    """A tiny model trained on the 4 graphs, with its batch and tokenizer."""
    tok = WordTok()
    its = items(hv, tok=tok)
    table, index = label_table(its)
    b = GraphCollator(SPECIALS, table, index)(its)
    model = tiny_model(hv)
    crit = Part1Criterion(model.cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(300):
        out = model(b, type_ids=b.type_ids, criterion=crit)
        opt.zero_grad()
        out.loss.backward()
        opt.step()
    return model.eval(), b, tok, crit


def test_overfits_four_graphs(trained):
    """Learns 4 graphs (4 types) exactly: existence, kinds, attrs, relations and teacher-forced text."""
    model, b, _, crit = trained
    with torch.no_grad():
        out = model(b, criterion=crit)  # type from the type head
        so = out.final
        assert out.type_ids.tolist() == b.type_ids.tolist()
        keep = so.exist > 0
        assert keep.sum(1).tolist() == b.ent_counts
        m = hungarian(so, b, model.cfg)
        assert keep[m.batch, m.slot].all()
        assert torch.equal(so.kind[m.batch, m.slot].argmax(-1), b.ent_kind)
        for name, lg in so.ent_attrs.items():
            t = b.ent_attrs[name]
            ok = t != IGNORE_INDEX
            assert torch.equal(lg[m.batch, m.slot].argmax(-1)[ok], t[ok]), name
        # every ordered pair of kept slots gets the right relation (or none)
        start = 0
        for bi, n in enumerate(b.ent_counts):
            slots = m.slot[start: start + n]
            si, sj = slots.repeat_interleave(n), slots.repeat(n)
            pred = model.rel_kind_logits(model.pair_vectors(so.q[bi, si], so.q[bi, sj]),
                                         b.type_ids[bi].repeat(n * n)).argmax(-1).view(n, n)
            gold = torch.zeros(n, n, dtype=torch.long)
            r = b.rel_batch == bi
            gold[b.rel_src[r], b.rel_tgt[r]] = b.rel_kind[r]
            assert torch.equal(pred, gold), bi
            start += n
        assert out.parts["text"] < 0.05


def test_decoding_reproduces_the_learned_graphs(trained):
    from deep_mermaid.graph.schema import graphs_equal
    from deep_mermaid.graph.vocab import apply_vocab
    from deep_mermaid.modeling.part1_decode import predict

    model, b, tok, _ = trained
    preds = predict(model, b, tok, SPECIALS.eos_id, SPECIALS.pad_id)  # type from the type head
    for p, make in zip(preds, GRAPHS):
        ok, why = graphs_equal(p.graph, apply_vocab(make(), model.hv.raw))
        assert ok, (make.__name__, why)
        assert all(x > 0.5 for x in p.exist_probs) and len(p.exist_probs) == len(make().entities)
    assert model.training is False


def test_graph_metrics(hv):
    from deep_mermaid.training.part1_eval import format_graph_table, graph_metrics

    gold = [flowchart(), state()]
    wrong = flowchart()
    wrong.entities[2].label = "Finished"          # 1 of 3 entities wrong, so 1 of 2 relations too
    m = graph_metrics([wrong, state()], gold, hv.raw)
    assert m["overall"]["graph_exact"] == 0.5 and m["overall"]["type_acc"] == 1.0
    f = m["per_type"]["flowchart"]
    assert f["graph_exact"] == 0.0 and f["entity_f1"] == pytest.approx(2 / 3) and f["relation_f1"] == 0.5
    assert m["per_type"]["stateDiagram"]["relation_f1"] == 1.0
    assert "overall" in format_graph_table(m)


def test_chunked_decoding_matches_one_chunk(trained):
    from deep_mermaid.modeling import part1_decode

    model, b, tok, _ = trained
    one = part1_decode.predict(model, b, tok, SPECIALS.eos_id, SPECIALS.pad_id)
    orig = part1_decode.TEXT_CHUNK
    try:
        part1_decode.greedy_text.__defaults__ = (3,)  # 3 texts per chunk
        small = part1_decode.predict(model, b, tok, SPECIALS.eos_id, SPECIALS.pad_id)
    finally:
        part1_decode.greedy_text.__defaults__ = (orig,)
    assert [p.graph.to_json() for p in one] == [p.graph.to_json() for p in small]


# ------------------------------------------------------------- hardening (PR 5d)

def test_text_loss_is_the_same_in_chunks(hv):
    its = items(hv)
    table, index = label_table(its)
    b = GraphCollator(SPECIALS, table, index)(its)
    model = tiny_model(hv)
    model.train()
    losses, grads = [], []
    for chunk in (512, 2):  # one chunk vs. checkpointed chunks of 2 rows
        model.cfg.text_chunk = chunk
        model.zero_grad()
        out = model(b, criterion=Part1Criterion(model.cfg))
        out.loss.backward()
        losses.append(out.parts["text"].item())
        grads.append(model.label_decoder.token_emb.weight.grad.clone())
    model.cfg.text_chunk = 512
    assert losses[0] == pytest.approx(losses[1], rel=1e-5)
    assert torch.allclose(grads[0], grads[1], atol=1e-6)


def test_loss_without_type_ids_uses_the_gold_type(hv):
    b = GraphCollator(SPECIALS)(items(hv))
    model = tiny_model(hv)
    out = model(b, criterion=Part1Criterion(model.cfg))
    assert torch.equal(out.type_ids, b.type_ids) and out.loss.item() < 1e3  # no -1e9-masked gold class


def test_collator_tolerates_labels_missing_from_the_cache(hv, caplog):
    its = items(hv)
    table, index = label_table(its)
    del index["Idle"]
    b = GraphCollator(SPECIALS, table, index)(its)
    assert torch.all(b.ent_label_emb[8] == 0) and bool(b.ent_has_label[8])  # still "has a label"
    assert "no cached embedding" in caplog.text


def test_kind_attrs_follow_the_folded_kinds():
    from deep_mermaid.graph.vocab import build_vocab

    common = Relation(0, 1, "solid", "", {"head": "arrow", "both_ends": False})
    rare = Relation(1, 0, "dotted", "", {"head": "open", "both_ends": True})
    g = Graph("flowchart", {"direction": "TB"}, [Entity("node", "A", {"shape": "rect"}),
                                                Entity("node", "B", {"shape": "rect"})], [common])
    v = build_vocab([g] * 5 + [Graph(g.diagram_type, g.attrs, g.entities, [common, rare])])["flowchart"]
    assert "dotted" not in v["relation_kinds"] and set(v["relation_kind_attrs"]) == {"solid", "other"}
    assert v["relation_kind_attrs"]["other"] == ["both_ends", "head"]


def test_label_fields_are_fixed_by_the_saved_vocab(hv):
    raw = {**hv.raw, "label_fields": ["label", "relation_label", "timing", "members", "attributes",
                                      "title", "excludes"]}
    reordered = HeadVocab.from_vocab(raw)
    assert reordered.field_id("timing") == 2  # the saved order wins over the code's
    assert HeadVocab.from_vocab(raw).raw["label_fields"] == raw["label_fields"]
    with pytest.raises(ValueError, match="not in this vocab's label_fields"):
        HeadVocab.from_vocab({**hv.raw, "label_fields": ["label", "relation_label"]})


# ---------------------------------------------------------------- contrastive label loss (label_loss=nce)

def _unit(x):
    return torch.nn.functional.normalize(x, dim=-1)


def test_label_nce_rewards_the_right_label_not_the_average():
    from deep_mermaid.training.part1_loss import label_nce

    gold = _unit(torch.randn(8, HIDDEN, generator=torch.Generator().manual_seed(0)))
    perfect = label_nce(gold, gold, tau=0.07)
    average = label_nce(_unit(gold.mean(0, keepdim=True)).expand(8, -1), gold, tau=0.07)
    assert perfect.item() < 0.1
    assert average.item() > 0.5 * torch.log(torch.tensor(8.0)).item()  # can't tell the labels apart
    assert average > perfect


def test_label_nce_repeated_labels_are_not_negatives():
    """Two gold entities with the same label: predicting it exactly costs nothing, not log 2."""
    from deep_mermaid.training.part1_loss import label_nce

    g = _unit(torch.randn(4, HIDDEN, generator=torch.Generator().manual_seed(1)))
    gold = torch.cat([g, g[:1]])  # label 0 appears twice
    assert label_nce(gold, gold, tau=0.07).item() < 0.1


def test_nce_criterion_parts_logging_and_backprop(hv):
    its = items(hv)
    table, index = label_table(its)
    b = GraphCollator(SPECIALS, table, index)(its)
    model = tiny_model(hv, label_loss="nce")
    out = model(b, type_ids=b.type_ids, criterion=Part1Criterion(model.cfg))
    assert torch.isfinite(out.loss)
    assert "label_nce" in out.parts and "label_cos" in out.parts  # label_cos: logged only, for comparison
    cos_only = model(b, type_ids=b.type_ids, criterion=Part1Criterion(tiny_cfg())).parts
    assert "label_nce" not in cos_only
    out.loss.backward()
    assert model.label_emb_head.weight.grad.abs().sum() > 0


def test_label_nce_is_finite_under_bf16_autocast():
    """Under bf16 a label's similarity with itself can round below SAME_LABEL_COS; it must still count."""
    from deep_mermaid.training.part1_loss import label_nce

    gold = _unit(torch.randn(64, 1024, generator=torch.Generator().manual_seed(2)))
    pred = _unit(gold + 0.3 * torch.randn(64, 1024, generator=torch.Generator().manual_seed(3)))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = label_nce(pred, gold, tau=0.07)
    assert torch.isfinite(loss), loss


def test_label_nce_skips_labels_without_an_embedding():
    """A label missing from the cache has a zero gold vector: it must be left out, not make the loss inf."""
    from deep_mermaid.training.part1_loss import label_nce

    gold = _unit(torch.randn(5, HIDDEN, generator=torch.Generator().manual_seed(4)))
    gold[2] = 0.0
    loss = label_nce(gold.clone(), gold, tau=0.07)
    assert torch.isfinite(loss) and loss.item() < 0.1
    assert label_nce(torch.zeros(3, HIDDEN), torch.zeros(3, HIDDEN), tau=0.07).item() == 0.0


# ---------------------------------------------------------------- decoding options

def test_merge_duplicate_entities():
    from deep_mermaid.modeling.part1_decode import merge_duplicate_entities

    g = Graph("sequenceDiagram", {}, [
        Entity("participant", "Idle"), Entity("participant", " Idle  "),  # same after normalize_label
        Entity("participant", "B"), Entity("message", "OK"), Entity("message", "OK"),
        Entity("participant", ""), Entity("participant", ""),           # unlabeled: never merged
    ], [
        Relation(0, 2, "contains"), Relation(1, 2, "contains"),   # the same once merged
        Relation(0, 1, "contains"),                               # self-loop only through the merge
        Relation(2, 2, "contains"),                               # a real self-loop stays
        Relation(3, 0, "from"), Relation(4, 1, "from"),           # messages stay two
    ])
    m, probs = merge_duplicate_entities(g, [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3])
    assert [e.label for e in m.entities] == ["Idle", "B", "OK", "OK", "", ""]
    assert probs == [0.9, 0.7, 0.6, 0.5, 0.4, 0.3]
    assert [(r.src, r.tgt, r.kind) for r in m.relations] == [
        (0, 1, "contains"), (1, 1, "contains"), (2, 0, "from"), (3, 0, "from")]


def test_decoding_options_on_the_learned_graphs(trained):
    from deep_mermaid.graph.schema import graphs_equal
    from deep_mermaid.graph.vocab import apply_vocab
    from deep_mermaid.modeling.part1_decode import predict

    model, b, tok, _ = trained
    args = (model, b, tok, SPECIALS.eos_id, SPECIALS.pad_id)
    for p, make in zip(predict(*args, merge_duplicates=True, link_threshold=0.5), GRAPHS):  # a confident model
        assert graphs_equal(p.graph, apply_vocab(make(), model.hv.raw))[0], make.__name__
        assert len(p.exist_probs) == len(p.graph.entities)
    assert all(not p.graph.relations for p in predict(*args, link_threshold=1.0))
    every = predict(*args, link_threshold=0.0)
    assert all(len(p.graph.relations) == len(p.graph.entities) ** 2 for p in every if p.graph.entities)


# ---------------------------------------------------------------- relation labels: contrastive loss, floor, metrics

def test_collator_gives_relation_label_embeddings(hv):
    its = items(hv)
    labels = sorted({lbl for it in its for lbl in (*it["target"].labels, *it["target"].rel_labels) if lbl})
    table = _unit(torch.randn(len(labels), HIDDEN, generator=torch.Generator().manual_seed(5)))
    b = GraphCollator(SPECIALS, table, {s: i for i, s in enumerate(labels)})(its)
    assert b.rel_label_emb.shape == (len(b.rel_kind), HIDDEN)
    norms = b.rel_label_emb.norm(dim=-1)
    assert torch.allclose(norms[b.rel_has_label], torch.ones(int(b.rel_has_label.sum())))
    assert (norms[~b.rel_has_label] == 0).all()


def test_rel_label_nce_part_and_backprop(hv):
    its = items(hv)
    labels = sorted({lbl for it in its for lbl in (*it["target"].labels, *it["target"].rel_labels) if lbl})
    table = _unit(torch.randn(len(labels), HIDDEN, generator=torch.Generator().manual_seed(5)))
    b = GraphCollator(SPECIALS, table, {s: i for i, s in enumerate(labels)})(its)
    assert bool(b.rel_has_label.any())
    off = tiny_model(hv)
    assert off.rel_label_emb_head is None
    assert "rel_label_nce" not in off(b, type_ids=b.type_ids, criterion=Part1Criterion(off.cfg)).parts
    model = tiny_model(hv, rel_label_loss="nce")
    out = model(b, type_ids=b.type_ids, criterion=Part1Criterion(model.cfg))
    assert torch.isfinite(out.parts["rel_label_nce"])
    out.loss.backward()
    assert model.rel_label_emb_head.weight.grad.abs().sum() > 0


def test_link_floor_connects_every_entity(trained):
    from deep_mermaid.modeling.part1_decode import predict

    model, b, tok, _ = trained
    args = (model, b, tok, SPECIALS.eos_id, SPECIALS.pad_id)
    for p in predict(*args, link_threshold=1.0, link_floor=0.0):  # no relation passes, the floor adds them
        g = p.graph
        touched = {r.src for r in g.relations} | {r.tgt for r in g.relations}
        if len(g.entities) > 1:
            assert touched == set(range(len(g.entities)))
            assert all(r.src != r.tgt for r in g.relations)
    assert all(not p.graph.relations for p in predict(*args, link_threshold=1.0, link_floor=1.0))


def test_relation_label_metrics(hv):
    from deep_mermaid.training.part1_eval import graph_metrics

    gold = flowchart()
    labeled = [r for r in gold.relations]
    for k, r in enumerate(labeled):
        r.label = f"step {k}"
    pred = flowchart()
    for r in pred.relations:
        r.label = "step 0"  # every relation right by ends, every label the same
    m = graph_metrics([pred], [gold], hv.raw)["overall"]
    n = len(gold.relations)
    assert m["relation_f1"] == 1.0
    assert m["rel_label_acc"] == pytest.approx(1 / n)
    assert m["rel_label_repeat"] == pytest.approx((n - 1) / n)
