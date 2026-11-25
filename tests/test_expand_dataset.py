"""Pure helpers of scripts/expand_dataset (structured PR 1)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "expand_dataset"))

from checks import (ShingleIndex, code_key, code_vocab, is_dutch, mermaid_type, needs_rewrite,  # noqa: E402
                    prompt_named_types, prompt_type_mismatch, rewrite_problems, shingles, template_ngrams)

SEQ = """sequenceDiagram
    participant Customer
    participant PaymentGateway
    Customer->>PaymentGateway: Submit Payment
    PaymentGateway-->>Customer: Confirm Payment"""


def test_mermaid_type_map():
    assert mermaid_type("flowchart-v2") == "flowchart"
    assert mermaid_type("sequence") == "sequenceDiagram"
    assert mermaid_type("er") == "erDiagram"
    assert mermaid_type(None) is None
    assert mermaid_type("pie") is None


def test_prompt_named_types():
    assert prompt_named_types("Using a sequence diagram, show a login") == {"sequenceDiagram"}
    assert prompt_named_types("Draw an ER diagram of a library") == {"erDiagram"}
    assert prompt_named_types("Create a mind map about cheese") == {"mindmap"}
    assert prompt_named_types("Show the sequence of events at checkout") == set()  # "sequence of", not a type
    assert prompt_named_types("Draw the states of an order rather than a generic flowchart") == set()


def test_prompt_type_mismatch():
    assert prompt_type_mismatch("login flowchart: enter password", "sequenceDiagram")
    assert not prompt_type_mismatch("login sequence diagram", "sequenceDiagram")
    assert not prompt_type_mismatch("model the order lifecycle", "stateDiagram")  # names no type


def test_is_dutch_ignores_syntax_and_one_letter_ids():
    dutch = "sequenceDiagram\n participant G as Gebruiker\n participant A as App\n G->>A: Deelt de link met collega"
    assert is_dutch("sequence diagram van een gebruiker die een document opslaat", dutch)
    assert not is_dutch("sequence diagram of a user saving a document", SEQ)


def test_code_key_and_near_dup():
    assert code_key("graph TD\n  A-->B") == code_key("graph   TD\nA --> B")
    idx = ShingleIndex()
    idx.add("x", shingles(SEQ))
    k, j = idx.best(shingles(SEQ.replace("Submit", "Send")))
    assert k == "x" and 0.6 < j < 1
    assert idx.best(shingles("mindmap\n root((Cheese))\n  Brie"))[1] < 0.1


def test_code_vocab_splits_identifiers_and_drops_syntax():
    v = code_vocab(SEQ)
    assert {"customer", "payment", "gateway", "submit", "confirm"} <= v
    assert "participant" not in v and "sequencediagram" not in v


def test_needs_rewrite():
    assert needs_rewrite("anything at all of a normal twenty word length " * 2, "jeronimo")
    assert needs_rewrite("mindmap about cheese", "lucas")
    assert needs_rewrite("word " * 60, "corefidelity")
    assert not needs_rewrite("word " * 25, "ali-thowfeek")


def test_rewrite_problems():
    good = ("Create a sequence diagram where the Customer submits a payment to the Payment Gateway, "
            "which then confirms the payment back to the Customer.")
    assert rewrite_problems(good, SEQ, "sequenceDiagram", set()) == []
    probs = rewrite_problems("Create a sequence diagram where the Customer pays and the Bank Server answers "
                             "with a receipt for the payment made earlier today.", SEQ, "sequenceDiagram", set())
    assert any("not in the code" in p for p in probs)
    assert any("words" in p for p in rewrite_problems("A sequence diagram of a Customer payment.", SEQ,
                                                       "sequenceDiagram", set()))
    assert any("diagram type" in p for p in rewrite_problems(good.replace("sequence diagram", "picture"), SEQ,
                                                              "sequenceDiagram", set()))
    tmpl = {"keep participants explicit and"}
    assert any("template" in p for p in rewrite_problems(good + " Keep participants explicit and clear.", SEQ,
                                                          "sequenceDiagram", tmpl))


def test_template_ngrams():
    prompts = ["keep participants explicit and preserve order of A"] * 20 + ["something else entirely here"]
    t = template_ngrams(prompts, n=5, min_count=20)
    assert "keep participants explicit and preserve" in t
    assert not any("something" in g for g in t)


# ---------------------------------------------------------------- group-aware split

def _rows(n, t="mindmap", src="lucas"):
    return [{"diagram_type": t, "source": src, "source_id": str(i), "split": None,
             "output": f"mindmap\n  root((Topic{i}))\n    Branch{i}a\n    Branch{i}b\n    Leaf{i}"} for i in range(n)]


def _vecs(n, same=()):
    """Orthogonal unit vectors, except pairs in `same`, which get the same vector."""
    import torch
    v = torch.eye(n)
    for a, b in same:
        v[b] = v[a]
    return v


def test_near_dup_groups_links_prompt_and_code_duplicates():
    from stages import near_dup_groups
    rows = _rows(6)
    rows[4]["output"] = rows[3]["output"]          # code duplicate: 3 ~ 4
    groups = near_dup_groups(rows, _vecs(6, same=[(0, 1), (1, 2)]))  # prompt chain: 0 ~ 1 ~ 2
    assert sorted(sorted(g) for g in groups) == [[0, 1, 2], [3, 4], [5]]


def test_near_dup_groups_stay_within_type():
    from stages import near_dup_groups
    rows = _rows(2) + _rows(2, t="gantt")
    for r in rows[2:]:
        r["source_id"] += "g"
    groups = near_dup_groups(rows, _vecs(4, same=[(0, 2)]))  # same prompt vector, different types
    assert sorted(sorted(g) for g in groups) == [[0], [1], [2], [3]]


def test_assign_group_splits_keeps_groups_together_and_hits_targets():
    from stages import assign_group_splits
    rows = _rows(100)
    groups = [[0, 1, 2]] + [[i] for i in range(3, 100)]
    stats = assign_group_splits(rows, groups)
    splits = [r["split"] for r in rows]
    assert len({splits[0], splits[1], splits[2]}) == 1
    assert splits.count("test") == 10 and splits.count("val") == 10 and splits.count("train") == 80
    # the 3-row group is over 2% of 100 rows, so it goes to train
    assert splits[0] == "train" and stats["mindmap"]["big_to_train"] == 3


def test_assign_group_splits_is_deterministic():
    from stages import assign_group_splits
    a, b = _rows(50), _rows(50)
    assign_group_splits(a, [[i] for i in range(50)])
    assign_group_splits(b, [[i] for i in reversed(range(50))])
    assert [r["split"] for r in a] == [r["split"] for r in b]


def test_assign_group_splits_shares_a_short_pool_between_val_and_test():
    from stages import assign_group_splits
    rows = _rows(100)
    # one 90-row group (goes to train) and 10 singletons: too few for 10 val + 10 test
    stats = assign_group_splits(rows, [list(range(90))] + [[i] for i in range(90, 100)])
    splits = [r["split"] for r in rows]
    assert splits.count("val") == 5 and splits.count("test") == 5
    assert stats["mindmap"]["big_to_train"] == 90
