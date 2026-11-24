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
