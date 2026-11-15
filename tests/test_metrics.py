import pytest
import sacrebleu

from deep_mermaid.eval.metrics import compute_metrics, exact_match, format_table

FLOW = "graph TD\n    A[Start] --> B{Ok?}\n    B -->|yes| C[Done]\n    B -->|no| A"
SEQ = "sequenceDiagram\n    Alice->>Bob: Hello\n    Bob-->>Alice: Hi"
CLASS = "classDiagram\n    class Animal {\n        +String name\n    }\n    Animal <|-- Dog"
MIND = "mindmap\n  root((Plan))\n    Goals\n      Ship\n    Risks"


def test_identical_preds_score_100():
    refs = [FLOW, SEQ, CLASS]
    m = compute_metrics(refs, refs, ["flowchart", "sequenceDiagram", "classDiagram"])
    assert m["overall"]["bleu"] == pytest.approx(100.0)
    assert m["overall"]["chrf"] == pytest.approx(100.0)
    assert m["overall"]["exact_match"] == 1.0
    assert m["overall"]["type_acc"] == 1.0


def test_unrelated_preds_score_low():
    m = compute_metrics(["the quick brown fox", "lorem ipsum"], [FLOW, SEQ], ["flowchart", "sequenceDiagram"])
    assert m["overall"]["bleu"] < 5
    assert m["overall"]["chrf"] < 25
    assert m["overall"]["exact_match"] == 0.0


def test_bleu_chrf_match_sacrebleu_directly():
    preds = ["graph TD\n    A --> B", "sequenceDiagram\n    Alice->>Bob: Hey"]
    refs = [FLOW, SEQ]
    m = compute_metrics(preds, refs, ["flowchart", "sequenceDiagram"])
    assert m["overall"]["bleu"] == pytest.approx(sacrebleu.corpus_bleu(preds, [refs]).score)
    assert m["overall"]["chrf"] == pytest.approx(sacrebleu.corpus_chrf(preds, [refs]).score)


def test_exact_match_normalization():
    assert exact_match(FLOW.replace("\n", "\r\n"), FLOW)
    assert exact_match("\n".join(ln + "   " for ln in FLOW.split("\n")) + "\n\n", FLOW)
    assert exact_match("```mermaid\n" + FLOW + "\n```", FLOW)
    # indentation carries meaning (mindmap levels), so it must count
    assert not exact_match(MIND.replace("      Ship", "    Ship"), MIND)


def test_type_accuracy_and_confusion():
    preds = ["graph TD\n  A --> B", SEQ, "", "usecase\n  actor A"]
    refs = [FLOW, CLASS, SEQ, FLOW]
    types = ["flowchart", "classDiagram", "sequenceDiagram", "flowchart"]
    m = compute_metrics(preds, refs, types)
    assert m["per_type"]["flowchart"]["type_acc"] == 0.5  # graph -> flowchart counts, usecase doesn't
    assert m["per_type"]["classDiagram"]["type_acc"] == 0.0
    assert m["confusion"]["classDiagram"] == {"sequenceDiagram": 1}
    assert m["confusion"]["sequenceDiagram"] == {"other:empty": 1}
    assert m["confusion"]["flowchart"] == {"flowchart": 1, "other:usecase": 1}


def test_per_type_aggregation():
    preds = [FLOW, "graph LR\n  X --> Y", SEQ]
    refs = [FLOW, FLOW, SEQ]
    types = ["flowchart", "flowchart", "sequenceDiagram"]
    m = compute_metrics(preds, refs, types)
    assert m["per_type"]["flowchart"]["n"] == 2
    assert m["per_type"]["flowchart"]["exact_match"] == 0.5
    assert m["per_type"]["sequenceDiagram"]["exact_match"] == 1.0
    sub = sacrebleu.corpus_bleu(preds[:2], [refs[:2]]).score
    assert m["per_type"]["flowchart"]["bleu"] == pytest.approx(sub)  # corpus score over the subset
    assert m["overall"]["n"] == 3


def test_validity_keys_only_when_passed():
    m = compute_metrics([FLOW], [FLOW], ["flowchart"])
    assert "validity" not in m["overall"] and "ref_validity" not in m["overall"]
    m = compute_metrics([FLOW, SEQ], [FLOW, SEQ], ["flowchart", "sequenceDiagram"],
                        pred_valid=[True, False], ref_valid=[True, True])
    assert m["overall"]["validity"] == 0.5
    assert m["overall"]["ref_validity"] == 1.0
    assert m["per_type"]["sequenceDiagram"]["validity"] == 0.0


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        compute_metrics([FLOW], [FLOW, SEQ], ["flowchart"])
    with pytest.raises(ValueError):
        compute_metrics([FLOW], [FLOW], ["flowchart"], pred_valid=[True, False])


def test_format_table_has_every_type_and_overall():
    m = compute_metrics([FLOW, SEQ], [FLOW, SEQ], ["flowchart", "sequenceDiagram"], pred_valid=[True, True])
    table = format_table(m)
    for name in ("flowchart", "sequenceDiagram", "overall", "validity"):
        assert name in table
