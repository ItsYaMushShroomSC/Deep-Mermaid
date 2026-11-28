import pytest
import torch

from deep_mermaid.contracts import IGNORE_INDEX, Batch, Example


def make_batch() -> Batch:
    pad, bos, eos = 0, 1, 2
    # Example 0: src 3 tokens, code [5, 6]; Example 1: src 2 tokens, code [7]
    return Batch(
        src_ids=torch.tensor([[10, 11, 12], [13, 14, pad]]),
        src_mask=torch.tensor([[1, 1, 1], [1, 1, 0]]),
        tgt_in=torch.tensor([[bos, 5, 6], [bos, 7, pad]]),
        labels=torch.tensor([[5, 6, eos], [7, eos, IGNORE_INDEX]]),
        diagram_type=["flowchart", "sequenceDiagram"],
    )


def test_valid_batch_passes():
    b = make_batch()
    b.validate()
    assert len(b) == 2


def test_to_keeps_every_field():
    b = make_batch()
    moved = b.to("cpu")
    assert moved is not b
    for name in ("src_ids", "src_mask", "tgt_in", "labels"):
        assert torch.equal(getattr(moved, name), getattr(b, name))
        assert getattr(moved, name).device.type == "cpu"
    assert moved.diagram_type == b.diagram_type


def test_labels_are_tgt_in_shifted_left():
    b = make_batch()
    real = b.labels != IGNORE_INDEX
    # Wherever both positions are real, labels[t] == tgt_in[t+1].
    both = real[:, :-1] & (b.labels[:, 1:] != IGNORE_INDEX)
    assert torch.equal(b.labels[:, :-1][both], b.tgt_in[:, 1:][both])


@pytest.mark.parametrize("mutate, msg", [
    (lambda b: setattr(b, "src_mask", b.src_mask[:, :2]), "src_mask"),
    (lambda b: setattr(b, "labels", b.labels[:, :2]), "labels"),
    (lambda b: setattr(b, "diagram_type", ["flowchart"]), "diagram_type"),
    (lambda b: setattr(b, "src_ids", b.src_ids.float()), "torch.long"),
    (lambda b: setattr(b, "src_mask", torch.tensor([[1, 2, 1], [1, 1, 0]])), "0/1"),
    (lambda b: setattr(b, "labels", torch.full_like(b.labels, IGNORE_INDEX)), "target label"),
    (lambda b: setattr(b, "tgt_in", b.tgt_in[:1]), "labels"),
])
def test_invalid_batches_raise(mutate, msg):
    b = make_batch()
    mutate(b)
    with pytest.raises(ValueError, match=msg):
        b.validate()


def test_example_shape():
    ex: Example = {"id": "0123456789ab", "text": "a", "code": "graph TD\n A-->B", "diagram_type": "flowchart",
                   "source": "Celiadraw/text-to-mermaid"}
    assert set(ex) == Example.__required_keys__
    assert Example.__optional_keys__ == {"graph", "code_renamed"}  # structure-aware model only (v7+)
