import torch

from deep_mermaid.contracts import IGNORE_INDEX
from deep_mermaid.data.collate import Collator
from deep_mermaid.data.dataset import SpecialTokens

SP = SpecialTokens(pad_id=0, bos_id=1, eos_id=2)


def items():
    # Source ends with 0 (= pad id), like Qwen's trailing <|endoftext|>.
    return [
        {"src_ids": [10, 11, 12, 0], "tgt_ids": [20, 21, 22], "diagram_type": "flowchart"},
        {"src_ids": [13, 0], "tgt_ids": [23], "diagram_type": "gantt"},
    ]


def test_shapes_padding_and_specials():
    b = Collator(SP)(items())
    b.validate()
    assert b.src_ids.tolist() == [[10, 11, 12, 0], [13, 0, 0, 0]]
    assert b.tgt_in.tolist() == [[1, 20, 21, 22], [1, 23, 0, 0]]
    assert b.labels.tolist() == [[20, 21, 22, 2], [23, 2, IGNORE_INDEX, IGNORE_INDEX]]
    assert b.diagram_type == ["flowchart", "gantt"]


def test_src_mask_keeps_trailing_pad_id_token():
    b = Collator(SP)(items())
    # The real trailing token (id 0) is masked in; only true padding is masked out.
    assert b.src_mask.tolist() == [[1, 1, 1, 1], [1, 1, 0, 0]]


def test_labels_are_tgt_in_shifted_left():
    b = Collator(SP)(items())
    for row_in, row_lab in zip(b.tgt_in, b.labels):
        n = int((row_lab != IGNORE_INDEX).sum())
        assert row_in[0] == SP.bos_id
        assert torch.equal(row_in[1:n], row_lab[: n - 1])
        assert row_lab[n - 1] == SP.eos_id
