import logging

import pytest

from deep_mermaid.config import DataConfig
from deep_mermaid.contracts import IGNORE_INDEX
from deep_mermaid.data.collate import Collator
from deep_mermaid.data.dataset import MermaidDataset, special_tokens


def ex(text, code, t="flowchart"):
    return {"id": text, "text": text, "code": code, "diagram_type": t, "source": "s"}


# FakeTokenizer: whitespace tokens; source = prefix words + text words + <|endoftext|>.
CFG = DataConfig(max_src_len=6, max_tgt_len=4, instruct_prefix="P: ")


def test_overlong_pairs_dropped(fake_tokenizer):
    sp = special_tokens(fake_tokenizer)
    exs = [
        ex("a b", "x y z"),            # src 4, tgt 3+1=4 -> kept (EOS fits exactly)
        ex("a b", "x y z w"),          # tgt 4+1=5 > 4 -> dropped
        ex("a b c d e f", "x"),        # src 1+6+1=8 > 6 -> dropped
    ]
    ds = MermaidDataset(exs, fake_tokenizer, CFG, sp, "train")
    assert len(ds) == 1 and ds.examples == [exs[0]]
    assert ds.drops == {"overlong_src": 1, "overlong_tgt": 1}
    assert ds.n_dropped == 2


def test_val_drop_warns(fake_tokenizer, caplog):
    sp = special_tokens(fake_tokenizer)
    with caplog.at_level(logging.WARNING):
        MermaidDataset([ex("a", "x y z w")], fake_tokenizer, CFG, sp, "val")
    assert any("eval set is smaller" in r.message for r in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        MermaidDataset([ex("a", "x y z w")], fake_tokenizer, CFG, sp, "train")
    assert not any(r.levelno >= logging.WARNING for r in caplog.records)


def test_examples_align_with_items(fake_tokenizer):
    sp = special_tokens(fake_tokenizer)
    exs = [ex("a", "x", "flowchart"), ex("b", "y y y y y", "gantt"), ex("c", "z", "mindmap")]
    ds = MermaidDataset(exs, fake_tokenizer, CFG, sp, "test")
    assert [e["id"] for e in ds.examples] == ["a", "c"]
    assert [ds[i]["diagram_type"] for i in range(len(ds))] == ["flowchart", "mindmap"]


# --- real Qwen tokenizer (skips when it can't be downloaded) ---

CODE = ("sequenceDiagram\n  participant User\n  participant Shopping Cart\n\n"
        "  User->>Shopping Cart: Add Item\n  User->>Shopping Cart: Proceed to Checkout")


@pytest.mark.network
def test_qwen_special_ids(qwen_tokenizer):
    sp = special_tokens(qwen_tokenizer)
    assert (sp.bos_id, sp.eos_id, sp.pad_id) == (151644, 151645, 151643)
    src = qwen_tokenizer("hi")["input_ids"]
    assert src[-1] == sp.pad_id  # Qwen appends <|endoftext|>, which is also pad


@pytest.mark.network
def test_qwen_round_trip(qwen_tokenizer):
    sp = special_tokens(qwen_tokenizer)
    cfg = DataConfig()
    ds = MermaidDataset([ex("Design a sequence diagram for checkout.", CODE, "sequenceDiagram")],
                        qwen_tokenizer, cfg, sp, "train")
    b = Collator(sp)([ds[0]])
    b.validate()
    labels = [t for t in b.labels[0].tolist() if t != IGNORE_INDEX]
    assert labels[-1] == sp.eos_id
    assert qwen_tokenizer.decode(labels[:-1]) == CODE
    assert b.src_mask[0].sum() == b.src_ids.shape[1]  # single example: no padding
    assert qwen_tokenizer.decode(b.src_ids[0].tolist()).startswith(cfg.instruct_prefix)
