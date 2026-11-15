"""KV-cached generation must match the uncached path exactly (docs/plans/05a-kv-cache.md)."""

import pytest
import torch

from tests.conftest import TINY_VOCAB, make_tiny_model
from deep_mermaid.data.collate import Collator


def make_batch(model, src_lens=(5, 3, 7, 2), tgt_lens=(4, 6, 2, 5), seed=0):
    g = torch.Generator().manual_seed(seed)
    items = [{"src_ids": torch.randint(3, TINY_VOCAB, (s,), generator=g).tolist(),
              "tgt_ids": torch.randint(3, TINY_VOCAB, (t,), generator=g).tolist(),
              "diagram_type": "x"} for s, t in zip(src_lens, tgt_lens)]
    return Collator(model.specials)(items)


def both(model, b, **kw):
    return (model.generate(b.src_ids, b.src_mask, use_cache=True, **kw),
            model.generate(b.src_ids, b.src_mask, use_cache=False, **kw))


@pytest.fixture(scope="module")
def overfit():
    """Tiny model that has memorized 4 targets of different lengths (rows finish at different steps)."""
    model = make_tiny_model(dropout=0.0)
    targets = [[5, 9, 12], [20, 21, 22, 23, 24], [33], [40, 41, 40, 41, 40, 41]]
    g = torch.Generator().manual_seed(1)
    batch = Collator(model.specials)([{"src_ids": torch.randint(3, TINY_VOCAB, (4 + i,), generator=g).tolist(),
                                       "tgt_ids": t, "diagram_type": "x"} for i, t in enumerate(targets)])
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=3e-3)
    model.train()
    for _ in range(300):
        opt.zero_grad()
        model(batch).loss.backward()
        opt.step()
    return model, batch, targets


def test_step_logits_match_full_forward_at_every_position(tiny_model):
    """Teacher-forced incremental steps reproduce forward()'s logits, incl. source padding."""
    m = tiny_model.eval()
    b = make_batch(m, src_lens=(6, 2, 4, 1), tgt_lens=(7, 7, 7, 7))
    with torch.no_grad():
        full = m(b, return_logits=True).logits                       # (B, T, V)
        memory = m.encode(b.src_ids, b.src_mask)
        mkv, cache = m.decoder.precompute_memory_kv(memory), m.decoder.empty_cache()
        for pos in range(b.tgt_in.shape[1]):
            h = m.decoder.step(b.tgt_in[:, pos], pos, mkv, b.src_mask, cache)
            assert torch.allclose(m.decoder.logits(h), full[:, pos], atol=1e-5), pos


def test_greedy_identical_on_overfit_fixture(overfit):
    model, batch, targets = overfit
    cached, uncached = both(model, batch, temperature=0)
    assert cached == uncached == targets


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_greedy_identical_on_random_batches(tiny_model, seed):
    b = make_batch(tiny_model, seed=seed)
    cached, uncached = both(tiny_model, b, temperature=0, max_new_tokens=25)
    assert cached == uncached


@pytest.mark.parametrize("top_p", [None, 0.9])
def test_seeded_sampling_identical(tiny_model, top_p):
    b = make_batch(tiny_model)
    kw = dict(temperature=1.0, top_p=top_p, max_new_tokens=25)
    cached = tiny_model.generate(b.src_ids, b.src_mask, generator=torch.Generator().manual_seed(7), **kw)
    uncached = tiny_model.generate(b.src_ids, b.src_mask, generator=torch.Generator().manual_seed(7),
                                   use_cache=False, **kw)
    assert cached == uncached


def test_batch_of_one(tiny_model):
    b = make_batch(tiny_model, src_lens=(4,), tgt_lens=(3,))
    cached, uncached = both(tiny_model, b, temperature=0, max_new_tokens=20)
    assert cached == uncached and len(cached) == 1


def test_length_limits(tiny_model):
    b = make_batch(tiny_model)
    cached, uncached = both(tiny_model, b, temperature=0, max_new_tokens=3)
    assert cached == uncached and all(len(o) <= 3 for o in cached)
    # Past the position cap (max_tgt_positions=32): both stop at the cap.
    g = lambda: torch.Generator().manual_seed(0)
    cached = tiny_model.generate(b.src_ids, b.src_mask, temperature=1.0, max_new_tokens=10_000, generator=g())
    uncached = tiny_model.generate(b.src_ids, b.src_mask, temperature=1.0, max_new_tokens=10_000,
                                   generator=g(), use_cache=False)
    assert cached == uncached and all(len(o) <= tiny_model.decoder.max_positions for o in cached)


def test_step_rejects_positions_past_the_cap(tiny_model):
    m = tiny_model.eval()
    b = make_batch(m)
    with torch.no_grad():
        mkv = m.decoder.precompute_memory_kv(m.encode(b.src_ids, b.src_mask))
        with pytest.raises(ValueError, match="max_tgt_positions"):
            m.decoder.step(b.tgt_in[:, 0], m.decoder.max_positions, mkv, b.src_mask, m.decoder.empty_cache())


def test_restores_train_mode_and_adds_no_state():
    model = make_tiny_model(dropout=0.5)
    keys = list(model.state_dict())
    b = make_batch(model)
    model.eval()
    ref = model.generate(b.src_ids, b.src_mask, temperature=0, max_new_tokens=10)
    model.train()
    assert model.generate(b.src_ids, b.src_mask, temperature=0, max_new_tokens=10) == ref  # dropout off
    assert model.training and not model.encoder.training
    assert list(model.state_dict()) == keys
