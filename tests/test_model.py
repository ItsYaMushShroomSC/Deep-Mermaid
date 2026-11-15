import pytest
import torch
import torch.nn.functional as F

from tests.conftest import TINY_VOCAB, make_tiny_model
from deep_mermaid.contracts import IGNORE_INDEX, Batch
from deep_mermaid.data.collate import Collator

PAD, BOS, EOS = 0, 1, 2


def make_batch(model, src_lens=(5, 3, 4), tgt_lens=(4, 6, 2), seed=0) -> Batch:
    g = torch.Generator().manual_seed(seed)
    items = []
    for i, (s, t) in enumerate(zip(src_lens, tgt_lens)):
        items.append({
            "src_ids": torch.randint(3, TINY_VOCAB, (s,), generator=g).tolist(),
            "tgt_ids": torch.randint(3, TINY_VOCAB, (t,), generator=g).tolist(),
            "diagram_type": f"t{i}",
        })
    return Collator(model.specials)(items)


# ------------------------------------------------------------ frozen encoder

def test_encoder_frozen_and_stays_in_eval(tiny_model):
    enc_params = list(tiny_model.encoder.parameters())
    assert enc_params and not any(p.requires_grad for p in enc_params)
    tiny_model.train()
    assert tiny_model.training and tiny_model.decoder.training
    assert not tiny_model.encoder.training and not tiny_model.encoder.model.training


def test_gradients_flow_only_to_bridge_and_decoder(tiny_model):
    tiny_model.train()
    tiny_model(make_batch(tiny_model)).loss.backward()
    assert all(p.grad is None for p in tiny_model.encoder.parameters())
    assert all(p.grad is not None for p in tiny_model.bridge.parameters())
    assert tiny_model.decoder.token_emb.weight.grad is not None
    assert tiny_model.num_parameters(trainable_only=True) < tiny_model.num_parameters()


# ------------------------------------------------------------------ forward

def test_forward_loss_and_logits_shape(tiny_model):
    b = make_batch(tiny_model)
    b.validate()
    out = tiny_model(b)
    assert out.logits is None and torch.isfinite(out.loss)
    out = tiny_model(b, return_logits=True)
    assert out.logits.shape == (*b.tgt_in.shape, TINY_VOCAB)


@pytest.mark.parametrize("ls", [0.0, 0.1])
def test_loss_matches_full_logits_reference(ls):
    model = make_tiny_model(label_smoothing=ls).eval()
    b = make_batch(model)
    out = model(b, return_logits=True)
    ref = F.cross_entropy(out.logits.flatten(0, 1).float(), b.labels.flatten(),
                          ignore_index=IGNORE_INDEX, label_smoothing=ls)
    assert torch.allclose(out.loss, ref, atol=1e-6)


# ------------------------------------------------------------------ masking

def test_causal_mask(tiny_model):
    tiny_model.eval()
    b = make_batch(tiny_model, tgt_lens=(6, 6, 6))
    base = tiny_model(b, return_logits=True).logits
    t = 2
    b2 = Batch(b.src_ids, b.src_mask, b.tgt_in.clone(), b.labels, b.diagram_type)
    b2.tgt_in[:, t + 1:] = torch.randint(3, TINY_VOCAB, b2.tgt_in[:, t + 1:].shape)
    changed = tiny_model(b2, return_logits=True).logits
    assert torch.allclose(base[:, : t + 1], changed[:, : t + 1], atol=1e-5)
    assert not torch.allclose(base[:, t + 1:], changed[:, t + 1:], atol=1e-5)


def test_source_padding_is_ignored(tiny_model):
    tiny_model.eval()
    b = make_batch(tiny_model, src_lens=(6, 2, 4))
    base = tiny_model(b, return_logits=True).logits
    src = b.src_ids.clone()
    src[b.src_mask == 0] = torch.randint(3, TINY_VOCAB, (int((b.src_mask == 0).sum()),))
    changed = tiny_model(Batch(src, b.src_mask, b.tgt_in, b.labels, b.diagram_type), return_logits=True).logits
    assert torch.allclose(base, changed, atol=1e-5)


def test_target_padding_does_not_change_loss(tiny_model):
    tiny_model.eval()
    b = make_batch(tiny_model, tgt_lens=(2, 7, 4))
    base = tiny_model(b).loss
    tgt = b.tgt_in.clone()
    pad_pos = b.labels == IGNORE_INDEX
    tgt[pad_pos] = torch.randint(3, TINY_VOCAB, (int(pad_pos.sum()),))
    assert torch.allclose(base, tiny_model(Batch(b.src_ids, b.src_mask, tgt, b.labels, b.diagram_type)).loss)


# ------------------------------------------------------------- tied weights

def test_tied_weights_single_key_and_safetensors(tiny_model, tmp_path):
    from safetensors.torch import load_file, save_file

    h = torch.randn(3, 32)
    assert torch.equal(tiny_model.decoder.logits(h), h @ tiny_model.decoder.token_emb.weight.T)
    sd = tiny_model.trainable_state_dict()
    assert [k for k in sd if "token_emb" in k] == ["decoder.token_emb.weight"]
    # The embedding matrix appears exactly once: no separate (shared or copied) output head.
    W = tiny_model.decoder.token_emb.weight
    assert [k for k, v in sd.items() if v.shape == W.shape and torch.equal(v, W)] == ["decoder.token_emb.weight"]
    save_file(sd, tmp_path / "w.safetensors")
    assert set(load_file(tmp_path / "w.safetensors")) == set(sd)


# --------------------------------------------------------- checkpoint dicts

def test_trainable_state_dict_round_trip(tiny_model):
    tiny_model.eval()
    sd = tiny_model.trainable_state_dict()
    assert sd and not any(k.startswith("encoder.") for k in sd)
    fresh = make_tiny_model(seed=0).eval()          # same encoder weights (same seed)
    torch.manual_seed(123)
    for p in fresh.decoder.parameters():           # scramble decoder
        p.data.normal_()
    b = make_batch(tiny_model)
    assert not torch.allclose(fresh(b, return_logits=True).logits, tiny_model(b, return_logits=True).logits)
    fresh.load_trainable_state_dict(sd)
    assert torch.allclose(fresh(b, return_logits=True).logits, tiny_model(b, return_logits=True).logits)


def test_load_trainable_state_dict_errors(tiny_model):
    sd = tiny_model.trainable_state_dict()
    missing = {k: v for k, v in sd.items() if not k.startswith("bridge.")}
    with pytest.raises(KeyError, match="missing"):
        tiny_model.load_trainable_state_dict(missing)
    with pytest.raises(KeyError, match="encoder"):
        tiny_model.load_trainable_state_dict({**sd, "encoder.model.x": torch.zeros(1)})


# ------------------------------------------------- overfit + generate (key)

@pytest.fixture(scope="module")
def overfit():
    """Memorize 4 examples; returns (model, batch, targets)."""
    model = make_tiny_model(dropout=0.0)
    targets = [[5, 9, 12], [20, 21, 22, 23, 24], [33], [40, 41, 40, 41, 40, 41]]
    g = torch.Generator().manual_seed(1)
    items = [{"src_ids": torch.randint(3, TINY_VOCAB, (4 + i,), generator=g).tolist(),
              "tgt_ids": t, "diagram_type": "x"} for i, t in enumerate(targets)]
    batch = Collator(model.specials)(items)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=3e-3)
    model.train()
    for _ in range(300):
        opt.zero_grad()
        loss = model(batch).loss
        loss.backward()
        opt.step()
    return model, batch, targets, loss.item()


def test_overfit_reproduces_targets(overfit):
    model, batch, targets, final_loss = overfit
    assert final_loss < 0.05
    assert model.generate(batch.src_ids, batch.src_mask, temperature=0) == targets


def test_generate_strips_specials_and_stops_at_eos(overfit):
    model, batch, targets, _ = overfit
    out = model.generate(batch.src_ids, batch.src_mask, temperature=0, max_new_tokens=50)
    assert [len(o) for o in out] == [len(t) for t in targets]
    assert not any(BOS in o or EOS in o for o in out)


def test_generate_runs_in_eval_and_restores_mode():
    model = make_tiny_model(dropout=0.5)
    b = make_batch(model)
    model.eval()
    ref = model.generate(b.src_ids, b.src_mask, temperature=0, max_new_tokens=10)
    model.train()
    assert model.generate(b.src_ids, b.src_mask, temperature=0, max_new_tokens=10) == ref
    assert model.training and not model.encoder.training


def test_generate_length_limits(tiny_model):
    b = make_batch(tiny_model)
    out = tiny_model.generate(b.src_ids, b.src_mask, temperature=0, max_new_tokens=3)
    assert all(len(o) <= 3 for o in out)
    out = tiny_model.generate(b.src_ids, b.src_mask, temperature=1.0, max_new_tokens=10_000,
                              generator=torch.Generator().manual_seed(0))
    assert all(len(o) <= tiny_model.decoder.max_positions for o in out)


def test_generate_determinism_and_seeding(tiny_model):
    b = make_batch(tiny_model)
    kw = dict(max_new_tokens=20)
    greedy = tiny_model.generate(b.src_ids, b.src_mask, temperature=0, **kw)
    assert tiny_model.generate(b.src_ids, b.src_mask, temperature=0, **kw) == greedy

    def sample(seed):
        return tiny_model.generate(b.src_ids, b.src_mask, temperature=1.0,
                                   generator=torch.Generator().manual_seed(seed), **kw)
    assert sample(0) == sample(0)
    assert sample(0) != sample(1)
    # A tiny nucleus keeps only the top token -> identical to greedy.
    assert tiny_model.generate(b.src_ids, b.src_mask, temperature=1.0, top_p=1e-9,
                               generator=torch.Generator().manual_seed(0), **kw) == greedy


def test_position_cap_on_forward(tiny_model):
    b = make_batch(tiny_model, tgt_lens=(40, 2, 2))   # 41 > max_tgt_positions=32
    with pytest.raises(ValueError, match="max_tgt_positions"):
        tiny_model(b)


# ------------------------------------------------- real encoder (opt-in)

@pytest.mark.slow
def test_real_encoder_forward(qwen_tokenizer):
    from deep_mermaid.config import load_config
    from deep_mermaid.data.dataset import MermaidDataset
    from deep_mermaid.modeling import build_model

    cfg = load_config("configs/baseline.yaml")
    model = build_model(cfg, qwen_tokenizer)
    assert model.encoder.hidden_size == 1024
    trainable = model.num_parameters(trainable_only=True)
    assert 95e6 < trainable < 110e6, trainable
    ex = {"id": "x", "text": "Design a sequence diagram for login.", "source": "s",
          "code": "sequenceDiagram\n  User->>App: Login", "diagram_type": "sequenceDiagram"}
    ds = MermaidDataset([ex], qwen_tokenizer, cfg.data, model.specials, "train")
    out = model(Collator(model.specials)([ds[0]]))
    assert torch.isfinite(out.loss)
