import pytest

from deep_mermaid.config import ModelConfig


class FakeTokenizer:
    """Whitespace tokenizer mimicking the Qwen3-Embedding tokenizer's behavior
    that matters to us: specials exist, and add_special_tokens=True appends
    <|endoftext|> (which is also the pad token)."""

    SPECIALS = {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2}
    unk_token_id = None

    def __init__(self):
        self.vocab = dict(self.SPECIALS)
        self.inv = {v: k for k, v in self.vocab.items()}

    def _id(self, w):
        if w not in self.vocab:
            self.vocab[w] = len(self.vocab)
            self.inv[self.vocab[w]] = w
        return self.vocab[w]

    def __call__(self, text, add_special_tokens=True):
        ids = [self._id(w) for w in text.split()]
        if add_special_tokens:
            ids.append(self.SPECIALS["<|endoftext|>"])
        return {"input_ids": ids}

    def convert_tokens_to_ids(self, tok):
        return self.SPECIALS.get(tok)

    def decode(self, ids, skip_special_tokens=False):
        if skip_special_tokens:
            ids = [i for i in ids if i not in self.SPECIALS.values()]
        return " ".join(self.inv.get(i, f"<{i}>") for i in ids)  # unseen ids: a model can emit any id


@pytest.fixture
def fake_tokenizer():
    return FakeTokenizer()


@pytest.fixture(scope="session")
def qwen_tokenizer():
    """Real Qwen3-Embedding tokenizer; skips the test if it can't be downloaded."""
    from deep_mermaid.data.dataset import load_tokenizer

    try:
        return load_tokenizer(ModelConfig())
    except Exception as e:  # offline, HF down, etc.
        pytest.skip(f"Qwen tokenizer unavailable: {type(e).__name__}: {e}")


# --- tiny model (no download) ----------------------------------------------

TINY_VOCAB = 64


def make_tiny_model(seed: int = 0, dropout: float = 0.1, max_tgt_positions: int = 32,
                    label_smoothing: float = 0.0):
    """Tiny random Qwen3 encoder + tiny decoder; runs on CPU in milliseconds."""
    import torch
    from transformers import AutoModel, Qwen3Config

    from deep_mermaid.data.dataset import SpecialTokens
    from deep_mermaid.modeling import FrozenQwenEncoder, MermaidSeq2Seq

    torch.manual_seed(seed)
    enc_cfg = Qwen3Config(vocab_size=TINY_VOCAB, hidden_size=32, intermediate_size=64,
                          num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                          head_dim=8, max_position_embeddings=128)
    encoder = FrozenQwenEncoder(AutoModel.from_config(enc_cfg))
    mcfg = ModelConfig(d_model=32, n_layers=2, n_heads=4, d_ff=64, dropout=dropout,
                       max_tgt_positions=max_tgt_positions)
    return MermaidSeq2Seq(encoder, mcfg, TINY_VOCAB, SpecialTokens(pad_id=0, bos_id=1, eos_id=2),
                          label_smoothing=label_smoothing)


@pytest.fixture
def tiny_model():
    return make_tiny_model()
