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

    def decode(self, ids):
        return " ".join(self.inv[i] for i in ids)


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
