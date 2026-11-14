import random

import torch

from deep_mermaid.utils import set_seed


def test_set_seed_is_reproducible():
    set_seed(123)
    a = (random.random(), torch.rand(3))
    set_seed(123)
    b = (random.random(), torch.rand(3))
    assert a[0] == b[0]
    assert torch.equal(a[1], b[1])
