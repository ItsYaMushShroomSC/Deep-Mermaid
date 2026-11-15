"""Learning-rate schedule: linear warmup, then cosine decay to 0 at max_steps."""

from __future__ import annotations

import math


def warmup_cosine(step: int, warmup: int, max_steps: int) -> float:
    """LR multiplier for optimizer update ``step`` (0-based count of updates done)."""
    if warmup > 0 and step < warmup:
        return step / warmup
    if max_steps <= warmup:
        return 1.0
    progress = min(1.0, (step - warmup) / (max_steps - warmup))
    return 0.5 * (1.0 + math.cos(math.pi * progress))
