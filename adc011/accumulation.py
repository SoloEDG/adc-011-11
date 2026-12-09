from __future__ import annotations
from dataclasses import dataclass
from .loss import LocalStats


@dataclass(frozen=True)
class Update:
    before: float
    after: float
    loss: float | None
    divisor: int
    gradient: float
    parts: tuple[LocalStats, ...]


def apply_cycle(parts: tuple[LocalStats, ...], weight: float, learning_rate: float) -> Update:
    if learning_rate < 0:
        raise ValueError("learning_rate must be nonnegative")
    denominator = sum(part.token_count for part in parts)
    numerator = sum(part.gradient_sum for part in parts)
    loss_sum = sum(part.loss_sum for part in parts)
    gradient = numerator / denominator if denominator else 0.0
    return Update(weight, weight - learning_rate * gradient,
                  loss_sum / denominator if denominator else None,
                  denominator, gradient, parts)
