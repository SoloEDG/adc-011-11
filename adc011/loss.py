from __future__ import annotations
from dataclasses import dataclass
from .batching import Microbatch


@dataclass(frozen=True)
class LocalStats:
    device: int
    sample_keys: tuple[str, ...]
    token_count: int
    loss_sum: float
    gradient_sum: float

    @property
    def local_loss(self) -> float | None:
        return self.loss_sum / self.token_count if self.token_count else None


def evaluate(batch: Microbatch, weight: float) -> LocalStats:
    loss_sum = 0.0
    gradient_sum = 0.0
    count = 0
    for sample in batch.samples:
        for value, target, valid in zip(sample.values, sample.targets, sample.valid):
            if valid:
                error = weight * value - target
                loss_sum += error * error
                gradient_sum += 2.0 * error * value
                count += 1
    return LocalStats(batch.device, tuple(sample.key for sample in batch.samples), count, loss_sum, gradient_sum)
