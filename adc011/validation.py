from .accumulation import Update, apply_cycle
from .batching import Microbatch
from .loss import evaluate
from .sequences import Sequence


def run(samples: tuple[Sequence, ...], batches: tuple[Microbatch, ...],
        weight: float, learning_rate: float, cycle_size: int) -> tuple[Update, ...]:
    if cycle_size < 1:
        raise ValueError("cycle_size must be positive")
    flattened = tuple(sample for batch in batches for sample in batch.samples)
    if tuple(sample.key for sample in flattened) != tuple(sample.key for sample in samples):
        raise ValueError("batches must preserve all sample identities and order")
    updates = []
    for start in range(0, len(batches), cycle_size):
        parts = tuple(evaluate(batch, weight) for batch in batches[start:start + cycle_size])
        update = apply_cycle(parts, weight, learning_rate)
        updates.append(update)
        weight = update.after
    return tuple(updates)


def full_batch(samples: tuple[Sequence, ...], weight: float, learning_rate: float) -> Update:
    return apply_cycle((evaluate(Microbatch(0, samples), weight),), weight, learning_rate)
