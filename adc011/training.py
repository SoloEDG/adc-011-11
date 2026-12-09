"""Multi-step training reference over the existing token-weighted batch engine."""
from dataclasses import dataclass

from .accumulation import apply_cycle
from .batching import Microbatch
from .loss import evaluate
from .sequences import Sequence


@dataclass(frozen=True)
class TrainState:
    step: int
    weight: float
    velocity: float
    consumed_keys: tuple[str, ...]


def advance(state: TrainState, samples: tuple[Sequence, ...],
            batches: tuple[Microbatch, ...], learning_rate: float,
            momentum: float) -> TrainState:
    if not 0 <= momentum < 1 or learning_rate < 0:
        raise ValueError("invalid optimizer settings")
    keys = tuple(sample.key for batch in batches for sample in batch.samples)
    if keys != tuple(sample.key for sample in samples) or len(keys) != len(set(keys)):
        raise ValueError("step must preserve unique sample identity")
    stats = tuple(evaluate(batch, state.weight) for batch in batches)
    update = apply_cycle(stats, state.weight, 0.0)
    velocity = momentum * state.velocity + update.gradient
    return TrainState(state.step + 1, state.weight - learning_rate * velocity,
                      velocity, state.consumed_keys + keys)


def run_steps(initial: TrainState,
              steps: tuple[tuple[tuple[Sequence, ...], tuple[Microbatch, ...]], ...],
              learning_rate: float, momentum: float) -> tuple[TrainState, ...]:
    history = []
    state = initial
    for samples, batches in steps:
        state = advance(state, samples, batches, learning_rate, momentum)
        history.append(state)
    return tuple(history)
