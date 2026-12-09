from dataclasses import dataclass
from .sequences import Sequence


@dataclass(frozen=True)
class Microbatch:
    device: int
    samples: tuple[Sequence, ...]


def distribute(samples: tuple[Sequence, ...], sizes: tuple[int, ...], devices: int) -> tuple[Microbatch, ...]:
    if devices < 1 or not sizes or any(size < 0 for size in sizes) or sum(sizes) != len(samples):
        raise ValueError("sizes must partition all samples, with at least one device")
    batches = []
    offset = 0
    for index, size in enumerate(sizes):
        batches.append(Microbatch(index % devices, samples[offset:offset + size]))
        offset += size
    return tuple(batches)
