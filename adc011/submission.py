"""Identity-preserving contribution submission and concurrent worker demo."""
from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from queue import Queue
from threading import Lock

from .accumulation import Update, apply_cycle
from .batching import Microbatch
from .loss import LocalStats, evaluate
from .sequences import Sequence


@dataclass(frozen=True)
class Contribution:
    batch_id: str
    part_id: int
    stats: LocalStats

    @property
    def digest(self) -> str:
        body = json.dumps(asdict(self.stats), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(body.encode()).hexdigest()


class Coordinator:
    def __init__(self, batch_id: str, expected: tuple[int, ...],
                 weight: float, learning_rate: float):
        if not expected or len(expected) != len(set(expected)):
            raise ValueError("expected part identities must be unique and nonempty")
        self.batch_id = batch_id
        self.expected = expected
        self.weight = weight
        self.learning_rate = learning_rate
        self._received: dict[int, Contribution] = {}
        self._result: Update | None = None
        self._lock = Lock()

    def submit(self, contribution: Contribution) -> Update | None:
        with self._lock:
            if contribution.batch_id != self.batch_id or contribution.part_id not in self.expected:
                raise ValueError("contribution identity not expected")
            previous = self._received.get(contribution.part_id)
            if previous is not None:
                if previous.digest != contribution.digest:
                    raise ValueError("conflicting duplicate contribution")
                return self._result
            if self._result is not None:
                raise ValueError("batch already committed")
            self._received[contribution.part_id] = contribution
            if len(self._received) == len(self.expected):
                parts = tuple(self._received[part_id].stats for part_id in self.expected)
                self._result = apply_cycle(parts, self.weight, self.learning_rate)
            return self._result

    def received_ids(self) -> tuple[int, ...]:
        with self._lock:
            return tuple(sorted(self._received))

    def result(self) -> Update | None:
        with self._lock:
            return self._result


def run_concurrent(samples: tuple[Sequence, ...], batches: tuple[Microbatch, ...],
                   weight: float, learning_rate: float,
                   delays: tuple[float, ...]) -> tuple[Update, tuple[int, ...], float]:
    if not batches or len(delays) != len(batches) or any(delay < 0 for delay in delays):
        raise ValueError("one nonnegative delay is required per batch")
    flattened = tuple(sample.key for batch in batches for sample in batch.samples)
    if flattened != tuple(sample.key for sample in samples):
        raise ValueError("batches must preserve all sample identities and order")
    coordinator = Coordinator("demo-batch", tuple(range(len(batches))), weight, learning_rate)

    device_parts: dict[int, list[int]] = {}
    for part_id, batch in enumerate(batches):
        device_parts.setdefault(batch.device, []).append(part_id)
    completions: Queue[Contribution | Exception] = Queue()

    def worker(part_ids: list[int]) -> None:
        try:
            for part_id in part_ids:
                time.sleep(delays[part_id])
                completions.put(Contribution("demo-batch", part_id,
                                             evaluate(batches[part_id], weight)))
        except Exception as error:
            completions.put(error)

    arrival = []
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(device_parts)) as pool:
        pending = [pool.submit(worker, part_ids) for part_ids in device_parts.values()]
        for _ in batches:
            contribution = completions.get()
            if isinstance(contribution, Exception):
                raise contribution
            arrival.append(contribution.part_id)
            coordinator.submit(contribution)
        for future in pending:
            future.result()
    elapsed_ms = (time.perf_counter() - start) * 1000
    result = coordinator.result()
    assert result is not None
    return result, tuple(arrival), elapsed_ms
