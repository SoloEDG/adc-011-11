import json
import statistics
import tempfile
import time
import tracemalloc
from pathlib import Path

from adc011.batching import Microbatch
from adc011.durable import DurableCoordinator
from adc011.loss import evaluate
from adc011.sequences import Sequence
from adc011.submission import Contribution, Coordinator
from adc011.validation import full_batch


def main():
    samples = tuple(Sequence(f"sample-{index}", (1.0, 2.0), (2.0, 4.0),
                             (True, index % 3 != 0)) for index in range(100))
    parts = tuple(Contribution("step", index,
                               evaluate(Microbatch(index % 4, (sample,)), 1.0))
                  for index, sample in enumerate(samples))
    expected = tuple(range(len(parts)))
    reference = full_batch(samples, 1.0, 0.05)
    results = {}
    for name in ("memory", "durable"):
        timings = []
        db_bytes = 0
        tracemalloc.start()
        for _ in range(7):
            with tempfile.TemporaryDirectory() as directory:
                start = time.perf_counter()
                coordinator = (Coordinator("step", expected, 1.0, 0.05) if name == "memory"
                               else DurableCoordinator(Path(directory) / "step.db", "step",
                                                       expected, 1.0, 0.05))
                for part in reversed(parts):
                    coordinator.submit(part)
                timings.append((time.perf_counter() - start) * 1000)
                assert abs(coordinator.result().after - reference.after) < 1e-12
                if name == "durable":
                    reopened = DurableCoordinator(Path(directory) / "step.db", "step",
                                                  expected, 1.0, 0.05)
                    assert reopened.result() == coordinator.result()
                    db_bytes = (Path(directory) / "step.db").stat().st_size
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        results[name] = {"median_ms": statistics.median(timings[1:]),
                         "runs_ms": timings, "peak_traced_bytes": peak,
                         "db_bytes": db_bytes}
    print(json.dumps({"contributions": len(parts), "results": results}, indent=2))


if __name__ == "__main__":
    main()
