import json
import statistics
import time
import tracemalloc
from adc011.batching import distribute
from adc011.sequences import Sequence, sample_data
from adc011.validation import run


def main():
    source = sample_data()
    samples = tuple(Sequence(f"{rep}:{item.key}", item.values, item.targets, item.valid)
                    for rep in range(400) for item in source)
    sizes = (250,) * 8
    batches = distribute(samples, sizes, 4)
    timings = []
    tracemalloc.start()
    for _ in range(7):
        start = time.perf_counter()
        result = run(samples, batches, 1.0, 0.05, 8)
        timings.append((time.perf_counter() - start) * 1000)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    print(json.dumps({"samples": len(samples), "valid_tokens": result[0].divisor,
                      "median_ms": statistics.median(timings[1:]),
                      "peak_traced_bytes": peak, "runs_ms": timings}, indent=2))


if __name__ == "__main__":
    main()
