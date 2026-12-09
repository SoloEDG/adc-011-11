import json
import statistics
import time
import tracemalloc

from adc011.vector_training import VectorSample, VectorState, advance, evaluate


def main():
    samples = tuple(VectorSample(f"s{i}",
                                 tuple(tuple(((i + token + dim) % 13) / 13
                                             for dim in range(16)) for token in range(8)),
                                 tuple(float((i + token) % 7) for token in range(8)),
                                 tuple(token % 5 != 0 for token in range(8)))
                    for i in range(1000))
    state = VectorState(0, (0.1,) * 16, (0.0,) * 16)
    timings = []
    tracemalloc.start()
    for _ in range(7):
        start = time.perf_counter()
        parts = tuple(evaluate(samples[index:index + 125], index // 125, state.weights)
                      for index in range(0, len(samples), 125))
        result = advance(state, parts, .001, .9)
        timings.append((time.perf_counter() - start) * 1000)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    full = advance(state, (evaluate(samples, 0, state.weights),), .001, .9)
    error = max(abs(a - b) for a, b in zip(result.weights, full.weights))
    print(json.dumps({"samples": len(samples), "parameters": 16,
                      "max_partition_error": error,
                      "median_ms": statistics.median(timings[1:]),
                      "peak_traced_bytes": peak, "runs_ms": timings}, indent=2))


if __name__ == "__main__":
    main()
