"""Long-running interval-journal benchmark: compacted history versus full history.

The same deterministic stream of steps is replayed into two journals. The
"full" journal keeps every per-sample contribution row forever; the "compact"
journal closes and compacts every interval, retaining only range tombstones
plus the optimizer checkpoint. The benchmark records database size, open
interval query latency and restart latency, and asserts that the compacted
journal's parameters, momentum and step number stay identical to the full
reference at every interval boundary.
"""
import json
import statistics
import tempfile
import time
import tracemalloc
from pathlib import Path

from adc011.batching import Microbatch
from adc011.history import IntervalJournal, StepContribution
from adc011.loss import evaluate
from adc011.sequences import Sequence

INTERVALS = 20
STEPS_PER_INTERVAL = 20
PARTS_PER_STEP = 4
LEARNING_RATE = 0.05
MOMENTUM = 0.9
SAMPLE_POOL = 40


def _samples():
    return tuple(Sequence(f"sample-{index}", (1.0, 2.0), (2.0, 4.0),
                          (True, index % 3 != 0))
                 for index in range(SAMPLE_POOL))


def _step_parts(interval_id, step_number, weight):
    """Build the deterministic parts of one step at the current step weight."""
    samples = _samples()
    offset = (step_number * 3) % SAMPLE_POOL
    return tuple(StepContribution(
        interval_id, step_number, part_id,
        evaluate(Microbatch(part_id % 2,
                            (samples[(offset + part_id) % SAMPLE_POOL],)),
                 weight))
        for part_id in range(PARTS_PER_STEP))


def _run_journal(db_path: Path, compact_each: bool, intervals: int = INTERVALS):
    journal = IntervalJournal(db_path, LEARNING_RATE, MOMENTUM)
    query_ms = []
    boundaries = []
    for interval in range(intervals):
        interval_id = f"i{interval}"
        journal.open_interval(interval_id)
        for step_in_interval in range(STEPS_PER_INTERVAL):
            step_number = journal.checkpoint().step
            parts = _step_parts(interval_id, step_number,
                                journal.checkpoint().weight)
            journal.register_step(interval_id, tuple(range(PARTS_PER_STEP)))
            for part in parts:
                journal.submit(part)
        start = time.perf_counter()
        received = journal.query_open(interval_id)
        query_ms.append((time.perf_counter() - start) * 1000)
        assert len(received) == STEPS_PER_INTERVAL
        journal.close_interval(interval_id)
        boundaries.append(journal.checkpoint())
        if compact_each:
            journal.compact(interval_id)
    return journal, boundaries, query_ms


def _measure_restart(db_path: Path, verify: str):
    start = time.perf_counter()
    journal = IntervalJournal(db_path, LEARNING_RATE, MOMENTUM, verify=verify)
    checkpoint = journal.checkpoint()
    return (time.perf_counter() - start) * 1000, checkpoint, journal


def _run_to_scale(directory: Path, intervals: int, compact_each: bool):
    """Build a journal of the requested scale and return its measurement row."""
    tag = "compact" if compact_each else "full"
    db_path = directory / f"scale-{tag}-{intervals}.db"
    journal, _, query_ms = _run_journal(db_path, compact_each, intervals)
    checkpoint = journal.checkpoint()
    restart_ms, restart_cp, _ = _measure_restart(db_path, "checkpoint")
    assert restart_cp == checkpoint
    row = {
        "intervals": intervals,
        "steps": intervals * STEPS_PER_INTERVAL,
        "contributions": intervals * STEPS_PER_INTERVAL * PARTS_PER_STEP,
        "db_bytes": db_path.stat().st_size,
        "open_query_median_ms": statistics.median(query_ms),
        "restart_checkpoint_ms": restart_ms,
    }
    if not compact_each:
        # Full-history verification replays every retained contribution and
        # therefore grows with history length; compacted files cannot replay.
        replay_ms, replay_cp, _ = _measure_restart(db_path, "replay")
        assert replay_cp == checkpoint
        row["restart_replay_ms"] = replay_ms
    else:
        row["restart_replay_ms"] = None
    return row


def main():
    total_steps = INTERVALS * STEPS_PER_INTERVAL
    total_contributions = total_steps * PARTS_PER_STEP
    tracemalloc.start()
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        paths = {"full": directory / "full.db",
                 "compact": directory / "compact.db"}
        full_journal, full_boundaries, full_query = _run_journal(
            paths["full"], compact_each=False)
        compact_journal, compact_boundaries, compact_query = _run_journal(
            paths["compact"], compact_each=True)

        assert full_boundaries == compact_boundaries
        assert full_journal.checkpoint() == compact_journal.checkpoint()
        final_checkpoint = compact_journal.checkpoint()

        # Full-history replay must reproduce the checkpoint; compacted files
        # cannot replay because their per-sample inputs were intentionally removed.
        replay_ms, replay_checkpoint, _ = _measure_restart(paths["full"], "replay")
        assert replay_checkpoint == final_checkpoint

        full_restart, full_cp, _ = _measure_restart(paths["full"], "checkpoint")
        compact_restart, compact_cp, restarted = _measure_restart(
            paths["compact"], "checkpoint")
        assert full_cp == compact_cp == final_checkpoint

        # The range tombstone still rejects expired identities after restart.
        stale = _step_parts("i0", 0, 1.0)[0]
        try:
            restarted.submit(stale)
            raise AssertionError("expired identity was re-admitted after restart")
        except ValueError:
            pass

        sizes = {name: paths[name].stat().st_size for name in paths}
        # Scale scan: full-history restart cost grows with retained history,
        # while the compacted path stays bounded by the checkpoint load.
        scaling = []
        for scale in (5, 10, 20, 40):
            full_row = _run_to_scale(directory, scale, compact_each=False)
            compact_row = _run_to_scale(directory, scale, compact_each=True)
            assert full_row["db_bytes"] > compact_row["db_bytes"]
            scaling.append({"scale": scale, "full": full_row, "compact": compact_row})
        results = {
            "intervals": INTERVALS,
            "steps": total_steps,
            "contributions": total_contributions,
            "final_checkpoint": {"step": final_checkpoint.step,
                                 "weight": final_checkpoint.weight,
                                 "velocity": final_checkpoint.velocity},
            "full": {
                "db_bytes": sizes["full"],
                "open_query_median_ms": statistics.median(full_query),
                "restart_checkpoint_ms": full_restart,
                "restart_replay_ms": replay_ms,
            },
            "compact": {
                "db_bytes": sizes["compact"],
                "open_query_median_ms": statistics.median(compact_query),
                "restart_checkpoint_ms": compact_restart,
                "replay_available": False,
            },
            "space_ratio_compact_over_full": sizes["compact"] / sizes["full"],
            "space_saving_fraction": 1 - sizes["compact"] / sizes["full"],
            "scaling": scaling,
        }
        assert sizes["compact"] < sizes["full"], "compaction must reduce durable space"
    results["peak_traced_bytes"] = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
