import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from adc011.batching import distribute
from adc011.history import Checkpoint, IntervalJournal, StepContribution
from adc011.loss import evaluate
from adc011.sequences import sample_data
from adc011.training import TrainState, advance

LR = 0.05
MOMENTUM = 0.8
INITIAL = 1.0


def _reference_run(samples, plan, lr=LR, momentum=MOMENTUM, initial=INITIAL):
    """Run the same contribution plan purely in memory via training.advance."""
    state = TrainState(0, initial, 0.0, ())
    for interval_id, steps in plan:
        for split_sizes, devices in steps:
            if split_sizes:
                batches = distribute(samples, split_sizes, devices)
                state = advance(state, samples, batches, lr, momentum)
            else:
                # An empty step carries no gradient but still advances the number.
                state = TrainState(state.step + 1, state.weight,
                                   momentum * state.velocity, state.consumed_keys)
    return Checkpoint(state.step, state.weight, state.velocity)


class IntervalLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "journal.db"
        self.addCleanup(self.directory.cleanup)

    def _drive(self, journal, samples, plan):
        """Submit every part of every planned step through the journal."""
        for interval_id, steps in plan:
            journal.open_interval(interval_id)
            for split_sizes, devices in steps:
                step = journal.checkpoint().step
                if not split_sizes:
                    # Empty step: register_step commits it with a zero gradient.
                    journal.register_step(interval_id, ())
                    continue
                batches = distribute(samples, split_sizes, devices)
                journal.register_step(interval_id, tuple(range(len(batches))))
                # All parts of a step are evaluated at the same starting weight,
                # mirroring training.advance and the durable submission semantics.
                step_weight = journal.checkpoint().weight
                for part_id, batch in enumerate(batches):
                    journal.submit(StepContribution(
                        interval_id, step, part_id,
                        evaluate(batch, step_weight)))
            journal.close_interval(interval_id)

    def test_compacted_journal_matches_full_history_reference(self):
        samples = sample_data()
        plan = (
            ("i0", (((1, 0, 2, 2), 2), ((5,), 1), ((), 1), ((2, 3), 3))),
            ("i1", (((3, 2), 2), ((1, 4), 2), ((0, 0, 5), 3))),
        )
        # Each step is (split_sizes, devices); empty tuples describe empty steps.
        reference = _reference_run(samples, plan)

        compact = IntervalJournal(self.path, LR, MOMENTUM)

        full_path = Path(self.directory.name) / "full.db"
        full = IntervalJournal(full_path, LR, MOMENTUM)
        for journal in (compact, full):
            self._drive(journal, samples, plan)

        self.assertEqual(compact.checkpoint(), full.checkpoint())
        self.assertEqual(compact.checkpoint(), reference)

        # Replay verification works while full per-sample history is retained.
        replayed = IntervalJournal(full_path, LR, MOMENTUM, verify="replay")
        self.assertEqual(replayed.checkpoint(), reference)

        for interval_id, _ in plan:
            compact.compact(interval_id)
        self.assertEqual(compact.checkpoint(), reference)

        # Restart from the compacted file: checkpoint must be bit-identical.
        restarted = IntervalJournal(self.path, LR, MOMENTUM)
        self.assertEqual(restarted.checkpoint(), reference)
        self.assertEqual(restarted.checkpoint().step, reference.step)

        # Compaction keeps range tombstones but removes per-sample rows.
        with compact._connect() as connection:
            rows = connection.execute("SELECT COUNT(*) FROM contributions").fetchone()[0]
        self.assertEqual(rows, 0)
        self.assertEqual(len(restarted.intervals()), len(plan))
        with self.assertRaises(ValueError):
            IntervalJournal(self.path, LR, MOMENTUM, verify="replay")

    def test_closed_interval_rejects_late_and_conflicting_contributions(self):
        samples = sample_data()
        batches = distribute(samples, (2, 3), 2)
        journal = IntervalJournal(self.path, LR, MOMENTUM)
        journal.open_interval("i0")
        journal.register_step("i0", (0, 1))
        stats = [evaluate(batch, INITIAL) for batch in batches]
        self.assertIsNone(journal.submit(StepContribution("i0", 0, 0, stats[0])))
        # The interval cannot close while its only step is still pending.
        with self.assertRaises(ValueError):
            journal.close_interval("i0")

        sealed = journal.submit(StepContribution("i0", 0, 1, stats[1]))
        checkpoint_before_close = journal.checkpoint()
        journal.close_interval("i0")

        # Late contribution at the closing boundary: a never-registered next step.
        with self.assertRaises(ValueError):
            journal.submit(StepContribution("i0", 1, 0, stats[0]))
        # Identical resend of accepted history is rejected too, not re-admitted.
        with self.assertRaises(ValueError):
            journal.submit(StepContribution("i0", 0, 0, stats[0]))
        # Conflicting resend is rejected by the same closed-range guard.
        with self.assertRaises(ValueError):
            journal.submit(StepContribution("i0", 0, 0, evaluate(batches[0], 2.0)))
        self.assertEqual(journal.checkpoint(), checkpoint_before_close)

        # After restart and compaction the boundary guard still holds.
        journal.compact("i0")
        restarted = IntervalJournal(self.path, LR, MOMENTUM)
        with self.assertRaises(ValueError):
            restarted.submit(StepContribution("i0", 0, 0, stats[0]))
        with self.assertRaises(ValueError):
            restarted.submit(StepContribution("i0", 1, 0, stats[0]))

    def test_closing_boundary_across_intervals_survives_restart(self):
        samples = sample_data()
        journal = IntervalJournal(self.path, LR, MOMENTUM)

        # Interval i0 ends after two sealed steps.
        journal.open_interval("i0")
        boundary = None
        for step in range(2):
            batches = distribute(samples, (2, 3), 2)
            journal.register_step("i0", (0, 1))
            weight = journal.checkpoint().weight
            for part_id, batch in enumerate(batches):
                journal.submit(StepContribution(
                    "i0", step, part_id, evaluate(batch, weight)))
            boundary = journal.checkpoint()
        journal.close_interval("i0")
        self.assertEqual(boundary.step, 2)

        # A late part claiming the boundary step of i0 is refused, even with a
        # part identity that was never used inside that step.
        late = StepContribution("i0", 1, 7, evaluate(batches[0], boundary.weight))
        with self.assertRaises(ValueError):
            journal.submit(late)

        # The next interval starts exactly at the boundary step number.
        self.assertEqual(journal.open_interval("i1"), boundary.step)
        journal.register_step("i1", (0, 1))
        batches = distribute(samples, (4, 1), 2)
        weight = journal.checkpoint().weight
        journal.submit(StepContribution("i1", 2, 0, evaluate(batches[0], weight)))

        # Restart with the new interval still open: pending state survives,
        # and both closed-range rejection and open-range admission keep working.
        recovered = IntervalJournal(self.path, LR, MOMENTUM)
        self.assertEqual(recovered.checkpoint(), boundary)
        self.assertEqual(recovered.open_intervals(), ("i1",))
        self.assertEqual(recovered.query_open("i1"), {2: (0,)})
        with self.assertRaises(ValueError):
            recovered.submit(late)  # stale i0 identity still rejected
        recovered.submit(StepContribution("i1", 2, 1, evaluate(batches[1], weight)))
        self.assertEqual(recovered.checkpoint().step, 3)
        recovered.close_interval("i1")

        reference = _reference_run(
            samples, (("i0", (((2, 3), 2), ((2, 3), 2))),
                      ("i1", (((4, 1), 2),))))
        self.assertEqual(recovered.checkpoint(), reference)

    def test_expired_identity_cannot_revive_but_sample_keys_can_reappear(self):
        samples = sample_data()
        journal = IntervalJournal(self.path, LR, MOMENTUM)
        journal.open_interval("i0")
        journal.register_step("i0", (0, 1))
        batches = distribute(samples, (2, 3), 2)
        for part_id, batch in enumerate(batches):
            journal.submit(StepContribution("i0", 0, part_id, evaluate(batch, INITIAL)))
        journal.close_interval("i0")
        journal.compact("i0")

        # The same interval/step/part identity must never become a new sample.
        with self.assertRaises(ValueError):
            journal.submit(StepContribution("i0", 0, 0, evaluate(batches[0], INITIAL)))
        with self.assertRaises(ValueError):
            journal.open_interval("i0")

        # A fresh interval starts at the next step number and may reuse sample keys.
        start = journal.open_interval("i1")
        self.assertEqual(start, 1)
        journal.register_step("i1", (0,))
        update = journal.submit(
            StepContribution("i1", 1, 0, evaluate(batches[0], journal.checkpoint().weight)))
        self.assertIsNotNone(update)
        self.assertEqual(journal.checkpoint().step, 2)

    def test_open_interval_distinguishes_identical_and_conflicting_resends(self):
        samples = sample_data()
        batches = distribute(samples, (1, 4), 2)
        journal = IntervalJournal(self.path, LR, MOMENTUM)
        journal.open_interval("i0")
        journal.register_step("i0", (0, 1))
        first = StepContribution("i0", 0, 0, evaluate(batches[0], INITIAL))
        self.assertIsNone(journal.submit(first))
        self.assertIsNone(journal.submit(first))  # identical resend, idempotent
        self.assertEqual(journal.query_open("i0"), {0: (0,)})
        conflict = StepContribution("i0", 0, 0, evaluate(batches[0], 2.0))
        with self.assertRaises(ValueError):
            journal.submit(conflict)
        # The conflicting attempt must not have replaced the admitted digest.
        self.assertIsNone(journal.submit(first))

        sealed = journal.submit(
            StepContribution("i0", 0, 1, evaluate(batches[1], INITIAL)))
        self.assertEqual(sealed, journal.step_result("i0", 0))
        self.assertEqual(journal.submit(first), sealed)  # resend after commit stays idempotent

    def test_empty_step_advances_step_number_with_zero_gradient(self):
        samples = sample_data()
        journal = IntervalJournal(self.path, LR, MOMENTUM)
        journal.open_interval("i0")
        before = journal.checkpoint()
        journal.register_step("i0", ())  # empty step commits immediately
        after = journal.checkpoint()
        self.assertEqual(after.step, before.step + 1)
        self.assertEqual(after.weight, before.weight)
        self.assertEqual(after.velocity, before.velocity * MOMENTUM)
        self.assertEqual(journal.step_result("i0", 0).divisor, 0)

        # Zero-token parts inside a normal step still preserve token weighting.
        batches = distribute(samples, (0, 0, 5), 2)
        journal.register_step("i0", (0, 1, 2))
        for part_id, batch in enumerate(batches):
            update = journal.submit(StepContribution(
                "i0", 1, part_id, evaluate(batch, after.weight)))
        self.assertIsNotNone(update)
        self.assertEqual(update.divisor, 6)
        journal.close_interval("i0")

        reference = _reference_run(
            samples, (("i0", (((), 1), ((0, 0, 5), 2))),))
        self.assertEqual(journal.checkpoint(), reference)
    def test_restart_recovers_open_interval_state_and_keeps_admission_rules(self):
        samples = sample_data()
        batches = distribute(samples, (2, 3), 2)
        journal = IntervalJournal(self.path, LR, MOMENTUM)
        journal.open_interval("i0")
        journal.register_step("i0", (0, 1))
        stats = [evaluate(batch, INITIAL) for batch in batches]
        journal.submit(StepContribution("i0", 0, 0, stats[0]))
        midpoint = journal.checkpoint()

        restarted = IntervalJournal(self.path, LR, MOMENTUM)
        self.assertEqual(restarted.checkpoint(), midpoint)
        self.assertEqual(restarted.open_intervals(), ("i0",))
        self.assertEqual(restarted.query_open("i0"), {0: (0,)})
        # Identical resend after restart remains idempotent.
        self.assertIsNone(restarted.submit(StepContribution("i0", 0, 0, stats[0])))
        with self.assertRaises(ValueError):
            restarted.submit(StepContribution("i0", 0, 0, evaluate(batches[0], 2.0)))
        sealed = restarted.submit(StepContribution("i0", 0, 1, stats[1]))
        self.assertIsNotNone(sealed)
        restarted.close_interval("i0")
        self.assertEqual(
            restarted.checkpoint(),
            _reference_run(samples, (("i0", (((2, 3), 2),)),)))

    def test_parallel_submit_is_atomic_across_coordinators_sharing_database(self):
        samples = sample_data()
        batches = distribute(samples, (1, 0, 2, 2), 2)
        # Two coordinator instances sharing one file, mirroring durable tests.
        left = IntervalJournal(self.path, LR, MOMENTUM)
        right = IntervalJournal(self.path, LR, MOMENTUM)
        left.open_interval("i0")
        left.register_step("i0", tuple(range(len(batches))))
        contributions = [StepContribution("i0", 0, part_id, evaluate(batch, INITIAL))
                         for part_id, batch in enumerate(batches)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(left.submit, contributions[0]),
                       pool.submit(right.submit, contributions[2]),
                       pool.submit(left.submit, contributions[1]),
                       pool.submit(right.submit, contributions[3])]
            results = [future.result() for future in futures]
        sealed = next(result for result in results if result is not None)
        self.assertEqual(left.checkpoint(),
                         _reference_run(samples, (("i0", (((1, 0, 2, 2), 2),)),)))
        self.assertEqual(right.checkpoint().step, 1)
        self.assertEqual(left.step_result("i0", 0), sealed)

    def test_interval_bounds_and_configuration_are_validated(self):
        journal = IntervalJournal(self.path, LR, MOMENTUM)
        with self.assertRaises(ValueError):
            journal.open_interval("")
        journal.open_interval("i0")
        with self.assertRaises(ValueError):
            journal.open_interval("i1")  # only one open interval at a time
        journal.register_step("i0", (0,))
        with self.assertRaises(ValueError):
            journal.close_interval("i0")  # pending step blocks close
        with self.assertRaises(ValueError):
            journal.submit(StepContribution("i1", 0, 0,
                                            evaluate(distribute(sample_data(), (5,), 1)[0],
                                                     INITIAL)))
        with self.assertRaises(ValueError):
            journal.compact("i0")  # open intervals cannot be compacted
        # Optimizer configuration is pinned on reopen.
        with self.assertRaises(ValueError):
            IntervalJournal(self.path, 0.02, MOMENTUM)
        with self.assertRaises(ValueError):
            IntervalJournal(self.path, LR, 0.5)

    def test_compaction_is_idempotent_and_keeps_empty_interval_tombstone(self):
        journal = IntervalJournal(self.path, LR, MOMENTUM)
        journal.open_interval("i0")
        # An interval containing only empty steps still occupies a step range.
        journal.register_step("i0", ())
        journal.register_step("i0", ())
        checkpoint = journal.close_interval("i0")
        self.assertEqual(checkpoint.step, 2)
        self.assertEqual(journal.compact("i0"), 0)  # no contribution rows existed
        self.assertEqual(journal.compact("i0"), 0)  # repeat compaction is harmless
        records = {record.interval_id: record for record in journal.intervals()}
        self.assertEqual(records["i0"].start_step, 0)
        self.assertEqual(records["i0"].end_step, 2)
        # The tombstone still rejects the expired interval identity after restart.
        restarted = IntervalJournal(self.path, LR, MOMENTUM)
        with self.assertRaises(ValueError):
            restarted.open_interval("i0")
        self.assertEqual(restarted.open_interval("i1"), 2)

    def test_duplicate_sample_identity_within_step_is_rejected(self):
        duplicated = sample_data() + (sample_data()[0],)
        journal = IntervalJournal(self.path, LR, MOMENTUM)
        journal.open_interval("i0")
        journal.register_step("i0", (0, 1))
        batches = distribute(duplicated, (3, 3), 2)
        journal.submit(StepContribution("i0", 0, 0, evaluate(batches[0], INITIAL)))
        with self.assertRaises(ValueError):
            journal.submit(StepContribution("i0", 0, 1, evaluate(batches[1], INITIAL)))
        # The rejected commit must leave the step pending and the checkpoint untouched.
        self.assertEqual(journal.checkpoint(), Checkpoint(0, INITIAL, 0.0))
        self.assertEqual(journal.query_open("i0"), {0: (0,)})


if __name__ == "__main__":
    unittest.main()
