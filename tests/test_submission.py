import unittest

from adc011.batching import distribute
from adc011.loss import evaluate
from adc011.sequences import Sequence, sample_data
from adc011.submission import Contribution, Coordinator, run_concurrent
from adc011.validation import full_batch


class SubmissionTests(unittest.TestCase):
    def test_concurrent_arrival_preserves_full_batch_result(self):
        samples = sample_data()
        batches = distribute(samples, (1, 0, 2, 2), 2)
        update, arrival, elapsed_ms = run_concurrent(samples, batches, 1.0, 0.05,
                                                      (0.03, 0.02, 0.01, 0.0))
        self.assertAlmostEqual(update.after, full_batch(samples, 1.0, 0.05).after)
        self.assertNotEqual(arrival, (0, 1, 2, 3))
        self.assertGreaterEqual(elapsed_ms, 20)

    def test_duplicate_and_conflicting_contribution(self):
        samples = sample_data()
        batches = distribute(samples, (1, 4), 2)
        coordinator = Coordinator("batch", (0, 1), 1.0, 0.05)
        first = Contribution("batch", 0, evaluate(batches[0], 1.0))
        self.assertIsNone(coordinator.submit(first))
        self.assertIsNone(coordinator.submit(first))
        self.assertEqual(coordinator.received_ids(), (0,))
        conflicting = Contribution("batch", 0, evaluate(batches[0], 2.0))
        with self.assertRaises(ValueError):
            coordinator.submit(conflicting)
        second = Contribution("batch", 1, evaluate(batches[1], 1.0))
        self.assertAlmostEqual(coordinator.submit(second).after,
                               full_batch(samples, 1.0, 0.05).after)

    def test_worker_failure_propagates_without_waiting_for_missing_parts(self):
        samples = (Sequence("bad", (1.0,), ("not-a-number",), (True,)),)
        batches = distribute(samples, (1,), 1)
        with self.assertRaises(TypeError):
            run_concurrent(samples, batches, 1.0, 0.05, (0.0,))


if __name__ == "__main__":
    unittest.main()
