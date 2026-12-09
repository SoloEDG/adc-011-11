import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from adc011.batching import distribute
from adc011.durable import DurableCoordinator
from adc011.loss import evaluate
from adc011.sequences import sample_data
from adc011.submission import Contribution
from adc011.validation import full_batch


class DurableTests(unittest.TestCase):
    def test_reopen_preserves_admission_and_single_commit(self):
        samples = sample_data()
        batches = distribute(samples, (2, 3), 2)
        contributions = tuple(Contribution("step", index, evaluate(batch, 1.0))
                              for index, batch in enumerate(batches))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "steps.db"
            first = DurableCoordinator(path, "step", (0, 1), 1.0, 0.05)
            self.assertIsNone(first.submit(contributions[0]))
            recovered = DurableCoordinator(path, "step", (0, 1), 1.0, 0.05)
            self.assertEqual(recovered.received_ids(), (0,))
            self.assertIsNone(recovered.submit(contributions[0]))
            committed = recovered.submit(contributions[1])
            self.assertAlmostEqual(committed.after, full_batch(samples, 1.0, 0.05).after)
            restarted = DurableCoordinator(path, "step", (0, 1), 1.0, 0.05)
            self.assertEqual(restarted.submit(contributions[1]), committed)
            self.assertEqual(restarted.result(), committed)
            with self.assertRaises(ValueError):
                DurableCoordinator(path, "step", (0, 1), 2.0, 0.05)

    def test_parallel_submit_is_atomic_and_conflict_is_rejected(self):
        samples = sample_data()
        batches = distribute(samples, (2, 3), 2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "steps.db"
            left = DurableCoordinator(path, "step", (0, 1), 1.0, 0.05)
            right = DurableCoordinator(path, "step", (0, 1), 1.0, 0.05)
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [pool.submit(left.submit, Contribution("step", 0, evaluate(batches[0], 1.0))),
                           pool.submit(right.submit, Contribution("step", 1, evaluate(batches[1], 1.0)))]
                for future in futures:
                    future.result()
            self.assertEqual(left.received_ids(), (0, 1))
            self.assertAlmostEqual(right.result().after,
                                   full_batch(samples, 1.0, 0.05).after)
            with self.assertRaises(ValueError):
                left.submit(Contribution("step", 0, evaluate(batches[0], 2.0)))


if __name__ == "__main__":
    unittest.main()
