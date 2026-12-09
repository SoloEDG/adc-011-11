import unittest

from adc011.batching import distribute
from adc011.sequences import sample_data
from adc011.training import TrainState, advance, run_steps


class TrainingTest(unittest.TestCase):
    def test_multistep_partition_reference(self):
        samples = sample_data()
        split = distribute(samples, (1, 0, 2, 2), 3)
        whole = distribute(samples, (len(samples),), 1)
        initial = TrainState(0, 1.0, 0.0, ())
        left = run_steps(initial, ((samples, split), (samples, split)), .05, .8)
        right = run_steps(initial, ((samples, whole), (samples, whole)), .05, .8)
        self.assertEqual(left, right)
        self.assertEqual(left[-1].step, 2)
        self.assertEqual(len(left[-1].consumed_keys), 2 * len(samples))

    def test_duplicate_identity_is_rejected(self):
        samples = sample_data()
        with self.assertRaises(ValueError):
            advance(TrainState(0, 1.0, 0.0, ()), samples,
                    distribute(samples + samples[:1], (len(samples) + 1,), 1), .05, .8)
