import unittest
from adc011.batching import distribute
from adc011.sequences import sample_data
from adc011.validation import full_batch, run


class AlignmentTests(unittest.TestCase):
    def test_all_partitionings_match_full_batch(self):
        samples = sample_data()
        reference = full_batch(samples, 1.0, 0.05)
        for sizes in ((5,), (1, 4), (1, 0, 2, 2), (0, 0, 5), (2, 1, 1, 1)):
            batches = distribute(samples, sizes, devices=3)
            result = run(samples, batches, 1.0, 0.05, cycle_size=len(batches))[0]
            self.assertAlmostEqual(result.after, reference.after)
            self.assertEqual(result.divisor, 6)

    def test_short_final_cycle_and_empty_batch(self):
        samples = sample_data()
        batches = distribute(samples, (1, 0, 2, 1, 1), devices=2)
        updates = run(samples, batches, 1.0, 0.05, cycle_size=2)
        self.assertEqual(len(updates), 3)
        self.assertEqual(updates[0].parts[1].token_count, 0)
        self.assertEqual(updates[-1].divisor, 2)

    def test_invalid_partition(self):
        with self.assertRaises(ValueError):
            distribute(sample_data(), (2, 2), 2)


if __name__ == "__main__":
    unittest.main()
