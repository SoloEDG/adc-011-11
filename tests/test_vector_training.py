import unittest

from adc011.vector_training import VectorSample, VectorState, advance, evaluate


class VectorTrainingTest(unittest.TestCase):
    def test_partition_and_empty_device_match_full_batch(self):
        samples = (
            VectorSample("a", ((1, 2), (2, 1)), (2, 3), (True, True)),
            VectorSample("b", ((9, 9), (3, 1)), (0, 1), (False, True)),
            VectorSample("c", (), (), ()),
        )
        state = VectorState(0, (0.5, -0.25), (0.1, 0.2))
        whole = advance(state, (evaluate(samples, 0, state.weights),), .01, .9)
        split = advance(state, (evaluate(samples[:1], 0, state.weights),
                                evaluate((), 1, state.weights),
                                evaluate(samples[1:], 2, state.weights)), .01, .9)
        for a, b in zip(whole.weights + whole.velocity, split.weights + split.velocity):
            self.assertAlmostEqual(a, b)

    def test_repeated_sample_identity_rejected(self):
        sample = VectorSample("same", ((1, 0),), (0,), (True,))
        part = evaluate((sample,), 0, (0.0, 0.0))
        with self.assertRaises(ValueError):
            advance(VectorState(0, (0.0, 0.0), (0.0, 0.0)), (part, part), .01, .9)
