import unittest
import numpy as np
from pg_range.sampling import transport_combinations, conditional_poisson, poisson_five_levels, POISSON_LEVELS

class TestSampling(unittest.TestCase):

    def test_ten_rounds_partition_conservation_prefixes_and_reuse(self):
        source = np.arange(100 * 7, dtype=np.int64).reshape(100, 7)
        bank = transport_combinations(source, rng=np.random.default_rng(17))
        indices = bank['source_indices']
        assert indices.shape == (10, 10, 10)
        assert bank['counts'].shape == (100, 7)
        assert bank['historical_sample_identity'] is False
        assert len({tuple(sorted(i)) for i in indices.reshape(100, 10)}) == 100
        for r in range(10):
            np.testing.assert_array_equal(np.sort(indices[r].ravel()), np.arange(100))
            np.testing.assert_array_equal(bank['counts'][r * 10:(r + 1) * 10].sum(axis=0), source.sum(axis=0))
        np.testing.assert_array_equal(np.bincount(indices[:3].ravel(), minlength=100), 3)
        np.testing.assert_array_equal(np.bincount(indices.ravel(), minlength=100), 10)
        np.testing.assert_array_equal(bank['counts'][0], source[indices[0, 0]].sum(axis=0))
        np.testing.assert_array_equal(transport_combinations(source, rng=17)['counts'], bank['counts'])

    def test_duplicate_member_sets_are_rejected_as_entire_rounds(self):
        with self.assertRaisesRegex(RuntimeError, 'round 2'):
            transport_combinations(np.ones((10, 2), dtype=int), rng=1, rounds=2, group_size=10, max_round_attempts=3)

    def test_poisson_uses_raw_scaled_lambda_no_total_normalization(self):
        raw = np.array([0, 1000, 2000, 3000], dtype=np.int64)
        actual = conditional_poisson(raw, rng=42, target_primaries=100000000, replicates=30)
        expected = np.random.default_rng(42).poisson(raw * 0.1, size=(30, 4))
        np.testing.assert_array_equal(actual, expected)
        assert actual.dtype == np.int64
        assert not actual[:, 0].any()
        assert len(set(actual.sum(axis=1))) > 1

    def test_five_count_levels_and_explicit_new_stream_reproducibility(self):
        raw = np.array([100, 200, 0])
        bank = poisson_five_levels(raw, rng=123)
        assert tuple(bank) == POISSON_LEVELS
        expected_rng = np.random.default_rng(123)
        for level in POISSON_LEVELS:
            expected = conditional_poisson(raw, rng=expected_rng, target_primaries=level)
            np.testing.assert_array_equal(bank[level], expected)
            assert bank[level].shape == (30, 3)

    def test_invalid_poisson_arguments_rejected(self):
        for kwargs in [{'rng': None, 'target_primaries': 10}, {'rng': 1, 'target_primaries': 0}, {'rng': 1, 'target_primaries': 10, 'replicates': 1.5}]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    conditional_poisson([1, 2], **kwargs)

    def test_noninteger_counts_and_nondivisible_groups_rejected(self):
        with self.assertRaises(ValueError):
            conditional_poisson([1.5, 2], rng=1, target_primaries=10)
        with self.assertRaises(ValueError):
            transport_combinations(np.ones((11, 4)), rng=1)
