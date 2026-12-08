"""Synthetic behavioral checks; parameter vectors below are fabricated, not research initialization records."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
from pg_range import tc

class TestTC(unittest.TestCase):

    def setUp(self):
        self.x = np.arange(0.25, 350.0, 0.5)
        self.counts = np.rint(1000 * (0.4 / (1 + np.exp((self.x - 140) / 2)) + 0.001))
        self.parameters = np.array([0.1, 0.3, 0.2, 100, 1, 0.1, 0.3, 0.2, 0.7, 1])
        self.initialization = {'params': self.parameters.copy(), 'starts_params': np.tile(self.parameters, (4, 1)), 'starts_objective': np.array([3.0, 1.0, 4.0, 2.0])}

    def test_paper_initialization_is_required_and_grid_is_fixed(self):
        with self.assertRaisesRegex(ValueError, 'requires archived initialization'):
            tc.fit_tc(self.x, self.counts)
        with self.assertRaisesRegex(ValueError, 'canonical'):
            tc.fit_tc(self.x + 0.01, self.counts, self.initialization)
        with self.assertRaisesRegex(ValueError, 'finite nonnegative'):
            tc.fit_tc(self.x, -self.counts, self.initialization)
        with self.assertRaisesRegex(ValueError, 'cannot be combined'):
            tc.fit_tc(self.x, self.counts, self.initialization, generic_only=True)

    def test_archived_starts_are_selected_by_objective_and_never_mutated(self):
        context, lower, upper, background, _, _ = tc._prepare(self.x, self.counts)
        before = {key: value.copy() for key, value in self.initialization.items()}
        starts, labels = tc._seed_bank(context, lower, upper, self.counts, background, self.initialization)
        self.assertEqual(len(starts), 18)
        self.assertEqual(labels[12:16], ['archived_01', 'archived_03', 'archived_00', 'archived_02'])
        platform = self.parameters[0] + self.parameters[5]
        np.testing.assert_allclose(starts[16][[0, 5]], platform * np.array([0.85, 0.15]), rtol=0, atol=1e-15)
        np.testing.assert_allclose(starts[17][[0, 5]], platform * np.array([0.75, 0.25]), rtol=0, atol=1e-15)
        for key, expected in before.items():
            np.testing.assert_array_equal(self.initialization[key], expected)

    def _solver(self, parameters, first_converged):
        component_calls = []

        def solve(fun, initial, **kwargs):
            if np.asarray(initial).shape == (3,):
                return SimpleNamespace(x=np.asarray(initial, dtype=float), success=True, nfev=1)
            component_calls.append(1)
            success = first_converged or len(component_calls) != 1
            return SimpleNamespace(x=parameters.copy(), success=success, nfev=1)
        return (solve, component_calls)

    def test_best_nonconverged_start_is_not_replaced_with_successful_start(self):
        solve, calls = self._solver(self.parameters, first_converged=False)
        with patch.object(tc, 'least_squares', side_effect=solve):
            result = tc.fit_tc(self.x, self.counts, self.initialization)
        self.assertEqual(len(calls), 18)
        self.assertEqual(result['selected_index'], 0)
        self.assertEqual(result['status'], 'FAIL_NONCONVERGED')
        self.assertFalse(result['valid'])
        self.assertIsNone(result['position_mm'])
        self.assertIsNotNone(result['diagnostic_position_mm'])

    def test_soft_excess_is_reported_without_becoming_hard_failure(self):
        parameters = np.array([0.001, 0.01, 0.2, 100, 1, 0.5, 0.5, 0.2, 0.7, 1])
        solve, _ = self._solver(parameters, first_converged=True)
        with patch.object(tc, 'least_squares', side_effect=solve):
            result = tc.fit_tc(self.x, self.counts, self.initialization)
        self.assertEqual(result['status'], 'OK')
        self.assertTrue(result['valid'])
        self.assertGreater(result['q_front'], 0.6)
        self.assertGreater(result['penalties']['q_front_penalty'], 0)
        self.assertIn('q_front_soft_excess', result['flags'])

    def test_timeout_does_not_select_incomplete_bank(self):
        result = tc.fit_tc(self.x, self.counts, self.initialization, timeout_seconds=0)
        self.assertEqual(result['status'], 'FAIL_TIMEOUT')
        self.assertEqual(result['n_starts_requested'], 18)
        self.assertEqual(result['n_starts_completed'], 0)
        self.assertEqual(result['starts'], [])
        self.assertIsNone(result['selected_index'])
        self.assertIsNone(result['params'])
        self.assertIsNone(result['position_mm'])

    def test_generic_only_is_explicitly_a_different_protocol(self):
        result = tc.fit_tc(self.x, self.counts, generic_only=True, timeout_seconds=0)
        self.assertEqual(result['mode'], 'generic_only_not_paper')
        self.assertEqual(result['n_starts_requested'], 12)
        self.assertFalse(result['valid'])

    def test_synthetic_generic_only_completes_all_twelve_starts(self):
        before = self.counts.copy()
        result = tc.fit_tc(self.x, self.counts, generic_only=True, timeout_seconds=60.0)
        self.assertEqual(result['mode'], 'generic_only_not_paper')
        self.assertEqual(result['status'], 'OK')
        self.assertTrue(result['valid'])
        self.assertEqual(result['n_starts_requested'], 12)
        self.assertEqual(result['n_starts_completed'], 12)
        self.assertEqual([r['seed'] for r in result['starts']], [f'generic_{k:02d}' for k in range(12)])
        self.assertTrue(0.0 < result['position_mm'] < self.x.max())
        self.assertEqual(result['components'].shape, (2, 700))
        np.testing.assert_allclose(result['fit'], result['components'].sum(axis=0) + result['background'], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(self.counts, before)
if __name__ == '__main__':
    unittest.main()
