import unittest
import numpy as np
from scipy.special import expit
from pg_range.reference import CANONICAL_X_MM, calculate_reference, localize_mg, smooth

def profile(kind):
    x = CANONICAL_X_MM
    step = lambda mu, width: expit(-(x - mu) / width)
    if kind == 'single':
        return 100.0 + 100000.0 * step(150.0, 2.0)
    if kind == 'double':
        return 100.0 + 100000.0 * (0.7 * step(120.0, 2.0) + 0.3 * step(150.0, 2.0))
    return 100.0 + 100000.0 * (0.89 * step(120.0, 2.0) + 0.11 * step(180.0, 0.5))

class TestReference(unittest.TestCase):

    def test_smoothing_edges_use_available_bins_not_padding(self):
        np.testing.assert_allclose(smooth([1.0, 3.0, 5.0, 7.0, 9.0]), [3.0, 4.0, 5.0, 6.0, 7.0])

    def test_single_decline_all_methods_and_complete_fit_diagnostics(self):
        rows, attempts, trace = calculate_reference(CANONICAL_X_MM, profile('single'))
        assert [r['Method'] for r in rows] == ['R50', 'Logistic', 'Erfc', 'MG']
        assert all((r['Status'] == 'PASS' for r in rows))
        for row in rows:
            np.testing.assert_allclose(row['Position_mm'], 150.0, rtol=1e-06, atol=0.0001)
        assert len(attempts) == 4
        assert not rows[-1]['UsedDistalRule']
        assert rows[-1]['QualifiedCount'] == 1
        assert len(trace['raw']) == 700

    def test_conditional_mg_selects_late_only_with_two_qualified_branches(self):
        two = localize_mg(CANONICAL_X_MM, profile('double'))
        assert two['Status'] == 'PASS' and two['QualifiedCount'] == 2
        assert two['UsedDistalRule']
        np.testing.assert_allclose(two['GlobalPosition_mm'], 120.0, rtol=1e-06, atol=0.001)
        np.testing.assert_allclose(two['Position_mm'], 150.0, rtol=1e-06, atol=0.001)
        weak = localize_mg(CANONICAL_X_MM, profile('weak'))
        assert weak['Status'] == 'PASS' and weak['CandidateCount'] == 2
        assert weak['QualifiedCount'] == 1 and (not weak['UsedDistalRule'])
        assert weak['Position_mm'] == weak['GlobalPosition_mm']

    def test_invalid_profiles_return_explicit_failure_rows(self):
        for x, counts, reason in [(np.arange(700.0), np.ones(700), 'INVALID_CANONICAL_GRID'), (CANONICAL_X_MM, np.full(700, np.nan), 'INVALID_PROFILE'), (CANONICAL_X_MM, np.full(700, -1.0), 'INVALID_PROFILE')]:
            with self.subTest(x=x, counts=counts, reason=reason):
                rows, attempts, trace = calculate_reference(x, counts)
                assert len(rows) == 4
                assert all((r['Status'] == 'FAIL' for r in rows))
                assert all((r['FailureReason'] == reason for r in rows))
                assert all((np.isnan(r['Position_mm']) for r in rows))
                assert not attempts and (not trace)

    def test_no_amplitude_is_not_rescued_by_fallback(self):
        rows, _, _ = calculate_reference(CANONICAL_X_MM, np.ones(700))
        assert all((r['Status'] == 'FAIL' for r in rows))

    def test_alternative_crossing_rule_is_not_public(self):
        with self.assertRaises(TypeError):
            calculate_reference(CANONICAL_X_MM, profile('single'), crossing_rule='first')
