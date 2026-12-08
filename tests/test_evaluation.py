import unittest
import numpy as np
from pg_range.evaluation import dose_r80, signed_errors, condition_metrics, aggregate_metrics, material_dispersion, across_material_dispersions, fit_energy_correction, apply_energy_correction, calibrate_endpoints

def manuscript_grid():
    materials = [f'M{m}' for m in range(7) for e in range(70, 231, 10)]
    energies = np.tile(np.arange(70, 231, 10), 7)
    cases = [f'{m}_{e:03d}' for m, e in zip(materials, energies)]
    truth = 0.01 * energies ** 2
    raw = truth - (1.5 - 0.3 * energies / 100.0)
    return (cases, materials, energies, truth, raw)

class TestEvaluation(unittest.TestCase):

    def test_raw_dose_first_strict_downcross_not_last_or_smoothed(self):
        x = np.arange(7.0, dtype=float)
        y = np.array([1.0, 10.0, 9.0, 7.0, 9.0, 8.0, 6.0])
        result = dose_r80(x, y, return_diagnostics=True)
        assert result['position_mm'] == 2.5
        assert result['descending_crossing_indices'] == [2, 4, 5]
        assert result['peak_index'] == 1

    def test_dose_threshold_plateau_and_first_peak_tie(self):
        result = dose_r80(np.arange(7.0), [0, 10, 10, 8, 8, 8, 6], return_diagnostics=True)
        assert result['peak_index'] == 1
        assert result['position_mm'] == 3.0
        assert result['descending_crossing_indices'] == [2, 5]

    def test_dose_invalid_or_absent_crossing_is_explicit(self):
        for x, y in [([0, 1, 1], [1, 2, 1]), ([0, 1], [0, 1]), ([0, 1], [np.nan, 1]), ([0, 1], [-1, 1])]:
            with self.subTest(x=x, y=y):
                with self.assertRaises(ValueError):
                    dose_r80(x, y)

    def test_equal_condition_weighting_not_pooled_or_mean_rmse(self):
        result = aggregate_metrics({'A': [-3.0, 3.0], 'B': [1.0]})
        assert result['K'] == 2 and result['n_samples'] == 3
        assert result['bias_mm'] == 0.5
        assert result['mae_mm'] == 2.0
        np.testing.assert_allclose(result['rmse_mm'], np.sqrt(5.0), rtol=1e-06, atol=1e-12)
        assert result['max_abs_error_mm'] == 3.0
        np.testing.assert_allclose(result['mean_within_sd_mm'], np.sqrt(18.0), rtol=1e-06, atol=1e-12)
        assert result['K_within_sd'] == 1
        assert condition_metrics([1.0])['sd_mm'] is None
        with self.assertRaises(ValueError):
            aggregate_metrics({'A': [np.nan]})
        with self.assertRaises(ValueError):
            aggregate_metrics({'A': []})

    def test_rmse_bias_sd_identity_and_sign(self):
        e = signed_errors([1.0, 4.0, 8.0], 3.0)
        m = condition_metrics(e)
        assert e.tolist() == [-2.0, 1.0, 5.0]
        np.testing.assert_allclose(m['mse_mm2'], m['bias_mm'] ** 2 + 2 / 3 * m['sd_mm'] ** 2, rtol=1e-06, atol=1e-12)

    def test_material_dispersion_is_sd_of_material_means(self):
        result = material_dispersion({'A': [-10.0, 10.0], 'B': [1.0, 3.0], 'C': [4.0]})
        assert result['material_bias_sd_mm'] == 2.0
        assert result['material_mean_errors_mm'] == {'A': 0.0, 'B': 2.0, 'C': 4.0}
        table = across_material_dispersions(['A', 'B', 'C'], [70, 70, 70], [0.0, 2.0, 4.0])
        assert table[0]['material_bias_sd_mm'] == 2.0
        with self.assertRaises(ValueError):
            across_material_dispersions(['A', 'A'], [70, 70], [0.0, 2.0])

    def test_calibration_folds_atomic_counts_and_known_linear_shift(self):
        for scheme, nfold, ntrain, ntest in [('ALL119', 1, 119, 119), ('LOMO', 7, 102, 17), ('LOEO', 17, 112, 7)]:
            with self.subTest(scheme=scheme, nfold=nfold, ntrain=ntrain, ntest=ntest):
                args = manuscript_grid()
                result = calibrate_endpoints(*args, scheme=scheme)
                assert len(result['folds']) == nfold
                np.testing.assert_allclose(result['predicted_positions_mm'], args[3], atol=1e-12)
                all_test = []
                for fold in result['folds']:
                    assert fold['n_train'] == ntrain
                    assert len(fold['test_cases']) == ntest
                    np.testing.assert_allclose(fold['alpha0_mm'], 1.5, rtol=1e-06, atol=1e-12)
                    np.testing.assert_allclose(fold['alpha1_mm_per_e100'], -0.3, rtol=1e-06, atol=1e-12)
                    if scheme != 'ALL119':
                        assert set(fold['train_cases']).isdisjoint(fold['test_cases'])
                    all_test.extend(fold['test_cases'])
                assert sorted(all_test) == sorted(args[0])

    def test_method_calibrations_independent_and_fixed_application_to_repeats(self):
        cases, mats, energy, truth, tc = manuscript_grid()
        mg = truth + 2.0 + 0.8 * energy / 100.0
        tc_fit = calibrate_endpoints(cases, mats, energy, truth, tc, scheme='ALL119')
        mg_fit = calibrate_endpoints(cases, mats, energy, truth, mg, scheme='ALL119')
        np.testing.assert_allclose(tc_fit['folds'][0]['alpha0_mm'], 1.5, rtol=1e-06, atol=1e-12)
        np.testing.assert_allclose(mg_fit['folds'][0]['alpha0_mm'], -2.0, rtol=1e-06, atol=1e-12)
        repeats = np.column_stack([tc, tc + 0.1])
        corrected = apply_energy_correction(energy[:, None], repeats, tc_fit['folds'][0])
        np.testing.assert_allclose(corrected[:, 1] - corrected[:, 0], 0.1, atol=1e-12)

    def test_calibration_rejects_replicates_duplicate_atoms_missing_grid_and_one_energy(self):
        cases, mats, energy, truth, raw = manuscript_grid()
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            calibrate_endpoints(cases + ['repeat'], mats + [mats[0]], np.r_[energy, energy[0]], np.r_[truth, truth[0]], np.r_[raw, raw[0]])
        with self.assertRaisesRegex(ValueError, 'complete'):
            calibrate_endpoints(cases[:-1], mats[:-1], energy[:-1], truth[:-1], raw[:-1])
        with self.assertRaises(ValueError):
            calibrate_endpoints(cases, mats, energy, truth, np.column_stack([raw, raw]))
        with self.assertRaisesRegex(ValueError, 'distinct'):
            fit_energy_correction([70, 70], [1, 2], [0, 1])
