"""Dose reference, equal-condition error summaries and fixed-endpoint OLS.

These functions evaluate saved or newly supplied PG endpoints. They do not fit
the TC profile or select its constraints. LOMO/LOEO hold out the calibration
layer; historical model development used all 119 manuscript conditions.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import numpy as np


def _vector(values, name, *, nonempty=True):
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or (nonempty and not array.size):
        raise ValueError(f"{name} must be a nonempty one-dimensional array")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def dose_r80(x_mm, dose, *, return_diagnostics=False):
    """Unsmoothed Dose R80: first strict distal downcrossing of 0.8 peak.

    The peak is the first global maximum among x >= 0. Background is zero.
    Interpolation uses adjacent native points; neither smoothing, extrapolation
    nor a fit is applied. A flat threshold plateau is not itself a downcrossing.
    """
    x = _vector(x_mm, "x_mm")
    y = _vector(dose, "dose")
    if x.shape != y.shape or len(x) < 2 or not np.all(np.diff(x) > 0):
        raise ValueError("dose and strictly increasing x_mm must have equal lengths >= 2")
    if (y < 0).any():
        raise ValueError("dose must be nonnegative")
    eligible = np.flatnonzero(x >= 0.)
    if not eligible.size:
        raise ValueError("No nonnegative depth is available for the Dose peak")
    peak = int(eligible[np.argmax(y[eligible])])
    threshold = .8 * float(y[peak])
    ii = np.flatnonzero((np.arange(len(x) - 1) >= peak)
                        & (y[:-1] >= threshold) & (y[1:] <= threshold)
                        & (y[1:] < y[:-1]))
    if not ii.size:
        raise ValueError("No strictly descending distal Dose R80 crossing")
    i = int(ii[0])
    position = float(x[i] + (threshold - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i]))
    if return_diagnostics:
        return dict(position_mm=position, peak_index=peak, threshold=threshold,
                    bracket_left_index=i, descending_crossing_indices=ii.tolist())
    return position


def signed_errors(positions_mm, reference_mm):
    """Position minus Dose R80; a positive value denotes an overlong range."""
    positions = np.asarray(positions_mm, dtype=float)
    reference = np.asarray(reference_mm, dtype=float)
    if not np.isfinite(positions).all() or not np.isfinite(reference).all():
        raise ValueError("positions and reference must be finite; do not silently omit failures")
    try:
        return positions - reference
    except ValueError as exc:
        raise ValueError("positions and reference have incompatible shapes") from exc


def condition_metrics(errors_mm):
    """One condition's sample errors; SD uses n-1 and is None for n=1.

    Repeat samples may overlap. SD describes their observed dispersion and
    does not establish independence or provide a standard error of a mean.
    Invalid endpoints must be accounted for before calling this finite-data API.
    """
    e = _vector(errors_mm, "errors_mm")
    mse = float(np.mean(e * e))
    return dict(n=int(e.size), bias_mm=float(e.mean()), mae_mm=float(np.abs(e).mean()),
                mse_mm2=mse, rmse_mm=float(np.sqrt(mse)),
                sd_mm=float(np.std(e, ddof=1)) if e.size > 1 else None,
                max_abs_error_mm=float(np.abs(e).max()))


def aggregate_metrics(condition_errors: Mapping[str, Sequence[float]]):
    """Give every supplied condition equal weight, including unequal sample n.

    Overall RMSE = sqrt(mean_k(mean_b(error_kb**2))). Overall Bias and MAE are
    arithmetic means of their condition summaries. Within-condition SD is the
    arithmetic mean over conditions having n>1; it is not pooled sample SD.
    The maximum is over all supplied individual errors. Empty/nonfinite groups
    raise rather than silently changing the denominator.
    """
    if not isinstance(condition_errors, Mapping) or not condition_errors:
        raise ValueError("condition_errors must be a nonempty mapping of unique condition IDs")
    per_condition = {str(case): condition_metrics(errors) for case, errors in condition_errors.items()}
    if len(per_condition) != len(condition_errors):
        raise ValueError("Condition IDs must remain unique when represented as strings")
    summaries = list(per_condition.values())
    sds = [r["sd_mm"] for r in summaries if r["sd_mm"] is not None]
    return dict(K=len(summaries), n_samples=sum(r["n"] for r in summaries),
                bias_mm=float(np.mean([r["bias_mm"] for r in summaries])),
                mae_mm=float(np.mean([r["mae_mm"] for r in summaries])),
                rmse_mm=float(np.sqrt(np.mean([r["mse_mm2"] for r in summaries]))),
                max_abs_error_mm=max(r["max_abs_error_mm"] for r in summaries),
                mean_within_sd_mm=float(np.mean(sds)) if sds else None,
                K_within_sd=len(sds), per_condition=per_condition)


def material_dispersion(material_errors: Mapping[str, Sequence[float]]):
    """Sample SD across material-specific mean signed errors at one energy.

    Supply uncorrected PG localization errors, using one value per material
    for the high-count evaluation, or that material's repeated sample errors.
    This is distinct from the within-condition SD and a profile-fit RMSE.
    """
    if not isinstance(material_errors, Mapping) or len(material_errors) < 2:
        raise ValueError("At least two distinct materials are required")
    means = {str(m): float(_vector(e, "material errors").mean()) for m, e in material_errors.items()}
    if len(means) != len(material_errors):
        raise ValueError("Material IDs must remain unique as strings")
    values = np.asarray(list(means.values()))
    return dict(M=len(means), material_mean_errors_mm=means,
                mean_material_error_mm=float(values.mean()),
                material_bias_sd_mm=float(np.std(values, ddof=1)))


def across_material_dispersions(materials, energies_MeV, errors_mm):
    """Compute material dispersion per energy; rows are unique atomic conditions.

    errors_mm can be shape (K,) or (K,n). Replicate means are taken within each
    atomic material/energy row before the across-material sample SD.
    """
    mats = np.asarray(materials, dtype=str)
    energies = _vector(energies_MeV, "energies_MeV")
    errors = np.asarray(errors_mm, dtype=float)
    if mats.ndim != 1 or mats.size != energies.size or errors.ndim not in (1, 2) or errors.shape[0] != mats.size:
        raise ValueError("materials, energies and error rows must have matching lengths")
    if not np.isfinite(errors).all() or not errors.size:
        raise ValueError("errors_mm must be finite and nonempty")
    if len(set(zip(mats.tolist(), energies.tolist()))) != len(mats):
        raise ValueError("Duplicate material/energy atomic conditions are not allowed")
    out = []
    for energy in sorted(set(energies.tolist())):
        indices = np.flatnonzero(energies == energy)
        bank = {mats[i]: np.atleast_1d(errors[i]) for i in indices}
        out.append(dict(energy_MeV=energy, **material_dispersion(bank)))
    return out


def fit_energy_correction(energies_MeV, dose_r80_mm, raw_positions_mm):
    """Equal-condition OLS for DoseR80-PG = alpha0 + alpha1*(E/100 MeV).

    Call separately for TC and MG. Coefficients and their targets are never
    shared between methods. This function accepts one endpoint per atomic
    condition, not repeated resamples.
    """
    energy = _vector(energies_MeV, "energies_MeV")
    dose = _vector(dose_r80_mm, "dose_r80_mm")
    raw = _vector(raw_positions_mm, "raw_positions_mm")
    if energy.shape != dose.shape or raw.shape != dose.shape or (energy <= 0).any():
        raise ValueError("Positive energies, dose and raw endpoints must have equal lengths")
    X = np.column_stack([np.ones(len(energy)), energy / 100.])
    if np.linalg.matrix_rank(X) != 2:
        raise ValueError("Energy calibration requires at least two distinct training energies")
    beta = np.linalg.lstsq(X, dose - raw, rcond=None)[0]
    return dict(alpha0_mm=float(beta[0]), alpha1_mm_per_e100=float(beta[1]), n_train=len(energy))


def apply_energy_correction(energies_MeV, raw_positions_mm, coefficients):
    """Apply already fixed coefficients to atomic endpoints or repeated curves.

    For a (K,n) position matrix, pass energies with shape (K,1). No refitting or
    reuse of a repeat sample as a calibration observation occurs here.
    """
    energy = np.asarray(energies_MeV, dtype=float)
    raw = np.asarray(raw_positions_mm, dtype=float)
    alpha0 = float(coefficients["alpha0_mm"])
    alpha1 = float(coefficients["alpha1_mm_per_e100"])
    if not np.isfinite(energy).all() or not np.isfinite(raw).all() or not np.isfinite([alpha0, alpha1]).all():
        raise ValueError("Energy, endpoint and calibration coefficients must be finite")
    if (energy <= 0).any():
        raise ValueError("Energies must be positive")
    try:
        return raw + (alpha0 + alpha1 * (energy / 100.))
    except ValueError as exc:
        raise ValueError("Energy and position shapes cannot be broadcast") from exc


def calibrate_endpoints(cases, materials, energies_MeV, dose_r80_mm, raw_positions_mm, *, scheme="LOMO"):
    """Calibrate one method's atomic endpoints with ALL119, LOMO or LOEO OLS.

    The input must have one unique row per material/energy pair and form a
    complete material x energy grid. Cases and all numeric vectors are 1D;
    repeated sample rows and duplicate conditions are rejected. Fold training
    and test cases are disjoint for LOMO/LOEO, and each case is tested once.
    ALL119 is explicitly in-sample and requires 119 conditions. OLS is fit
    independently each time this API is called, e.g. once for TC and once for
    MG. This does not claim independence of upstream method development.
    """
    ids = np.asarray(cases, dtype=str)
    mats = np.asarray(materials, dtype=str)
    energies = _vector(energies_MeV, "energies_MeV")
    dose = _vector(dose_r80_mm, "dose_r80_mm")
    raw = _vector(raw_positions_mm, "raw_positions_mm")
    n = len(energies)
    if ids.ndim != 1 or mats.ndim != 1 or any(len(v) != n for v in [ids, mats, dose, raw]):
        raise ValueError("Calibration inputs must have one matching row per atomic condition")
    if len(set(ids)) != n or len(set(zip(mats.tolist(), energies.tolist()))) != n:
        raise ValueError("Duplicate case or material/energy condition; do not calibrate on replicates")
    if any(not v for v in ids) or any(not v for v in mats) or (energies <= 0).any():
        raise ValueError("Nonempty IDs/materials and positive energies are required")
    if n != len(set(mats)) * len(set(energies)):
        raise ValueError("A complete material x energy grid is required")
    scheme = str(scheme).upper()
    if scheme not in {"ALL119", "LOMO", "LOEO"}:
        raise ValueError("scheme must be ALL119, LOMO or LOEO")
    if scheme == "ALL119" and n != 119:
        raise ValueError("ALL119 in-sample calibration requires exactly 119 atomic conditions")
    if scheme == "ALL119":
        jobs = [("ALL119", np.arange(n), np.arange(n))]
    else:
        group = mats if scheme == "LOMO" else energies
        jobs = []
        for value in sorted(set(group.tolist())):
            test = np.flatnonzero(group == value)
            train = np.flatnonzero(group != value)
            label = str(value) if scheme == "LOMO" else f"{value:03g}"
            jobs.append((scheme + "_" + label, train, test))
    predicted = np.full(n, np.nan)
    fold_ids = np.empty(n, dtype=object)
    seen = np.zeros(n, dtype=int)
    folds = []
    for fold_id, train, test in jobs:
        if scheme != "ALL119" and set(train) & set(test):
            raise ValueError("Calibration fold contains train/test overlap")
        # Historical fits use lexically sorted case IDs within each train fold.
        train = np.asarray(sorted(train, key=lambda i: ids[i]), dtype=int)
        test = np.asarray(sorted(test, key=lambda i: ids[i]), dtype=int)
        coefficients = fit_energy_correction(energies[train], dose[train], raw[train])
        predicted[test] = apply_energy_correction(energies[test], raw[test], coefficients)
        fold_ids[test] = fold_id
        seen[test] += 1
        folds.append(dict(fold_id=fold_id, train_cases=ids[train].tolist(), test_cases=ids[test].tolist(),
                          in_sample=scheme == "ALL119", **coefficients))
    if not np.all(seen == 1) or not np.isfinite(predicted).all():
        raise ValueError("Each atomic condition must receive exactly one finite prediction")
    return dict(scheme=scheme, cases=ids.tolist(), predicted_positions_mm=predicted,
                errors_mm=predicted - dose, fold_ids=fold_ids.tolist(), folds=folds)
