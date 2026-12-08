"""Frozen two-component localization of a prompt-gamma depth profile.

The paper configuration uses the canonical 700-bin grid and 18 starts: twelve
starts generated from the current curve, four archived fitted starts, and two
platform reallocations of the archived selected parameters. No material,
incident-energy, or dose-reference information is used in this fit.

``fit_tc`` returns NumPy arrays; callers can serialize them explicitly. Its
``position_mm`` is the uncorrected late-component own-peak half-height position,
not an energy-corrected dose range. A supplied initialization must contain
``params`` (10,), ``starts_params`` (N, 10), and ``starts_objective`` (N,), N >= 4.

Parameter order is (c1, a1, b1, d1, w1, c2, a2, b2, g, w2), with
d2 = d1 + g * (d_max - d1). Decoded component rows contain (c, a, b, d, w, r).
"""
from __future__ import annotations

import time
from collections.abc import Mapping

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq, least_squares
from scipy.special import expit, xlogy

__all__ = ["fit_tc"]

_GRID = np.arange(0.25, 350.0, 0.5)
_PARAMETER_NAMES = (
    "c1", "a1", "b1", "d1", "w1", "c2", "a2", "b2", "gap_fraction", "w2"
)
_QUADRATURE = {order: leggauss(order) for order in (5, 40, 80)}


def _shape(x, values):
    c, a, b, d, w, r = values
    z = (np.asarray(x) - r) / w
    den = np.logaddexp(0, z)
    return c * np.exp(-den) + a * np.exp(b * z - den)


def _fall_shift(c, a, b):
    if a <= 1e-30:
        return 0.0
    sp = (2 * b + 1 + np.sqrt(1 + 4 * b - 4 * b * b)) / 4
    if c <= 1e-30:
        return float(np.log(sp / (1 - sp)))

    def fun(s):
        height = a * s**b * (1 - s) ** (1 - b)
        return height * (2 * s * s - (2 * b + 1) * s + b * b) + c * s * (1 - s) * (2 * s - 1)

    if fun(sp) <= 0:
        s = sp
    elif fun(0.5) >= 0:
        s = 0.5
    else:
        s = brentq(fun, 0.5, sp, xtol=5e-15)
    return float(np.log(s / (1 - s)))


def _decode(parameters, context):
    c, a, b, d, w, C, A, B, gap, W = parameters
    D = d + gap * (context["dhi"] - d)
    return np.array([
        [c, a, b, d, w, d - w * _fall_shift(c, a, b)],
        [C, A, B, D, W, D - W * _fall_shift(C, A, B)],
    ])


def _stable_peak(values):
    c, a, b, d, w, r = values
    if a <= 1e-30:
        return 0.0, float(_shape(0.0, values))
    z0 = -r / w
    zhi = np.log(b / (1 - b))

    def fun(z):
        return np.log(a) + np.log(b) + (b - 1) * z - np.logaddexp(
            np.log(max(c, 1e-300)), np.log(a) + np.log1p(-b) + b * z
        )

    if z0 >= zhi or fun(z0) <= 0:
        xp = 0.0
    else:
        zp = zhi if fun(zhi) >= 0 else brentq(fun, z0, zhi, xtol=1e-12)
        xp = max(0.0, float(r + w * zp))
    return xp, float(_shape(xp, values))


def _endpoint(values, xmax):
    position, height = _stable_peak(values)
    if height <= 1e-12 or position >= xmax or _shape(xmax, values) > height / 2:
        return float("nan")
    return float(brentq(
        lambda x: float(_shape(x, values)) - height / 2,
        position, xmax, xtol=1e-9,
    ))


def _derivatives(x, values):
    c, a, b, d, w, r = values
    s = expit((np.asarray(x) - r) / w)
    z = (np.asarray(x) - r) / w
    height = a * np.exp(b * z - np.logaddexp(0, z))
    return (
        ((b - s) * height - c * s * (1 - s)) / w,
        (height * (2 * s * s - (2 * b + 1) * s + b * b)
         + c * s * (1 - s) * (2 * s - 1)) / w**2,
    )


def _front_ratio(values, auxiliary_depth):
    _, height = _stable_peak(values)
    return float((_shape(0.5 * auxiliary_depth, values) - _shape(0.0, values)) / max(height, 1e-12))


def _integrate_front(values, auxiliary_depth, order=40):
    nodes, weights = _QUADRATURE[order]
    xx = auxiliary_depth * 0.25 * (nodes + 1.0)
    areas = np.array([
        np.dot(_shape(xx, v), weights) * auxiliary_depth * 0.25 for v in values
    ])
    return float(areas[1] / max(areas.sum(), 1e-12)), areas


def _support_from_total(x, counts):
    smoothed = gaussian_filter1d(counts, 2)
    tail = float(np.median(counts[x >= x.max() - 10]))
    j = int(np.flatnonzero(x >= 10)[np.argmax(smoothed[x >= 10])])
    threshold = tail + max(0.1 * (smoothed[j] - tail), 3 * np.sqrt(tail + 1))
    end = len(x) - 1
    found = False
    for k in np.flatnonzero((np.arange(len(x)) > j) & (smoothed <= threshold)):
        if k + 8 <= len(x) and np.all(smoothed[k:k + 8] <= threshold):
            end = int(k)
            found = True
            break
    return dict(
        tail=tail, peak_x=float(x[j]), end_x=float(x[end]),
        support_found=found, boundary=(not found or end >= len(x) - 9),
    )


def _background_at(x, context):
    info = context["background_info"]
    parameters = info["parameters"]
    if info["kind"] == "constant_boundary_fallback":
        return np.full_like(x, parameters[0])
    z = 0.8 * np.logaddexp(0, (x - context["end_x"]) / 0.8)
    return context["scale"] * (parameters[0] + parameters[1] * np.exp(-z / parameters[2]))


def _estimate_background(x, counts, context):
    mask = x >= context["end_x"] + 3
    scale = max(float(counts.max()), 1)
    z = 0.8 * np.logaddexp(0, (x - context["end_x"]) / 0.8)
    if mask.sum() < 16:
        return dict(kind="constant_boundary_fallback", parameters=[context["tail"]])

    def prediction(parameters):
        return scale * (parameters[0] + parameters[1] * np.exp(-z / parameters[2]))

    guess = [
        context["tail"] / scale,
        max(float(np.mean(counts[mask][:5])) - context["tail"], 0) / scale,
        30,
    ]
    result = least_squares(
        lambda p: (prediction(p)[mask] - counts[mask]) / np.sqrt(counts[mask] + 1),
        guess, bounds=([0, 0, 2], [1, 1, 300]), max_nfev=300,
    )
    return dict(
        kind="smooth_postsupport_nuisance", parameters=result.x.tolist(),
        converged=bool(result.success),
    )


def _prepare(x, counts):
    context = _support_from_total(x, counts)
    context["scale"] = max(float(counts.max()), 1)
    context["background_info"] = _estimate_background(x, counts, context)
    context["dlo"] = max(5.0, context["peak_x"] - 0.25 * context["end_x"])
    context["dhi"] = min(x.max() + 1, context["end_x"] + 5)
    maximum_width = min(12, max(2.0, 0.06 * context["end_x"]))
    lower = np.array([0, 0, 0.01, context["dlo"], 0.3, 0, 0, 0.01, 0, 0.3])
    upper = np.array([
        2, 4, 0.5, context["dhi"] - 0.001, maximum_width,
        2, 4, 0.5, 1, maximum_width,
    ])
    context["parameter_lower"] = lower.copy()
    context["parameter_upper"] = upper.copy()
    nodes, weights = _QUADRATURE[5]
    xx = x[:, None] + 0.25 * nodes[None, :]
    ww = weights / 2
    background = np.sum(_background_at(xx, context) * ww[None, :], axis=1)
    return context, lower, upper, background, xx, ww


def _seed_bank(context, lower, upper, counts, background, initialization):
    rng = np.random.default_rng(20261005)
    entry = max(0.02, float((counts[:10] - background[:10]).mean()) / context["scale"])
    initials, labels = [], []
    L = context["end_x"]
    for k in range(12):
        fraction = [0.1, 0.3, 0.5, 0.7, 0.9, 0.02, 0.98][k % 7]
        d1 = np.clip(L - rng.uniform(5, max(7, 0.1 * L)), context["dlo"] + 0.1, context["dhi"] - 1)
        d2 = np.clip(L - rng.uniform(0.5, 4), d1 + 0.1, context["dhi"] - 0.1)
        gap = np.clip((d2 - d1) / (context["dhi"] - d1), 0.001, 0.999)
        b1 = rng.uniform(0.03, min(0.45, upper[2]))
        b2 = rng.uniform(0.03, min(0.45, upper[7]))
        w1 = rng.uniform(0.5, min(3, upper[4]))
        w2 = rng.uniform(0.4, min(2.5, upper[9]))
        # Preserve the frozen RNG call order: a1 and a2 are drawn last.
        p = np.array([
            entry * fraction, rng.uniform(0.2, 1.4), b1, d1, w1,
            entry * (1 - fraction), rng.uniform(0.05, 0.8), b2, gap, w2,
        ])
        initials.append(np.clip(p, lower + 1e-8, upper - 1e-8))
        labels.append(f"generic_{k:02d}")
    if initialization is not None:
        for i in np.argsort(initialization["starts_objective"])[:4]:
            initials.append(np.clip(initialization["starts_params"][i], lower + 1e-8, upper - 1e-8))
            labels.append(f"archived_{int(i):02d}")
        initial = initialization["params"].copy()
        total_platform = float(initial[0] + initial[5])
        for fraction in (0.15, 0.25):
            p = initial.copy()
            p[0], p[5] = total_platform * (1 - fraction), total_platform * fraction
            initials.append(np.clip(p, lower + 1e-8, upper - 1e-8))
            labels.append(f"platform_fraction_{fraction:.2f}")
    return initials, labels


def _validate_initialization(initialization):
    if not isinstance(initialization, Mapping):
        raise TypeError("initialization must map params, starts_params, and starts_objective to arrays")
    required = ("params", "starts_params", "starts_objective")
    if any(key not in initialization for key in required):
        raise ValueError("initialization requires params, starts_params, and starts_objective")
    arrays = {key: np.array(initialization[key], dtype=float, copy=True) for key in required}
    if arrays["params"].shape != (10,):
        raise ValueError("initialization params must have shape (10,)")
    starts = arrays["starts_params"]
    objectives = arrays["starts_objective"]
    if starts.ndim != 2 or starts.shape[1] != 10 or starts.shape[0] < 4:
        raise ValueError("initialization starts_params must have shape (N, 10), N >= 4")
    if objectives.shape != (starts.shape[0],):
        raise ValueError("initialization starts_objective must have shape (N,)")
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("initialization arrays must contain finite values")
    return arrays


def _empty_result(mode, count, timeout_seconds):
    return dict(
        valid=False, status="NOT_ATTEMPTED", failure_reason="", position_mm=None,
        diagnostic_position_mm=None, converged=None, n_starts_completed=0,
        n_starts_requested=count, selected_start=None, selected_index=None,
        params=None, shape_params=None, components=None, background=None, fit=None,
        objective=None, data_objective=None, penalties=None, q_front=None,
        rho=None, endpoints_mm=None, context=None, starts=[], flags=[],
        mode=mode, timeout_seconds=timeout_seconds, elapsed_seconds=0.0,
    )


def fit_tc(x, counts, initialization=None, timeout_seconds=300.0, *, generic_only=False):
    """Fit the fixed TC model and return a dictionary with a stable field set.

    Paper mode (the default) requires archived initialization and completes all
    18 starts before selecting the smallest objective. It then checks that
    selected start's convergence and recorded-domain half-height crossing; an
    unsuccessful optimum is never replaced with a worse successful start.

    ``generic_only=True`` explicitly runs twelve generic starts without archived
    information. This is a different initialization protocol and is not paper
    reproduction. Supplying both this option and initialization is rejected.

    ``x`` must equal arange(0.25, 350, 0.5), in mm. Counts must be finite,
    nonnegative and of shape (700,). Input-contract errors raise ValueError or
    TypeError. Numerical fit exceptions and cooperative timeouts return invalid
    results. Timeout checking occurs in the TC residual, matching the frozen
    execution; this is not a hard operating-system process deadline.

    Every returned dictionary has the same keys, including on failure. On a
    timeout no incomplete start bank is selected; ``starts`` retains completed
    start diagnostics. Component/background/fit arrays use the raw count scale;
    decoded shape amplitudes and objective terms use peak-normalized counts.
    """
    x = np.array(x, dtype=float, copy=True)
    counts = np.array(counts, dtype=float, copy=True)
    if x.shape != (700,) or not np.array_equal(x, _GRID):
        raise ValueError("x must be the canonical 700-bin grid: arange(0.25, 350, 0.5) mm")
    if counts.shape != x.shape or not np.isfinite(counts).all() or np.any(counts < 0):
        raise ValueError("counts must be a finite nonnegative array of shape (700,)")
    timeout_seconds = float(timeout_seconds)
    if not np.isfinite(timeout_seconds) or timeout_seconds < 0:
        raise ValueError("timeout_seconds must be finite and nonnegative")
    if generic_only:
        if initialization is not None:
            raise ValueError("generic_only cannot be combined with archived initialization")
        mode, expected = "generic_only_not_paper", 12
        archive = None
    else:
        if initialization is None:
            raise ValueError("paper mode requires archived initialization; use generic_only=True explicitly otherwise")
        mode, expected = "paper", 18
        archive = _validate_initialization(initialization)
    output = _empty_result(mode, expected, timeout_seconds)
    started = time.monotonic()
    deadline = started + timeout_seconds
    runs = output["starts"]
    try:
        context, lower, upper, background, xx, ww = _prepare(x, counts)
        output.update(context=context, background=background)
        scale = context["scale"]
        observed, normalized_background = counts / scale, background / scale
        sqrt_weight = np.sqrt(len(x))

        def component(values):
            return np.sum(_shape(xx, values) * ww[None, :], 1)

        def residual(parameters, parts=False):
            if time.monotonic() > deadline:
                raise TimeoutError("TC time budget exceeded")
            values = _decode(parameters, context)
            predicted = np.maximum(sum(component(v) for v in values) + normalized_background, 1e-12)
            deviance = 2 * (xlogy(observed, observed / predicted) - observed + predicted)
            data = np.sign(predicted - observed) * np.sqrt(np.maximum(deviance, 0))
            front = sqrt_weight * np.maximum(0, np.array([
                _front_ratio(v, context["end_x"]) for v in values
            ]) - 0.20)
            rho = np.array([v[0] / max(_stable_peak(v)[1], 1e-12) for v in values])
            platform = sqrt_weight * (np.maximum(0, 0.175 - rho) + np.maximum(0, rho - 0.90))
            q, _ = _integrate_front(values, context["end_x"])
            fraction = np.array([sqrt_weight * max(q - 0.60, 0)])
            # Preserve the frozen residual-vector dimension (706 entries).
            zero = np.zeros(1)
            return (data, front, platform, fraction, zero) if parts else np.r_[data, front, platform, fraction, zero]

        initials, labels = _seed_bank(context, lower, upper, counts, background, archive)
        for initial, label in zip(initials, labels):
            initial_objective = float(np.sum(residual(initial) ** 2))
            fitted = least_squares(
                residual, initial, bounds=(lower, upper), x_scale="jac", max_nfev=700,
                ftol=1e-8, xtol=1e-8, gtol=1e-8,
            )
            values = _decode(fitted.x, context)
            components = np.array([component(v) for v in values]) * scale
            parts = residual(fitted.x, True)
            data, front, platform, fraction, zero = parts
            q, _ = _integrate_front(values, context["end_x"])
            q80, _ = _integrate_front(values, context["end_x"], 80)
            endpoints = np.array([_endpoint(v, float(x.max())) for v in values])
            rho = np.array([v[0] / max(_stable_peak(v)[1], 1e-12) for v in values])
            run = dict(
                params=fitted.x.copy(), shape_params=values, components=components,
                objective=float(sum(a @ a for a in parts)), initial_objective=initial_objective,
                data_objective=float(data @ data), data_deviance=float(data @ data * scale),
                front_penalty=float(front @ front), rho_penalty=float(platform @ platform),
                q_front_penalty=float(fraction @ fraction), q_front=q, q_front80=q80,
                converged=bool(fitted.success), nfev=int(fitted.nfev), seed=label,
                endpoints_mm=endpoints, rho=rho,
                bound_parameters=[_PARAMETER_NAMES[i] for i in np.flatnonzero(
                    np.minimum((fitted.x - lower) / (upper - lower), (upper - fitted.x) / (upper - lower)) < 0.002
                )],
            )
            runs.append(run)
            output["n_starts_completed"] = len(runs)
        if len(runs) != expected:
            raise RuntimeError("incomplete initialization bank")
        selected_index = min(range(len(runs)), key=lambda i: runs[i]["objective"])
        best = runs[selected_index]
        endpoint = float(best["endpoints_mm"][1])
        flags = []
        if best["bound_parameters"]:
            flags.append("parameter_at_bound")
        if context["boundary"]:
            flags.append("auxiliary_support_unresolved_or_boundary")
        if best["q_front"] > 0.60 + 0.005:
            flags.append("q_front_soft_excess")
        if min(best["rho"]) < 0.175 - 0.005 or max(best["rho"]) > 0.905:
            flags.append("platform_ratio_soft_excess")
        if not best["converged"]:
            flags.append("selected_start_not_converged")
        if not np.isfinite(endpoint):
            flags.append("late_half_height_unavailable")
        valid = bool(best["converged"] and np.isfinite(endpoint))
        status = "OK" if valid else "FAIL_NONCONVERGED" if not best["converged"] else "FAIL_ENDPOINT"
        output.update(
            valid=valid, status=status, failure_reason="" if valid else status,
            position_mm=endpoint if valid else None,
            diagnostic_position_mm=endpoint if np.isfinite(endpoint) else None,
            converged=best["converged"], selected_start=best["seed"], selected_index=selected_index,
            params=best["params"], shape_params=best["shape_params"], components=best["components"],
            fit=best["components"].sum(0) + background, objective=best["objective"],
            data_objective=best["data_objective"], q_front=best["q_front"], rho=best["rho"],
            endpoints_mm=best["endpoints_mm"], flags=flags,
            penalties={key: best[key] for key in ("front_penalty", "rho_penalty", "q_front_penalty")},
        )
    except TimeoutError:
        output.update(status="FAIL_TIMEOUT", failure_reason="TIMEOUT_BEFORE_COMPLETE_START_BANK")
    except Exception as exc:
        # Stable, path-free failure text; do not expose local tracebacks.
        output.update(status="FAIL_EXCEPTION", failure_reason="FIT_EXCEPTION_" + type(exc).__name__)
    output["elapsed_seconds"] = time.monotonic() - started
    return output
