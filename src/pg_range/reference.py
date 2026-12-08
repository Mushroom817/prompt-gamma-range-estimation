"""Frozen PG reference localizers on the manuscript's 700-bin depth grid.

Lengths are mm. Inputs are finite nonnegative raw PG counts; no material,
energy, dose reference, file access or calibration enters localization.
The numerical rules are extracted from the audited reference implementation.
The internal 80% crossing remains a historical S-fit validity guard, not an
additional public localization method. MG denotes conditional distal gradient.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from scipy.special import erfc, expit, ndtri

METHODS = ("R50", "Logistic", "Erfc", "MG")
_SCURVE_METHODS = ("R50", "Logistic", "Erfc")
CANONICAL_X_MM = np.arange(.25, 350., .5)



def smooth(y, bins=5):
    y = np.asarray(y, dtype=float)
    n = len(y)
    k = min(max(1, int(bins)), n)
    a = np.maximum(0, np.arange(n)-k//2)
    b = np.minimum(n, np.arange(n)+(k-k//2-1)+1)
    cs = np.r_[0., np.cumsum(y, dtype=float)]
    return (cs[b]-cs[a])/(b-a)

def crossings(x, y, peak_index, threshold):
    ix = np.flatnonzero((np.arange(len(x)-1) >= peak_index) &
                        (y[:-1] >= threshold) & (y[1:] <= threshold) & (y[1:] < y[:-1]))
    cross = x[ix]+(threshold-y[ix])*(x[ix+1]-x[ix])/(y[ix+1]-y[ix])
    return ix, cross

def s_model(x, mu, scale, kind):
    z = (np.asarray(x)-mu)/scale
    return expit(-z) if kind == 'Logistic' else .5*erfc(z/math.sqrt(2))

def fit_one(x, y, left, right, r50, kind):
    """Same audited fixed fit settings as 20261023; no target-informed tuning."""
    span = right-left
    lb, ub = np.array([left, span/1000]), np.array([right, span])
    scale0 = span/(2*math.log(19) if kind == 'Logistic' else 2*ndtri(.95))
    attempts, valid = [], []
    for j, mu0 in enumerate([r50, (left+right)/2]):
        start = np.clip([mu0, scale0], lb+1e-8*(ub-lb), ub-1e-8*(ub-lb))
        try:
            result = least_squares(lambda p: s_model(x, *p, kind)-y, start,
                bounds=(lb, ub), max_nfev=2000, ftol=1e-10, xtol=1e-10, gtol=1e-10)
            ok = bool(result.success and np.all(np.isfinite(result.x)) and np.isfinite(result.cost))
            a = dict(StartIndex=j, Success=ok, OptimizerStatus=int(result.status),
                Nfev=int(result.nfev), Cost=float(result.cost), Mu_mm=float(result.x[0]),
                Width_mm=float(result.x[1]), Message=str(result.message))
            if ok:
                valid.append((result.cost, result.x, j))
        except Exception as exc:
            a = dict(StartIndex=j, Success=False, Message=f'{type(exc).__name__}: {exc}')
        attempts.append(a)
    if not valid:
        return dict(Status='FAIL', FailureReason='FIT_FAILED', Position_mm=float('nan')), attempts
    cost, p, selected = min(valid, key=lambda v: v[0])
    rel = (p-lb)/(ub-lb)
    return dict(Status='PASS', FailureReason='', Position_mm=float(p[0]), Mu_mm=float(p[0]),
        Width_mm=float(p[1]), FitRMSE=float(math.sqrt(2*cost/len(x))), SelectedStart=selected,
        BoundaryHit=bool(np.any((rel<=1e-5)|(rel>=1-1e-5)))), attempts

def parabolic(x, positive_values, index):
    """Historical interpolation: full neighbors, epsilon guard, delta in [-1,1]."""
    center = float(x[index])
    if index <= 0 or index >= len(x)-1:
        return center, 'ARRAY_BOUNDARY_DISCRETE'
    yl, yc, yr = positive_values[index-1:index+2]
    den = yl-2*yc+yr
    eps = np.finfo(float).eps*(np.nanmax(np.abs(positive_values))+1.)
    if not np.isfinite(den) or abs(den) < eps:
        return center, 'DEGENERATE_DENOMINATOR_DISCRETE'
    delta = .5*(yl-yr)/den
    if not np.isfinite(delta):
        return center, 'NONFINITE_DISPLACEMENT_DISCRETE'
    delta = np.clip(delta, -1., 1.)
    return float(center+delta*(x[index+1]-x[index-1])/2), 'PARABOLIC'

def _global_gradient_anchor(x, y, peak_x, right):
    dc = (x[:-1]+x[1:])/2
    derivative = smooth(np.diff(y)/np.diff(x), 5)
    candidates = np.flatnonzero((dc>=peak_x)&(dc<=right))
    diag = dict(DerivativeCandidateCount=len(candidates),
                DerivativeCandidateIndices=' '.join(map(str, candidates.tolist())))
    if not len(candidates):
        return dict(Status='FAIL', FailureReason='NO_DERIVATIVE_CENTER_IN_INTERVAL', Position_mm=float('nan'), **diag), dc, derivative
    i = int(candidates[np.argmin(derivative[candidates])])
    center, minimum = float(dc[i]), float(derivative[i])
    diag.update(DiscretePosition_mm=center, MinimumDerivative=minimum, DerivativeIndex=i)
    if not np.isfinite(minimum) or minimum>=0:
        return dict(Status='FAIL', FailureReason='NO_NEGATIVE_GRADIENT', Position_mm=float('nan'), **diag), dc, derivative
    proposed, flag = parabolic(dc, -derivative, i)
    accepted = proposed
    if not peak_x<=proposed<=right:
        accepted, flag = center, 'OUTSIDE_INTERVAL_RETAIN_DISCRETE'
    return dict(Status='PASS', FailureReason='', Position_mm=accepted,
                ProposedRefinement_mm=proposed, RefinementFlag=flag, **diag), dc, derivative

def _calculate_scurves(x, raw, rule='last'):
    """Return R50 and two S-curve endpoints with the historical validity guards."""
    if rule not in {'first','last'}:
        raise ValueError('Explicit first or last crossing rule required')
    x, raw = np.asarray(x, dtype=float), np.asarray(raw, dtype=float)
    bad = dict(Status='FAIL', FailureReason='INVALID_PROFILE', Position_mm=float('nan'))
    if x.shape != (700,) or not np.array_equal(x,np.arange(.25,350,.5)):
        return [dict(Method=m, **(bad|{'FailureReason':'INVALID_CANONICAL_GRID'})) for m in _SCURVE_METHODS], [], {}
    if x.shape != raw.shape or len(x)<5 or not np.isfinite(raw).all() or (raw<0).any():
        return [dict(Method=m, **bad) for m in _SCURVE_METHODS], [], {}
    y = smooth(raw)
    candidates = np.flatnonzero(x>=10)
    g = int(candidates[np.argmax(y[candidates])])
    peak, baseline = float(y[g]), float(np.median(y[(x>=345)&(x<350)]))
    amp = peak-baseline
    diag = dict(PeakX_mm=float(x[g]), PeakIndex=g, PeakValue=peak, Baseline=baseline, Amplitude=amp)
    if not np.isfinite(amp) or amp<=0:
        return [dict(Method=m, **diag, **(bad|{'FailureReason':'INVALID_PEAK_AMPLITUDE'})) for m in _SCURVE_METHODS], [], {}
    pos, crossing_lists = {}, {}
    for f, key in [(.95, '95'),(.8,'80'),(.5,'50'),(.05,'05')]:
        threshold = baseline+f*amp
        ix, values = crossings(x, y, g, threshold)
        pos[key] = float(values[-1 if rule=='last' else 0]) if len(values) else float('nan')
        diag.update({f'R{key}_mm':pos[key], f'Threshold{key}':threshold,
                     f'CrossingCount{key}':len(values), f'Crossings{key}_mm':','.join(f'{v:.17g}' for v in values)})
        crossing_lists[key] = values.tolist()
    left, right = pos['95'], pos['05']
    bracket_ok = bool(np.isfinite(left) and np.isfinite(right) and left<right)
    bracket_reason = 'MISSING_95_OR_05' if not np.isfinite(left+right) else 'REVERSED_OR_ZERO_ROI'
    def inside(v):
        return bool(bracket_ok and np.isfinite(v) and left-1e-10<=v<=right+1e-10)
    diag.update(ROILeft_mm=left, ROIRight_mm=right, BracketValid=bracket_ok,
                R50InsideROI=inside(pos['50']), R80InsideROI=inside(pos['80']))
    native = (x>=left)&(x<=right) if bracket_ok else np.zeros(len(x),bool)
    diag['NativeROIBinCount'] = int(native.sum())
    diag['ReboundNativeIncrementCount'] = int(np.count_nonzero(np.diff(y[native])>1e-12))
    rows, attempts = [], []
    for method, k in [('R50','50')]:
        reason = '' if inside(pos[k]) else ('MISSING_DOWNCROSS' if not np.isfinite(pos[k]) else bracket_reason if not bracket_ok else 'ENDPOINT_OUTSIDE_ROI')
        rows.append(dict(Method=method, **diag, Position_mm=pos[k] if not reason else float('nan'), Status='PASS' if not reason else 'FAIL', FailureReason=reason))
    dc, derivative = (x[:-1]+x[1:])/2, smooth(np.diff(y)/np.diff(x),5)
    fit_reason = bracket_reason if not bracket_ok else 'MISSING_50_OR80_DOWNCROSS' if not np.isfinite(pos['50']+pos['80']) else 'THRESHOLD50_OR80_OUTSIDE_ROI' if not (inside(pos['50']) and inside(pos['80'])) else 'INSUFFICIENT_NATIVE_BINS' if native.sum()<4 else ''
    xx = np.unique(np.r_[left, x[native], right]) if not fit_reason else np.array([])
    yy = (np.interp(xx,x,y)-baseline)/amp if len(xx) else np.array([])
    for method in _SCURVE_METHODS[1:]:
        if fit_reason:
            result = dict(Status='FAIL',FailureReason=fit_reason,Position_mm=float('nan'))
        else:
            result, starts = fit_one(xx,yy,left,right,pos['50'],method)
            attempts.extend(dict(Method=method, **a) for a in starts)
        rows.append(dict(Method=method, **diag, FitPointCount=len(xx), **result))
    trace = dict(x_mm=x.tolist(),raw=raw.tolist(),smoothed=y.tolist(),
                 normalized=((y-baseline)/amp).tolist(), derivative_x_mm=dc.tolist(),
                 derivative_smoothed=derivative.tolist(),fit_native_x_mm=xx.tolist(),
                 fit_native_normalized=yy.tolist(), crossing_lists=crossing_lists, diagnostics=diag,
                 methods={r['Method']:r for r in rows})
    return rows, attempts, trace

def _empty_result():
    return dict(
        Status='FAIL', FailureReason='', Position_mm=float('nan'),
        GlobalPosition_mm=float('nan'), PeakX_mm=float('nan'),
        Last05_mm=float('nan'), CandidateCount=0, QualifiedCount=0,
        UsedDistalRule=False, SelectedPeakX_mm=float('nan'),
        RefinementFlag='', candidates=[],
    )

def _branches(dc, strength, u_x, u, indices, prominences, left, right):
    """Partition once at intervening minima; never merge rejected branches."""
    count = len(indices)
    if not count:
        return []
    lefts = np.full(count, np.nan)
    rights = np.full(count, np.nan)
    lefts[0], rights[-1] = left, right
    for j in range(count - 1):
        # Both endpoints are local maxima, so an intervening minimum lies
        # strictly between them. Exact ties span the full minimum plateau:
        # the earlier branch stops first, the later branch starts last.
        between = np.arange(indices[j] + 1, indices[j + 1])
        values = strength[between]
        minimum_points = between[values == np.min(values)]
        rights[j] = dc[minimum_points[0]]
        lefts[j + 1] = dc[minimum_points[-1]]
    rows = []
    for index, prominence, a, b in zip(indices, prominences, lefts, rights):
        center = float(dc[index])
        valid_bounds = bool(np.isfinite(a) and np.isfinite(b)
                            and a <= center <= b and a < b)
        drop = float(np.interp(a, u_x, u) - np.interp(b, u_x, u))
        qualified = bool(valid_bounds and np.isfinite(drop) and drop >= .12)
        if not valid_bounds:
            reason = 'INVALID_BRANCH_BOUNDARIES'
        elif not np.isfinite(drop):
            reason = 'NONFINITE_NET_DROP'
        elif not qualified:
            reason = 'NET_DROP_BELOW_0.12'
        else:
            reason = ''
        rows.append(dict(
            center=center, prominence=float(prominence),
            height=float(strength[index]), left=float(a), right=float(b),
            net_drop=drop, qualified=qualified, rejection_reason=reason,
            derivative_index=int(index),
        ))
    return rows

def localize_mg(x, raw):
    """Return one endpoint and complete PG-only branch diagnostics.

    Expected inputs are the frozen 700-bin grid (0.25:0.5:349.75 mm)
    and finite, nonnegative raw PG counts. Failures stay explicit; an
    exception is retained by type/message and is never rescued by fallback.
    Fallback is used only when fewer than two branches qualify.
    """
    result = _empty_result()
    try:
        x = np.asarray(x, dtype=float)
        raw = np.asarray(raw, dtype=float)
        if x.shape != (700,) or not np.array_equal(x, np.arange(.25, 350., .5)):
            result['FailureReason'] = 'INVALID_CANONICAL_GRID'
            return result
        if raw.shape != x.shape or not np.isfinite(raw).all() or (raw < 0).any():
            result['FailureReason'] = 'INVALID_PROFILE'
            return result

        y = np.asarray(smooth(raw, 5), dtype=float)
        if y.shape != x.shape or not np.isfinite(y).all():
            result['FailureReason'] = 'INVALID_SMOOTHED_PROFILE'
            return result
        eligible = np.flatnonzero(x >= 10.)
        peak_index = int(eligible[np.argmax(y[eligible])])
        peak_x = float(x[peak_index])
        peak = float(y[peak_index])
        baseline = float(np.median(y[(x >= 345.) & (x < 350.)]))
        amplitude = peak - baseline
        result.update(PeakX_mm=peak_x, PeakIndex=peak_index,
                      PeakValue=peak, Baseline=baseline, Amplitude=amplitude)
        if not np.isfinite(amplitude) or amplitude <= 0:
            result['FailureReason'] = 'NONPOSITIVE_AMPLITUDE'
            return result
        _, last05 = crossings(x, y, peak_index, baseline + .05 * amplitude)
        if not len(last05):
            result['FailureReason'] = 'MISSING_LAST05_DOWNCROSS'
            return result
        right = float(last05[-1])
        result['Last05_mm'] = right
        if not np.isfinite(right) or right <= peak_x:
            result['FailureReason'] = 'INVALID_LAST05_BOUNDARY'
            return result

        # Preserve this call's endpoint unchanged for the global anchor and
        # conditional fallback. It also supplies the historical derivative.
        global_row, dc, derivative = _global_gradient_anchor(x, y, peak_x, right)
        if global_row['Status'] != 'PASS':
            result['FailureReason'] = global_row['FailureReason']
            return result
        result.update(
            GlobalPosition_mm=float(global_row['Position_mm']),
            GlobalDiscretePosition_mm=float(global_row['DiscretePosition_mm']),
            GlobalRefinementFlag=str(global_row['RefinementFlag']),
            GlobalDerivativeIndex=int(global_row['DerivativeIndex']),
        )
        dc = np.asarray(dc, dtype=float)
        derivative = np.asarray(derivative, dtype=float)
        if dc.shape != (699,) or derivative.shape != dc.shape or not np.isfinite(derivative).all():
            result['FailureReason'] = 'INVALID_DERIVATIVE'
            return result
        if not np.isfinite(result['GlobalPosition_mm']):
            result['FailureReason'] = 'NONFINITE_GLOBAL_POSITION'
            return result
        u = (y - baseline) / amplitude
        strength = np.maximum(-derivative / amplitude, 0.)
        domain = (dc >= peak_x) & (dc <= right)
        dmax = float(np.max(strength[domain]))
        minimum_prominence = max(.002, .08 * dmax)
        result.update(MaxDescendingStrength_per_mm=dmax,
                      MinimumProminence_per_mm=minimum_prominence)

        # Detection uses the full array. Domain filtering happens only after
        # SciPy has applied prominence and four-interval separation (2 mm).
        indices, properties = find_peaks(
            strength, prominence=minimum_prominence, distance=4,
        )
        keep = domain[indices] & (strength[indices] > 0.)
        indices = indices[keep]
        prominences = properties['prominences'][keep]
        candidates = _branches(dc, strength, x, u, indices, prominences, peak_x, right)
        qualified = [row for row in candidates if row['qualified']]
        result.update(candidates=candidates, CandidateCount=len(candidates),
                      QualifiedCount=len(qualified))

        if len(qualified) >= 2:
            selected = qualified[-1]
            selected_index = selected['derivative_index']
            discrete = selected['center']
            # Use the unnormalized, unclipped negative derivative, preserving
            # the historical parabolic epsilon and displacement rules.
            proposed, flag = parabolic(dc, -derivative, selected_index)
            position = float(proposed)
            if not np.isfinite(position):
                result['FailureReason'] = 'NONFINITE_LOCAL_REFINEMENT'
                return result
            if not peak_x <= position <= right:
                position, flag = discrete, 'OUTSIDE_INTERVAL_RETAIN_DISCRETE'
            result.update(
                Position_mm=position, UsedDistalRule=True,
                SelectedPeakX_mm=discrete, RefinementFlag=str(flag),
                ProposedRefinement_mm=float(proposed),
                SelectionReason='AT_LEAST_TWO_QUALIFIED_SELECT_DEEPEST',
            )
        else:
            result.update(
                Position_mm=float(global_row['Position_mm']),
                SelectedPeakX_mm=float(global_row['DiscretePosition_mm']),
                RefinementFlag=str(global_row['RefinementFlag']),
                ProposedRefinement_mm=float(global_row['ProposedRefinement_mm']),
                SelectionReason='FEWER_THAN_TWO_QUALIFIED_GLOBAL_FALLBACK',
            )
        result.update(Status='PASS', FailureReason='')
        return result
    except Exception as exc:
        result.update(Status='FAIL', FailureReason='EXCEPTION_' + type(exc).__name__,
                      Position_mm=float('nan'), ExceptionType=type(exc).__name__,
                      ExceptionMessage=str(exc))
        return result

def calculate_reference(x_mm, counts):
    """Return ``(rows, attempts, trace)`` for R50, Logistic, Erfc and MG.

    ``rows`` use Method/Status/FailureReason/Position_mm. Invalid inputs and
    scientific failures remain explicit FAIL rows with a NaN endpoint.
    ``attempts`` records both prespecified starts per S-curve fit. The default
    last-crossing rule is the manuscript protocol. Conditional MG also uses
    the last 5% crossing. Alternative crossing controls are not a public API.
    """
    rows, attempts, trace = _calculate_scurves(x_mm, counts, "last")
    mg = dict(Method="MG", **localize_mg(x_mm, counts))
    rows.append(mg)
    if trace:
        trace["methods"]["MG"] = mg
        trace["mg_diagnostics"] = mg
    return rows, attempts, trace

