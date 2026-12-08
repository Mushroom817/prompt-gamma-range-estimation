"""Saved-endpoint evaluation; calibration always comes from atomic high-count cases."""
from __future__ import annotations
from collections import defaultdict
import numpy as np
from .evaluation import aggregate_metrics,calibrate_endpoints,across_material_dispersions,fit_energy_correction

METHODS=('R50','Logistic','Erfc','MG','TC')
def _atomic_bank(rows):
    required={'case_id','material','energy_mev','n_primary','method','position_mm','dose_r80_mm'}
    if not rows or not required<=rows[0].keys():raise ValueError('Endpoint CSV is missing required columns')
    bank=defaultdict(dict);metadata={}
    for row in rows:
        method=row['method'];case=row['case_id']
        if float(row['n_primary'])!=1_000_000_000:
            raise ValueError('The manuscript calibration bank requires 10^9 primary protons in every atomic condition')
        if method not in METHODS:raise ValueError(f'Unsupported manuscript method {method!r}')
        if case in bank[method]:raise ValueError('Atomic calibration CSV has duplicate method/case rows; do not calibrate on replicates')
        values=(row['material'],float(row['energy_mev']),float(row['dose_r80_mm']))
        if case in metadata and metadata[case]!=values:raise ValueError(f'Inconsistent condition metadata for {case}')
        metadata[case]=values;bank[method][case]=dict(row,position_mm=float(row['position_mm']),dose_r80_mm=float(row['dose_r80_mm']),energy_mev=float(row['energy_mev']))
    common=set(metadata)
    if any(set(rows)!=common for rows in bank.values()):raise ValueError('Every supplied method must cover the same atomic cases')
    return bank

def score_saved(rows):
    """UC for all manuscript methods and separate TC/MG calibration schemes."""
    bank=_atomic_bank(rows);predictions=[];coefficients=[];summaries=[];dispersion=[];dispersion_summary=[];energy_fits=[]
    for method,conditions in bank.items():
        cases=sorted(conditions);r=[conditions[c] for c in cases]
        mats=[x['material'] for x in r];energy=np.asarray([x['energy_mev'] for x in r]);truth=np.asarray([x['dose_r80_mm'] for x in r]);raw=np.asarray([x['position_mm'] for x in r])
        evaluations=[('UC',raw,['NONE']*len(cases))]
        if method in ('TC','MG'):
            for scheme in (['ALL119'] if len(cases)==119 else [])+['LOMO','LOEO']:
                result=calibrate_endpoints(cases,mats,energy,truth,raw,scheme=scheme)
                evaluations.append((scheme,result['predicted_positions_mm'],result['fold_ids']))
                for fold in result['folds']:coefficients.append(dict(method=method,scheme=scheme,**fold))
                if scheme=='ALL119':
                    for material in ['ALL_MATERIALS']+sorted(set(mats)):
                        selected=np.ones(len(cases),dtype=bool) if material=='ALL_MATERIALS' else np.asarray(mats)==material
                        beta=fit_energy_correction(energy[selected],truth[selected],raw[selected])
                        target=(truth-raw)[selected];fitted=beta['alpha0_mm']+beta['alpha1_mm_per_e100']*energy[selected]/100
                        residual=target-fitted;sst=float(np.sum((target-target.mean())**2))
                        energy_fits.append(dict(method=method,material=material,in_sample=True,r_squared=1-float(residual@residual)/sst if sst>0 else None,correction_fit_rmse_mm=float(np.sqrt(np.mean(residual**2))),**beta))
        for scheme,positions,folds in evaluations:
            errors=positions-truth
            metrics=aggregate_metrics({case:[error] for case,error in zip(cases,errors)})
            per=metrics.pop('per_condition');summaries.append(dict(method=method,scheme=scheme,in_sample=scheme=='ALL119',**metrics))
            for i,case in enumerate(cases):
                predictions.append(dict(case_id=case,material=mats[i],energy_mev=float(energy[i]),method=method,scheme=scheme,fold_id=folds[i],raw_position_mm=float(raw[i]),position_mm=float(positions[i]),dose_r80_mm=float(truth[i]),error_mm=float(errors[i])))
        if len(set(mats))>1:
            method_dispersions=across_material_dispersions(mats,energy,raw-truth)
            for result in method_dispersions:
                dispersion.append(dict(method=method,**result))
            dispersion_summary.append(dict(method=method,n_energies=len(method_dispersions),comprehensive_material_dispersion_mm=float(np.sqrt(np.mean([r['material_bias_sd_mm']**2 for r in method_dispersions])))))
    return dict(summary=summaries,predictions=predictions,coefficients=coefficients,material_dispersion=dispersion,material_dispersion_summary=dispersion_summary,energy_fits=energy_fits)

def score_repeated(rows,calibration_rows):
    """Apply fixed high-count fold coefficients to saved repeated endpoints.

    Conditions are equally weighted within each target count level. The
    repeated data never enter a new calibration fit. ALL119 remains separate
    and is not used as a held-out accuracy result.
    """
    high=score_saved(calibration_rows)
    shifts={(r['method'],r['scheme'],r['case_id']):r['position_mm']-r['raw_position_mm'] for r in high['predictions']}
    truths={r['case_id']:float(r['dose_r80_mm']) for r in calibration_rows}
    metadata={r['case_id']:(r['material'],float(r['energy_mev'])) for r in calibration_rows}
    counts=defaultdict(lambda:defaultdict(list));predictions=[];seen=set()
    for r in rows:
        case=r['case_id'];method=r['method'];level=int(r['n_primary']);key=(level,case,r['sample_id'],method)
        if key in seen:raise ValueError('Duplicate sample/method endpoint')
        seen.add(key)
        if method not in METHODS or case not in truths:raise ValueError('Unknown method or condition in repeated endpoint CSV')
        if level<=0 or (r['material'],float(r['energy_mev']))!=metadata[case]:raise ValueError('Invalid exposure or inconsistent repeated condition metadata')
        truth=float(r['dose_r80_mm'])
        if abs(truth-truths[case])>1e-10:raise ValueError('Repeated endpoints use a different dose reference')
        raw=float(r['position_mm'])
        for scheme in (['UC','LOMO','LOEO'] if method in ('TC','MG') else ['UC']):
            if (method,scheme,case) not in shifts:raise ValueError('Missing high-count calibration fold for repeated condition')
            position=raw+shifts[(method,scheme,case)];error=position-truth
            counts[(level,method,scheme)][case].append(error)
            predictions.append(dict(case_id=case,sample_id=r['sample_id'],n_primary=level,method=method,scheme=scheme,position_mm=position,dose_r80_mm=truth,error_mm=error))
    summaries=[];condition_stats=[]
    coverage=defaultdict(dict)
    for (level,case,sample,method) in seen:coverage[level].setdefault(method,set()).add((case,sample))
    for methods in coverage.values():
        signatures=list(methods.values())
        if any(values!=signatures[0] for values in signatures[1:]):raise ValueError('Methods must cover the same repeated samples within a count level')
    for (level,method,scheme),condition_errors in sorted(counts.items()):
        metrics=aggregate_metrics(condition_errors);per=metrics.pop('per_condition')
        summaries.append(dict(n_primary=level,method=method,scheme=scheme,**metrics))
        condition_stats.extend(dict(n_primary=level,method=method,scheme=scheme,case_id=case,**values) for case,values in per.items())
    return dict(summary=summaries,predictions=predictions,per_condition=condition_stats,calibration_source='Fixed high-count atomic endpoint folds; no repeat-sample calibration')
