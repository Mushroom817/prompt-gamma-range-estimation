"""Command-line entry points for the manuscript algorithms and saved evaluations."""
from __future__ import annotations
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from . import __version__
from .io import load_profile,load_initialization,write_json,read_rows,write_rows,json_value
from .reference import calculate_reference
from .tc import fit_tc
from .pipeline import score_saved,score_repeated
from .sampling import conditional_poisson,transport_combinations

def _fit(input_path,case,initialization,timeout,generic_only=False,reference_only=False):
    x,counts,metadata=load_profile(input_path,case)
    rows,attempts,trace=calculate_reference(x,counts)
    result={'version':__version__,'profile':metadata,'input_sha256':hashlib.sha256(Path(input_path).read_bytes()).hexdigest(),'reference_results':rows,'reference_attempts':attempts}
    if not reference_only:
        init=load_initialization(initialization) if initialization else None
        result['tc']=fit_tc(x,counts,init,timeout_seconds=timeout,generic_only=generic_only)
    return x,counts,result

def _write_tables(directory,result):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    for name,value in result.items():
        if isinstance(value,list):write_rows(directory/(name+'.csv'),value)
    write_json(directory/'evaluation.json',result)

def _short_fit(result):
    positions={r['Method']:r.get('Position_mm') for r in result['reference_results']}
    if 'tc' in result:positions['TC']=result['tc'].get('position_mm')
    return dict(profile=result['profile'],positions_mm=positions,tc_status=result.get('tc',{}).get('status','NOT_REQUESTED'))

def main(argv=None):
    parser=argparse.ArgumentParser(
        prog='pg-range', description='Constrained TC and reference PG range estimation',
        epilog='Code-only distribution: supply your own input files. Example: pg-range fit --input profile.csv --generic-only --output fit.json. Run a subcommand with --help for its input requirements.')
    parser.add_argument('--version',action='version',version=__version__)
    sub=parser.add_subparsers(dest='command',required=True)
    fit=sub.add_parser('fit',help='Fit one supplied PG depth profile',description='Input is CSV (x_mm, counts) or NPZ (x_mm, counts; case_id for multiple profiles). The fixed grid is 700 bin centers from 0.25 to 349.75 mm at 0.5 mm spacing. Choose archived initialization for the 18-start protocol, --generic-only for 12 starts, or --reference-only. No research inputs or initialization archives are distributed.')
    fit.add_argument('--input',required=True,type=Path);fit.add_argument('--case');fit.add_argument('--initialization',type=Path,help='User-supplied NPZ with params (10,), starts_params (N,10), starts_objective (N,), N >= 4');fit.add_argument('--timeout',type=float,default=300.)
    fit.add_argument('--generic-only',action='store_true',help='Explicit 12-start non-paper mode without an archived initialization')
    fit.add_argument('--reference-only',action='store_true');fit.add_argument('--output',required=True,type=Path)
    score=sub.add_parser('score-saved',help='Evaluate user-supplied atomic endpoints and calibration folds',description='CSV columns: case_id, material, energy_mev, n_primary, method, position_mm, dose_r80_mm. Atomic calibration requires n_primary=1000000000 and complete shared conditions for the supplied methods. See the synthetic pipeline tests for a generated input example.')
    score.add_argument('--input',type=Path,required=True);score.add_argument('--output',type=Path,default=Path('outputs/score'))
    repeated=sub.add_parser('score-repeated',help='Evaluate saved repeat endpoints with fixed high-count fold calibration',description='Repeat CSV columns: n_primary, case_id, sample_id, method, position_mm, material, energy_mev, dose_r80_mm. Supply the atomic calibration CSV separately; calibration is held fixed across repeat samples.')
    repeated.add_argument('--input',type=Path,required=True);repeated.add_argument('--calibration',type=Path,required=True);repeated.add_argument('--output',type=Path,required=True)
    poisson=sub.add_parser('sample-poisson',help='Generate an explicit new conditional Poisson stream')
    poisson.add_argument('--input',type=Path,required=True);poisson.add_argument('--case');poisson.add_argument('--seed',type=int,required=True);poisson.add_argument('--target-primaries',type=int,required=True);poisson.add_argument('--reference-primaries',type=int,default=10**9);poisson.add_argument('--replicates',type=int,default=30);poisson.add_argument('--output',type=Path,required=True)
    combination=sub.add_parser('sample-combinations',help='Combine a supplied batch_counts NPZ using an explicit new stream')
    combination.add_argument('--input',type=Path,required=True);combination.add_argument('--seed',type=int,required=True);combination.add_argument('--rounds',type=int,default=10);combination.add_argument('--group-size',type=int,default=10);combination.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    try:
        if args.command=='fit':
            _,_,result=_fit(args.input,args.case,args.initialization,args.timeout,args.generic_only,args.reference_only);write_json(args.output,result);print(json.dumps(json_value(_short_fit(result)),indent=2,allow_nan=False))
        elif args.command=='score-saved':
            result=score_saved(read_rows(args.input));_write_tables(args.output,result);print(json.dumps(json_value(result['summary']),indent=2,allow_nan=False))
        elif args.command=='score-repeated':
            result=score_repeated(read_rows(args.input),read_rows(args.calibration));_write_tables(args.output,result);print(json.dumps(json_value(result['summary']),indent=2,allow_nan=False))
        elif args.command=='sample-poisson':
            x,raw,meta=load_profile(args.input,args.case);draws=conditional_poisson(raw,rng=args.seed,target_primaries=args.target_primaries,reference_primaries=args.reference_primaries,replicates=args.replicates)
            args.output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(args.output,x_mm=x,counts=draws,n_primary=np.int64(args.target_primaries));write_json(args.output.with_suffix('.json'),dict(seed=args.seed,profile=meta,historical_sample_identity=False,target_primaries=args.target_primaries,reference_primaries=args.reference_primaries,replicates=args.replicates))
        elif args.command=='sample-combinations':
            with np.load(args.input,allow_pickle=False) as z:x=z['x_mm'].copy();batches=z['batch_counts'].copy()
            result=transport_combinations(batches,rng=args.seed,rounds=args.rounds,group_size=args.group_size);args.output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(args.output,x_mm=x,**result);write_json(args.output.with_suffix('.json'),dict(seed=args.seed,rounds=args.rounds,group_size=args.group_size,historical_sample_identity=False))
    except (ValueError,KeyError,OSError) as exc:parser.exit(2,f'pg-range: {exc}\n')
