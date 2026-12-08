"""Portable profile, initialization, and result I/O."""
from __future__ import annotations
from pathlib import Path
import csv,json,math
import numpy as np

def json_value(value):
    if isinstance(value, dict):return {str(k):json_value(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [json_value(v) for v in value]
    if isinstance(value,np.ndarray):return json_value(value.tolist())
    if isinstance(value,np.generic):return json_value(value.item())
    if isinstance(value,float) and not math.isfinite(value):return None
    if isinstance(value,Path):return str(value)
    return value

def write_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(json_value(value),indent=2,allow_nan=False)+'\n',encoding='utf-8')

def read_rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def write_rows(path, records):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not records:
        path.write_text('',encoding='utf-8');return
    keys=list(dict.fromkeys(k for row in records for k in row))
    with path.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');writer.writeheader()
        for record in records:
            row={k:json_value(v) for k,v in record.items()}
            writer.writerow({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in row.items()})

def load_profile(path,case=None):
    """Read canonical NPZ arrays or a CSV with x_mm and counts columns.

    A multi-case NPZ contains case_id, x_mm, and counts. A one-profile NPZ may
    omit case_id and contain a 1D counts array. No pickle is loaded.
    """
    path=Path(path)
    if path.suffix.lower()=='.csv':
        data=read_rows(path)
        if not data or not {'x_mm','counts'}<=data[0].keys():raise ValueError('Profile CSV requires x_mm and counts columns')
        return np.asarray([float(r['x_mm']) for r in data]),np.asarray([float(r['counts']) for r in data]),{'case_id':case or path.stem}
    with np.load(path,allow_pickle=False) as z:
        x=z['x_mm'].copy();counts=z['counts'].copy();meta={}
        if counts.ndim==2:
            if case is None:raise ValueError('Choose --case for a multi-case NPZ')
            ids=z['case_id'].astype(str);ix=np.flatnonzero(ids==case)
            if ix.size!=1:raise ValueError(f'Case {case!r} must occur exactly once in the input')
            i=int(ix[0]);counts=counts[i]
            for key in ['case_id','material','energy_mev','n_primary']:
                if key in z:meta[key]=z[key][i].item()
        elif counts.ndim!=1:raise ValueError('counts must be a vector or a case-by-depth matrix')
        else:meta['case_id']=case or path.stem
    return x,counts,meta

def load_initialization(path):
    with np.load(path,allow_pickle=False) as z:
        return {key:z[key].copy() for key in ['params','starts_params','starts_objective']}
