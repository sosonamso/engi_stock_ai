"""Descriptive selection audit using separate calendar-year accounts, 2016–23.

The eight signs are shared across the entire family (2**8 assignments).
The annual observations can be dependent through expanding training sets.
The randomization is a sensitivity diagnostic conditional on this fixed list.
"""
import itertools
import json
from pathlib import Path
import sys
import numpy as np

PREFIX='LABROW rAnnual '


def load(paths):
    records={}
    for file in paths:
        lines=Path(file).read_text().splitlines()
        if (not lines[-1].startswith('LAB_COMPLETE ') or any(x.startswith('LAB_ERROR') for x in lines)
                or not any('PANEL_OK 20100104 20261214 4172 2212879' in x for x in lines)):
            raise ValueError('incomplete record')
        for s in lines:
            if not s.startswith(PREFIX):continue
            rec=json.loads(s[len(PREFIX):])
            key=rec['family']+'::'+rec['mode']
            a=np.array(rec['years'],float)
            if key in records or a.shape!=(8,4) or not np.isfinite(a[:,0]).all() or (a[:,0]<=-100).any():
                raise ValueError('annual series')
            records[key]=a[:,0]
    return records


def diagnostic(records,reference='phaseB::base'):
    keys=list(records)
    values=np.log1p(np.stack(list(records.values()))/100)
    d=values-values[keys.index(reference)]
    first=np.unique(np.round(d,decimals=9),axis=0)
    num=np.linalg.norm(d,axis=1)
    z=d/np.where(num==0,1,num)[:,None]
    flips=np.array(list(itertools.product([-1,1],repeat=8)))
    # Self-normalization is invariant under sign flip. No fitted residuals.
    score=z@flips.T
    obs=np.abs(score[:,-1])
    maximum=np.abs(score).max(axis=0)
    result={}
    for i,key in enumerate(keys):
        result[key]=dict(beatYears=int((d[i]>1.e-9).sum()),meanLogGap=100*d[i].mean(),
                         marginal=float((np.abs(score[i])>=obs[i]-1.e-10).mean()),
                         family=float((maximum>=obs[i]-1.e-10).mean()))
    return dict(records=len(keys),unique=len(first),draws=len(flips),results=result)


if __name__=='__main__':
    print(json.dumps(diagnostic(load(sys.argv[1:])),allow_nan=False))
