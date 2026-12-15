"""Paired uncertainty for the four fixed comparisons, using aggregate NAV only.

This is a sensitivity analysis. It does not undo the larger search that
preceded selection. December 2026 is a partial observation through the 14th.
"""
import json
from pathlib import Path
import numpy as np
from four_history import TRIALS


def monthly(table):
    wealth = np.array([[1]+table[k]['month'] for k in TRIALS],float).T
    if not np.isfinite(wealth).all() or wealth.min()<=0:
        raise ValueError('bad paths')
    return wealth, np.diff(np.log(wealth),axis=0)


def paired(table,block=3,reps=12000):
    """Joint circular resampling in months. Return simple CAGR gaps in pp."""
    wealth,log_returns=monthly(table)
    months=len(log_returns)
    if not 0<block<months or months%block or reps<100:
        raise ValueError('block')
    # Recover the common fractional number of years from the published path.
    years=np.log(wealth[-1,0])/np.log1p(table['base']['cagr']/100)
    observed=100*np.expm1(log_returns.sum(0)/years)
    np.testing.assert_allclose(observed,[table[k]['cagr'] for k in TRIALS],atol=3e-5,rtol=0)
    rng=np.random.default_rng(77801+months+block)
    idx=(rng.integers(0,months,(reps,months//block,1))+np.arange(block)).reshape(reps,months)%months
    draw=100*np.expm1(log_returns[idx].sum(1)/years)
    delta=draw[:,1:]-draw[:,:1]
    point=observed[1:]-observed[0]
    spread=delta.std(0,ddof=1)
    if np.any(spread<1e-12):
        raise ValueError('redundant paths')
    maximum=np.abs((delta-point)/spread).max(1)
    pad=spread*np.quantile(maximum,.95)
    return {k:dict(delta=point[i],low=point[i]-pad[i],high=point[i]+pad[i],
                   pointLow=np.quantile(delta[:,i],.025),pointHigh=np.quantile(delta[:,i],.975))
            for i,k in enumerate(list(TRIALS)[1:])}


def summary(table):
    wealth,r=monthly(table)
    simple=100*np.expm1(r)
    down,up,flat=(simple[:,0]<0,simple[:,0]>0,simple[:,0]==0)
    if not (down.any() and up.any()) or len(r)<13:
        raise ValueError('insufficient history')
    return dict(months=len(r),bLossMonths=int(down.sum()),bWinMonths=int(up.sum()),
                flatMonths=int(flat.sum()),up=simple[up].mean(0).tolist(),down=simple[down].mean(0).tolist(),
                won=(simple>0).sum(0).tolist(),before=(100*(wealth[-13]-1)).tolist(),
                last=(100*(wealth[-1]/wealth[-13]-1)).tolist(),
                paired={str(b):paired(table,b) for b in [1,3,6]})


if __name__=='__main__':
    source=Path(__file__).parents[1]/'compare-history.js'
    data=json.loads(source.read_text().split(' = ',1)[1].strip().removesuffix(';'))
    print(json.dumps({k:summary(data[k]) for k in ('main','full')},allow_nan=False,indent=2))
