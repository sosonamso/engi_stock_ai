"""Fixed B+ experiments. No order interfaces. Output only aggregate accounts."""
import sys
import traceback
from functools import lru_cache
import numpy as np
import b_followup
import investor_study as inv
from regime_study import switch, classify
from risk_model import Ledger

SCENARIOS = dict(base={}, cost=dict(slip=.0015), delay=dict(lag=2), lost=dict(cut=1.))
# Max initial planned loss, breadth sizing, pairwise correlation veto
POLICIES = dict(standard=(0,False,False), risk50=(.005,False,False),
                risk75=(.0075,False,False), breadth=(0,True,False),
                corr=(0,False,True), joint=(.0075,True,True))


def limiter(bars, state):
    @lru_cache(maxsize=30000)
    def unit(t,k):
        if t<60:
            return None
        x = bars[t-60:t+1,k]
        if not (np.all(x[:,0]==x[-1,0]) and np.all(x[:,2]>0)):
            return None
        r = x[1:,2]/x[:-1,2]-1
        r -= r.mean()
        norm = np.linalg.norm(r)
        return r/norm if norm>1e-12 else None

    def policy(rule):
        risk, scale, corr = POLICIES[rule]
        def limit(t,k,book,stop):
            if corr:
                u = unit(t,k)
                if u is not None:
                    for j in book:
                        v = unit(t,j)
                        if v is not None and u@v >= .70:
                            return 0.
            size = (.10,.075,.05)[state[t]] if scale else .1
            return min(size,risk/stop) if risk else size
        return limit
    return policy


def study(f,bars,flows,lag):
    days = f['dates'].tolist()
    state = classify(f['breadth'][:,1],65)
    # Retain B outside the middle regime. Test each flow family independently.
    groups = dict(persist=[4,5,10,11,16,17], change=[3,9,15])
    other = {k:np.full((len(days),10),-1,dtype='int32') for k in groups}
    def observer(t,sid,r,foreign,ok,liquid):
        z, valid = inv.lagged(t,sid,bars,flows,lag)
        np.testing.assert_array_equal(valid,ok)
        for key,cols in groups.items():
            val = .8*r+.2*z[:,cols].mean(1)
            other[key][t] = sid[np.lexsort((-liquid,-val))[:10]]
    picks,atr,cap = inv.build(f,bars,flows,lag,observer=observer)
    ledger = Ledger(bars,days,atr,atr)
    inv.periods(ledger)
    policy = limiter(bars,state)
    models = {'B':picks['B']}
    for key,mat in dict(Plus=picks['B20'],**other).items():
        models[key] = switch(dict(B=picks['B'],N=mat),cap,state,'BNB')[0]
    features = np.zeros((len(days),10,3),int)
    for tag in (inv.WINDOWS if lag==1 else ['all']):
        window = ledger.periods[tag]
        i,j,_ = window
        ends = [t-i for t in range(i,j+1) if t==j or days[t][:6]!=days[t+1][:6]]
        for label,kw in (SCENARIOS.items() if tag=='all' and lag==1 else [('base',{})]):
            for model,orders in models.items():
                if np.any(orders[i:j+1]<0):
                    raise ValueError('missing ranks')
                for rule in (POLICIES if model in ('B','Plus') else ['standard']):
                    name = f'{lag} {tag} {label} {model} {rule}'
                    result,curve = b_followup.account(bars,orders,atr,cap,ledger.tax,features,
                        window,'B',limit=None if rule=='standard' else policy(rule),**kw)
                    if rule=='standard':
                        _,ref = ledger.run(orders,(cap,0.),'atr2c',15,tag,curve=True,**kw)
                        np.testing.assert_allclose(curve,ref,rtol=1e-10,atol=.001)
                        if tag=='all' and label=='base' and model in ('B','Plus'):
                            expected = .282001893 if model=='B' else (.367237862 if lag==1 else .325031)
                            np.testing.assert_allclose(result[0],expected,atol=.00001)
                    inv.emit('acct '+name,result)
                    if lag==1 and tag=='all' and label=='base':
                        inv.emit('month '+model+' '+rule,np.array(curve)[ends]/1e8)


def tests():
    b_followup.checks()
    bars = np.ones((62,3,6))
    bars[:,:,2] = np.arange(1,63)[:,None]
    bars[61,1,2] = 10000
    bars[50,2,0] = 2
    p = limiter(bars,np.arange(62)%3)
    assert p('corr')(60,0,{1:None},.08)==0
    assert p('corr')(60,0,{2:None},.08)==.1
    assert np.isclose(p('risk50')(60,0,{},.1),.05)
    assert p('breadth')(59,0,{},.1)==.05
    assert p('joint')(61,0,{},.04)==.075


if __name__=='__main__':
    try:
        tests()
        if sys.argv[1:]==['run']:
            data = inv.inputs()
            for lag in (1,2):
                study(*data,lag)
            print('RS_COMPLETE',inv.D.hexdigest())
    except Exception as exc:
        print('STUDY_FAILED',type(exc).__name__,[f.lineno for f in traceback.extract_tb(exc.__traceback__)])
        sys.exit(1)
