"""Second hypothesis, exploratory only. Never evaluate these orders after 2023.

Only the entry-date universe of B. Blend two equally standardized rankings.
One choice from each consecutive tier of three to avoid selecting many highly
correlated names in a single model basket. Prior holdings are not rebalanced.
"""
import numpy as np
from ..data import C,SEG,HOLD
from ..evaluate import emit
from .book import TESTS,Strategy,replay
from .common import truncate,development,DEV
from .discovery import normalize
from .frozen import marks,confirm
from .robustness import dev_checks
from .settlement import reconcile

PRIMARY='diversifiedRisk'


def downturns(db,t,row):
    """Cosine similarity of losses. No use of any observation after the signal."""
    assert t>=60
    bar=db.tape[db.lut[t-60:t+1,db.sid[row]]]
    assert np.all(bar[:,:,SEG]==bar[0:1,:,SEG]) and np.min(bar[:,:,SEG])>0
    loss=np.maximum(-np.diff(np.log(bar[:,:,C]),axis=0),0)
    scale=np.linalg.norm(loss,axis=0)
    norm=loss/np.where(scale>1.e-10,scale,1.)
    mat=norm.T@norm
    assert np.isfinite(mat).all()
    return mat


def choose(mat):
    assert mat.shape==(30,30)
    pick=[0]
    for i in range(3,30,3):
        score=mat[i:i+3,pick].mean(1)
        pick.append(i+int(np.argmin(score)))
    return pick


def exposure(db,i):
    return min(.10,.008/db.stops[i])


def prepare(db,scores):
    assert db.year.max()==2023 and db.dates[-1]<='20231231'
    signal=.5*(normalize(db,scores['B'])+normalize(db,scores['P']))
    wide=db.top(signal,n=30)
    sparse=[];narrow=[];diverse=[]
    for t,row in enumerate(wide):
        if not row:
            sparse.append([]);narrow.append([]);diverse.append([])
            continue
        assert len(row)==30 and db.allowed[t]
        sim=downturns(db,t,row)
        sparse.append(row[::3])
        narrow.append(row[:10])
        diverse.append([row[j] for j in choose(sim)])
    orders={'B':db.top(scores['B']),'P':db.top(scores['P']),
            'consensus':narrow,'sparse':sparse,'diversified':diverse}
    books={}
    for k,row in orders.items():
        books[k]=Strategy(row)
        books[k+'Risk']=Strategy(row,cap=lambda j:exposure(db,j))
    return wide,books


def companion(db,wide,rng):
    """Negative control with the same number per rank tier and same #1."""
    rows=[]
    for row in wide:
        if len(row)==0:rows.append([]);continue
        choice=rng.integers(0,3,9)
        rows.append([row[0]]+[row[i*3+3+u] for i,u in enumerate(choice)])
    return Strategy(rows,cap=lambda j:exposure(db,j))


def basket_diagnostics(db,orders,name):
    summary=[]
    for t,row in enumerate(orders):
        if not row or t+HOLD>=db.days:continue
        n=len(row)
        if n!=10:raise ValueError('incomplete basket')
        sim=downturns(db,t,row)
        realized=db.net[row]
        complete=np.isfinite(realized).all()
        summary.append([sim[np.triu_indices(n,1)].mean(),float(complete),
                    realized.mean() if complete else 0.,
                    (realized<=-.05).sum() if complete else 0])
    s=np.array(summary)
    settled=s[s[:,1]>0]
    emit('gCandidates',mode=name,n=len(s),observed=len(settled),cosine=s[:,0].mean(),
         cross=100*settled[:,2].mean(),q05=100*np.percentile(settled[:,2],5),
         clustered=100*(settled[:,3]>=7).mean())


def study(db):
    truncate(db)
    scores=marks(db,full=False)
    wide,books=prepare(db,scores)
    confirm(db,{k:books[k] for k in ('B','P')})
    development(db,'diversification',books)
    for k,v in books.items():
        if not k.endswith('Risk'):basket_diagnostics(db,v.orders,k)
        for case in TESTS:
            r=replay(db,v,db.span(*DEV['dev']),TESTS[case])
            if case in ['std','strict']:
                reconcile(db,r,TESTS[case])
            emit('gOrders',mode=k,test=case,**r.metrics())
    dev_checks(db,books)
    fields='cagr dd win avg exposure'.split()
    comparisons=['std','strict','hard']
    rng=np.random.default_rng(302016)
    for j in range(61):
        book=books[PRIMARY] if j==0 else companion(db,wide,rng)
        for test in comparisons:
            r=replay(db,book,db.span(*DEV['dev']),TESTS[test])
            m=r.metrics()
            emit('gControl',trial=j,test=test,**{k:m[k] for k in fields})
    print('REBUILD_EXPLORATORY',db.dates[-1],PRIMARY,flush=True)
