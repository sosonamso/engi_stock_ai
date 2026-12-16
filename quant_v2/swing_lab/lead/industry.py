"""Time-stamped industry breadth, foreign/institutional buying and statements."""
import numpy as np

from ..data import SEG
from ..evaluate import emit
from ..pullback.outcomes import play
from ..rebuild.book import Strategy, TESTS, replay
from ..rebuild.settlement import reconcile
from ..joint.accounts import effects
from ..shortlist import prepare
from ..stages import low_atr
from .risk import details
from .signals import leadership, percentiles
from .forms import variants
from .statistics import event_summary, PERIODS, samples, contrast


def peers(groups,r,above):
    """Group excluding self. Unknown includes firms with fewer than four peers."""
    group = np.asarray(groups,int)+1
    num = np.bincount(group)[group]-1
    valid = (group>0) & (num>=4)
    def avg(x):
        return (np.bincount(group,weights=x)[group]-x)/np.maximum(num,1)
    p = np.full(len(group),np.nan)
    breadth = np.full(len(group),np.nan)
    if valid.sum()>=2:
        p[valid] = percentiles(avg(r)[valid])
        breadth[valid] = avg(above.astype(float))[valid]
    return np.column_stack([p,breadth])


def flow(db):
    # No observation on the signal date is used. A recording break is unknown.
    rows = np.load(db.root/'flow.npy',mmap_mode='r')
    start = int(rows[:,0].min())
    tape = np.full((db.days-start,db.lut.shape[1],2),np.nan)
    tape[rows[:,0].astype(int)-start,rows[:,1].astype(int)] = rows[:,3:5]
    joint = np.full(db.n,np.nan)
    for t in range(start+5,db.days):
        sl = db.sl(t)
        sid = db.sid[sl]
        history = tape[t-start-5:t-start,sid]
        segments = db.tape[db.lut[t-5:t+1,sid],SEG]
        ok = np.isfinite(history).all((0,2)) & (segments==segments[-1:]).all(0)
        joint[sl][ok] = (history[:,ok].sum(0)>0).all(1)
    emit('ldFlow',rows=len(rows),start=db.dates[start],end=db.dates[int(rows[:,0].max())],
         covered=np.isfinite(joint).sum())
    return joint


def history(db,sector):
    """Use every dated listing as of T, including the 2018 vintage."""
    z = np.full((db.n,2),np.nan)
    for t in range(db.days):
        sl = db.sl(t)
        if not (sector[sl] >= 0).any():
            continue
        z[sl] = peers(sector[sl],db.x[sl,2],db.x[sl,20]>0)
    return z


def tags(db):
    side = np.memmap(db.root/'peers',dtype='f8',mode='r').reshape(-1,3)
    assert len(side)==db.n
    sector, sales, margin = side.T
    z = history(db,sector)
    measured = np.isfinite(z[:,0])
    up = (z[:,0]>=.70)&(z[:,1]>=.50)
    money = flow(db)
    known = np.isfinite(money)
    bought = money==1.
    funds = np.isfinite(sales)&np.isfinite(margin)
    good = (sales>=.15)&(margin>0)
    return sector,dict(peers=(measured,up),flow=(known,bought),
                       both=(known & measured,up & bought),fund=(funds,good))


def partition(group,rules):
    total = group['all']
    a = {}
    for name,(known,hit) in rules.items():
        a[name+'Yes'] = total & known & hit
        a[name+'No'] = total & known & ~hit
        a[name+'NA'] = total & ~known
    return a


def cohorts(db,tr,masks):
    for group,pat in variants(db,tr).items():
        o = play(db,pat.e)
        raw = pat.masks
        tag = {k:(m[pat.e.ix],d[pat.e.ix]) for k,(m,d) in masks.items()}
        for key,flags in [('all',raw['all']),('focus',raw['launch' if group=='cross' else 'quiet'])]:
            cuts = partition({'all':flags},tag)
            for pr,years in [('test',(2024,2026)),('pre',(2021,2023))]:
                span = db.span(*years)
                for name,select in cuts.items():
                    if pr=='pre' and not name.startswith('peers'):
                        continue
                    summary = event_summary(pat.e,o,select,span,ci=pr=='test')
                    if summary['n']<10:
                        summary = {k:summary[k] for k in ('signals','completed','n')}
                    emit('ldPeerSample',group=group,period=pr,mode=name,base=key,**summary)
                if key!='all' or pr!='test':
                    continue
                for name in ('peers','flow','both'):
                    use = cuts[name+'Yes']|cuts[name+'No']
                    mat = samples(pat.e.subset(use),o.subset(use),cuts[name+'Yes'][use],span)
                    if mat[:,3].sum()>=20:
                        emit('ldPeerMatch',group=group,period=pr,mode=name,**contrast(mat,span))


def limit_rows(rows,sector,n=2):
    """Cap offers per signal day only. Do not merge unmatched issuers."""
    result = []
    for row in rows:
        seen,keep = {},[]
        for i in row:
            g = sector[i]
            if g>=0 and seen.get(g,0)>=n:
                continue
            keep.append(i)
            if g>=0:
                seen[g] = seen.get(g,0)+1
        result.append(keep)
    return result


def plan(db,top,sector,flags):
    low = low_atr(db,top)
    result = dict(B=top,low=low,industryCap=limit_rows(low,sector))
    for k in ('peers','flow','both'):
        known,good = flags[k]
        up = known & good
        result[k+'Order'] = [sorted(r,key=lambda i:-int(up[i])) for r in low]
        result[k+'Keep'] = [[i for i in r if i in low[d] or up[i]] for d,r in enumerate(top)]
        result[k+'Skip'] = [[i for i in r if not known[i] or good[i]] for r in low]
    return result


def study(db):
    sector, flags = tags(db)
    for year in range(2020,2027):
        use = db.year[db.t]==year
        emit('ldCoverage',year=year,n=use.sum(),counts={k:[(m&use).sum(),(m&v&use).sum()]
                                                       for k,(m,v) in flags.items()})
    tr = leadership(db)
    cohorts(db,tr,flags)
    plans = plan(db,prepare(db),sector,flags)
    for pr,span in [('test',(2024,2026)),('sectorAll',(2021,2026)),('sectorPre',(2021,2023))]:
        for case in (['strict','capped'] if pr=='test' else ['strict']):
            books = {}
            for key,orders in plans.items():
                if pr!='test' and key.startswith(('flow','both')):
                    continue
                spec = TESTS[case]
                z = replay(db,Strategy(orders),db.span(*span),spec)
                reconcile(db,z,spec)
                books[key] = z
                emit('ldPeerBook',mode=key,period=pr,case=case,**details(z))
            base = books['low']
            m = np.column_stack([np.log1p(r.series()) for r in books.values()])
            pairs = [(k,'low') for k in books if k!='low']
            for row in effects(m,base.length,list(books),pairs,20,5000):
                emit('ldPeerCI',period=pr,case=case,**row)
