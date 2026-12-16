"""Do the same order conclusions hold with the existing pre-open AI screens?"""
import numpy as np
from ..evaluate import emit
from ..joint.fit import fit
from ..rebuild.book import TESTS,replay
from .breadth import market
from .bplace import flatix,stop
from .combination import recovery
from .features import features
from .ledger import original,compare,simulate
from .statistics import period
from .orders import Bid


def study(db,fresh=False):
    _,specs=fit(db,fresh)
    f=features(db)
    m=market(db,f,f.rsi5)
    ix=np.flatnonzero(f.only&f.rsi5)
    for style,terms in [('regular',TESTS['strict']),('hard',TESTS['capped'])]:
        adds=recovery(db,f,m,ix,style)['ten']
        for tag in ('B','low8','trim','mlp','lstm','edge','both8','joint','equalB','boost'):
            if style=='hard' and tag not in ('trim','both8','joint'):continue
            spec=specs[tag]
            raw=flatix(spec.orders)
            base=original(db,spec.orders,cap=spec.cap,classic=terms)
            span=period(db,'ai')
            check=simulate(db,[base],span)
            r=replay(db,spec,span,terms)
            np.testing.assert_allclose(check.nav,r.nav,atol=.001,rtol=0)
            assert check.offered==r.offered and len(r.trades)==len(check.trades)
            emit('rsScreen',mode=tag,style=style,signals=len(raw),offered=check.offered,n=len(r.trades),
                 orders=sum(len(row)>0 for row in spec.orders),error=np.max(np.abs(check.nav-r.nav)))
            table={'B':[base],'BPlus':[base,adds]}
            for k,bid in [('one',Bid('plus1',cross=terms.costs.through,slip=terms.costs.slip)),
                          ('touch',Bid('plus1',proof='touch',slip=terms.costs.slip)),
                          ('two',Bid('plus2',cross=terms.costs.through,slip=terms.costs.slip))]:
                candidate=stop(db,raw,bid,terms,cap=spec.cap,tag='B')
                table[k]=[candidate]
                if k!='touch':table[k+'Plus']=[candidate,adds]
            compare(db,table,('ai','main','test','follow'),'screen',group=tag+style,control='B',
                    ci=(style=='regular' and tag in ('trim','joint','both8','boost')),
                    curve=('B','one','onePlus') if tag in ('trim','joint') else ())
