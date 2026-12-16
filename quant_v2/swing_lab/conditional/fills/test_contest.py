import unittest
import numpy as np
from ..ledger import original
from ..test_orders import candle,stub
from ...joint.accounts import effects
from .execution import plan
from .contest_books import (account,account_stats,modes,limits,prepared,fresh,WINDOWS,ORDER)
from .contest import paths,bands,validate


class Comparison(unittest.TestCase):
    def panel(self,with_rsi=False):
        d=stub(85,3)
        d.stops=np.full(d.n,.06)
        d.x[:,44]=np.log1p(6.e9)
        d.x[1,44]=np.log1p(8.e10)
        d.allowed=np.ones(d.days,bool)
        d.breadth=np.full((d.days,2),.60)
        d.ptr=np.arange(d.days+1)*120
        d.breadth[[0,25],1]=.35
        off=[[] for _ in range(d.days)]
        if with_rsi:
            off[20]=[60]
            d.allowed[20]=False
        top=[list(t*3+np.arange(3)) if d.allowed[t] else [] for t in range(d.days)]
        return d,top,original(d,off,tag='rsi')

    def test_clock(self):
        d,q,arm=self.panel(True)
        spec=modes(plan(d,q,'regular'))
        r=account(d,spec,arm,'zoneWait',(0,45))
        b=account_stats(d,r,spec,'zoneWait')
        self.assertEqual([(x.day,x.reason) for x in r.trades[:4]],[(1,'time')]*3+[(21,'time')])
        self.assertEqual([tr.day for tr in r.trades if d.sid[tr.ix]==1],[1,26])
        self.assertEqual(b['blocked'],8)
        self.assertEqual(b['expiry'],5)
        book=limits(prepared(d,spec,arm,'zoneWait',(0,45)),'default')
        nav,n=fresh(book,0,45)
        self.assertEqual(n,r.rejected)
        np.testing.assert_allclose(nav,r.nav)

    def test_resets(self):
        d,q,arm=self.panel(True)
        for t in (1,2,39):candle(d,t,10000,10050,9900,10000,2)
        candle(d,2,10000,12000,9900,9900,1)
        candle(d,13,10000,10100,9100,9300,0)
        for adverse in (True,False):
            spec=modes(plan(d,q,'regular'),adverse)
            self.assertEqual(list(spec['liquidOpen'][1][:3]),[False,True,False])
            self.assertTrue(spec['unionOpen'][1][:3].all())
            self.assertEqual(list(spec),list(ORDER))
            for k in ORDER:
                v=prepared(d,spec,arm,k,(0,83))
                for w in WINDOWS:
                    book=limits(v,w)
                    self.assertLess(validate(d,spec,arm,k,w,book,0,83),.01)
                    self.assertLess(validate(d,spec,arm,k,w,book,7,72,1.e7),.01)

    def test_start_is_cash(self):
        log=np.log1p(np.array([[[-.20,.1],[.10,-.22],[.15,0.]]]))
        growth,dd=paths(log,1.)
        np.testing.assert_allclose(dd,[[-20.,-22.]])
        np.testing.assert_allclose(growth,[[1.2,-14.2]])

    def test_paired(self):
        names=['a','b','c']
        pairs=[('a','b'),('b','c')]
        x=np.random.default_rng(413).normal(0,.005,(124,3))
        args=(names,pairs)
        ref=effects(x,1.5,*args,20,80)
        out=list(bands(x,*args,1.5,20,80))
        for i,r in enumerate(ref):
            metric,v=out[i]
            self.assertEqual(metric,'cagr')
            for k in ('diff','interval','simultaneous'):np.testing.assert_allclose(v[k],r[k])
        self.assertEqual(out[2][0],'draw')
