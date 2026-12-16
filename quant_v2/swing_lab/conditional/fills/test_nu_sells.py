from contextlib import redirect_stdout
import io
import unittest
import numpy as np

from ...data import FEE,VOL
from ...account import Lot,BASE
from ...rebuild.book import TESTS
from ..test_orders import stub,candle
from .nu_sells import RULES,Sale,Staged,Supply,tape,fixed,equivalent
from .nusale import run,changes,properties
from .execution import plan
from .hold_trials import tables
from .rulecheck import book


def market(n=110,m=12):
    d=stub(n,m)
    d.stops=np.full(d.n,.06)
    d.x[:,44]=np.log1p(3.e9)
    return d


def staged(d,k='flat',n=100):
    t=21
    lot=Lot(d,t-1,t,d.tape[d.lut[t,0]],n,BASE,TESTS['strict'].costs)
    return Staged(lot,RULES[k],Supply(d))


def signals(d):
    return tables(plan(d,[list(range(t*12,t*12+10)) if t>=20 else [] for t in range(d.days)],'regular'))


class QuantityTest(unittest.TestCase):
    def test_prior_only(self):
        d=market(m=1)
        candle(d,21,10000,12000,9800,11700)
        d.tape[d.lut[21,0],VOL]=500
        for name,n in [('flat',65),('thin',13),('actual',25),('daily',100),('stops',100)]:
            pos=staged(d,name)
            paid,trade=pos.update(21,False)
            self.assertAlmostEqual(paid,n*11500*(1-FEE-d.tax[21])*.999)
            self.assertEqual(trade is None,n<100)
            self.assertEqual(pos.left,100-n)
            self.assertEqual(pos.rec.first,n)
    def test_cash_released(self):
        d=market(m=1)
        candle(d,21,10000,12000,9800,11700)
        pos=staged(d)
        start,w=pos.update(21,False)
        self.assertIsNone(w)
        self.assertAlmostEqual(pos.value,35*11700)
        candle(d,22,9700,10400,9700,10000)
        end,sold=pos.update(22,False)
        self.assertAlmostEqual(end,35*9700*(1-FEE-d.tax[22])*.999)
        self.assertAlmostEqual(sold.proceeds,start+end)
        self.assertEqual((pos.rec.duration,sold.reason,sold.end,pos.rec.days),(1,'target',22,2))
        with self.assertRaises(ValueError):pos.update(23,False)
    def test_rest_vs_age(self):
        d=market(m=1)
        candle(d,21,10000,12000,9800,11700)
        pos=staged(d,'rest')
        pos.update(21,False)
        for t in range(22,40):self.assertEqual(pos.update(t,False),(0.,None))
        final,trade=pos.update(40,False)
        self.assertEqual((trade.end,pos.rec.duration),(40,19))
        self.assertGreater(final,0.)
        pos=staged(d,'rest')
        pos.update(21,False)
        candle(d,22,9800,10000,9000,9200)
        self.assertEqual(pos.update(22,False),(0.,None))
        self.assertEqual(pos.update(23,False)[1].end,23)
    def test_gap_pinned(self):
        d=market(m=1)
        candle(d,21,10000,10100,8800,9300)
        candle(d,22,9100,9300,8500,9000)
        candle(d,23,6300,6300,6300,6300)
        pos=staged(d,'stops')
        self.assertEqual(pos.update(21,False),(0.,None))
        self.assertIsNone(pos.update(22,False)[1])
        self.assertEqual(pos.update(23,False),(0.,None))
        self.assertEqual(pos.update(24,False)[1].end,24)
        self.assertEqual(pos.rec.duration,2)
    def test_break_after_partial(self):
        d=market(m=1)
        candle(d,21,10000,12000,9800,11700)
        pos=staged(d)
        a,_=pos.update(21,False)
        d.lut[22,0]=0
        for i in range(22,40):self.assertEqual(pos.update(i,False),(0.,None))
        b,tr=pos.update(40,False)
        self.assertEqual(tr.reason,'break')
        self.assertAlmostEqual(b,35*11700*.7*(1.-FEE-d.tax[40]-.001))
        self.assertAlmostEqual(tr.proceeds,a+b)
        self.assertEqual(pos.rec.broken,1)
    def test_terminal(self):
        d=market(m=1)
        candle(d,21,10000,12000,9800,11700)
        par=staged(d)
        hard=staged(d,'haircut')
        a,_=par.update(21,True)
        b,_=hard.update(21,True)
        self.assertAlmostEqual(a-b,par.rec.residual*.3)
        self.assertEqual(par.rec.terminal,35)
        with self.assertRaises(ValueError):Sale(discount=.5)
    def test_shifted_units(self):
        d=market(m=1)
        # Half adjusted price, twice adjusted volume. Same number of original shares.
        candle(d,21,10000,12000,9800,11700)
        d.tape[1:,1:5]/=2
        d.tape[1:,VOL]*=2
        pos=staged(d)
        pos.update(21,False)
        self.assertEqual(pos.rec.first,65)
        self.assertAlmostEqual(pos.value,35*11700)
    def test_ledgers(self):
        d=market()
        seq=signals(d)
        span=(20,109)
        sup=Supply(d)
        for s in seq.values():
            for m in (0,5):
                ref=book(d,s,span,m)
                v=tape(d,s,span,1.e8,m,RULES['free'],sup)
                equivalent(ref,v)
                np.testing.assert_allclose(fixed(d,s,ref,RULES['free'],sup),0.,atol=.01)
                thin=tape(d,s,span,1.e8,m,RULES['thin'],sup)
                self.assertLessEqual(thin.peak_slots,10)
                row=properties(list(zip(thin.trades,thin.records,strict=True)))
                self.assertGreater(row['seat'],0)
                self.assertGreater(row['terminal'],0)
                self.assertGreater(row['after20'],0)
                self.assertLess(len(thin.trades),len(v.trades))
    def test_group(self):
        d=market()
        seq=signals(d)
        with redirect_stdout(io.StringIO()):
            v=run(d,{'B':seq,'NU':seq},(20,109),Supply(d),dict(entry='B',minute=0,size=100,period='all',mature=0))
            changes0,w=changes()
            self.assertEqual(len(changes0),22)
            np.testing.assert_allclose(w.sum(1),0.)
            x=v.sample(20,10,10)
            np.testing.assert_allclose(x[:,-8:],0.,atol=1.e-8)
