from contextlib import redirect_stdout
from functools import partial
import io
import unittest
import numpy as np
from ..test_orders import candle
from ...data import VOL,L,O
from .test_nu_sells import market,signals,staged
from .nu_sells import tape,Supply,RULES,equivalent
from .nuextend import Profile,Extension,CLOCK,extended,compare,NAMES,matrix


def slot(d,mode='finish',n=120):
    v=staged(d,n=n)
    return Extension(v.lot,v.rule,v.supply,profile=CLOCK[mode])


class ExtensionTest(unittest.TestCase):
    def test_target_wait(self):
        d=market(m=1)
        candle(d,21,10000,12000,9800,11700)
        pos=slot(d,n=250)
        a,w=pos.update(21,False)
        self.assertIsNone(w)
        self.assertEqual(pos.left,185)
        self.assertFalse(pos.second)
        b,z=pos.update(22,False)
        self.assertEqual(z.end,22)
        self.assertAlmostEqual(a+b,z.proceeds)
        self.assertEqual(pos.second,1)
        self.assertEqual(pos.rec.first,65)
        self.assertEqual(pos.rec.duration,1)
    def test_after_close(self):
        d=market(m=1)
        candle(d,21,10000,10100,9000,9300)
        candle(d,22,8900,9800,8500,9200)
        for k,price in [('finish',9200),('low',8500),('early',8900)]:
            pos=slot(d,k)
            self.assertEqual(pos.update(21,False),(0.,None))
            b,z=pos.update(22,False)
            self.assertIsNotNone(z)
            self.assertEqual((pos.rec.first,pos.rec.duration),(120,0))
            self.assertAlmostEqual(b,pos.unit(22,.89)*65+pos.unit(22,price/10000)*55)
            self.assertAlmostEqual(pos.second_cash,pos.unit(22,price/10000)*55)
    def test_floor_locked(self):
        d=market(m=1)
        d.tape[1:,VOL]=1000
        candle(d,21,10000,10100,9000,9200)
        pos=slot(d,n=4)
        pos.update(21,False)
        v,z=pos.update(22,False)
        self.assertEqual(pos.first_zero,1)
        self.assertTrue(pos.thin)
        self.assertIsNotNone(z)
        self.assertEqual(pos.rec.days,1)
        self.assertGreater(v,0)
    def test_daily_volume_bound(self):
        d=market(m=1)
        candle(d,21,10000,10100,9000,9200)
        d.tape[d.lut[22,0],VOL]=2000
        pos=slot(d)
        pos.update(21,False)
        pos.update(22,False)
        self.assertEqual(pos.left,20)
        pos=slot(d)
        pos.update(21,False)
        z,v=pos.update(22,True)
        self.assertEqual(pos.rec.terminal,55)
        self.assertEqual(pos.second_cash,0)
        self.assertIsNotNone(v)
    def test_bounds_and_pin(self):
        with self.assertRaises(ValueError):Profile(window=30)
        d=market(m=1)
        candle(d,21,10000,12000,9800,11700)
        candle(d,22,8100,8100,8100,8100)
        pos=slot(d,n=351)
        pos.update(21,False)
        self.assertEqual(pos.update(22,False),(0.,None))
        self.assertFalse(pos.second)
        self.assertIsNotNone(pos.update(23,False)[1])
    def test_replay(self):
        d=market()
        spec=signals(d)
        span=(20,109)
        sup=Supply(d)
        for e,s in spec.items():
            for k in ('flat','free'):
                x=extended(d,s,span,100,0,k,sup)
                equivalent(tape(d,s,span,1.e8,0,RULES[k],sup),x)
        with redirect_stdout(io.StringIO()):
            f=compare(d,{k:spec for k in NAMES},sup,span,dict(period='all',entry='B',size=100,minute=0))
            x=f.sample(20,20,33)
            names,w=matrix()
            self.assertEqual(len(names),41)
            np.testing.assert_allclose(w.sum(1),0.)
            np.testing.assert_allclose(x[:,:21],0.,atol=1.e-6)
