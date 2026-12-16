import unittest
from dataclasses import replace
import numpy as np
from ..ledger import simulate
from ..test_orders import candle
from .test_execution import trial
from .execution import plan,rise,source
from . import fast
from .liquidity import route,group_draw,adjust,combine,permute,capacity


class Switch(unittest.TestCase):
    def test_threshold(self):
        db,top=trial()
        a=plan(db,top,'regular')
        flag=route(a,100)
        np.testing.assert_array_equal(flag,a.weights==.05)
        self.assertFalse(route(a,100,True).any())
        self.assertTrue(route(a,30).all())
        with self.assertRaises(ValueError):route(a,0)

    def test_group(self):
        x=np.repeat(np.arange(150),10)
        m=np.tile([True,True]+[False]*8,150)
        g=group_draw(x,np.ones(len(x))*.01,np.where(m,-.01,.05),m,10,129)
        self.assertEqual(g['liquid']['n'],200)
        self.assertAlmostEqual(g['interaction'],6.)
        self.assertAlmostEqual(g['vsBase'],3.2)
        self.assertAlmostEqual(g['vsWait'],.4)
        np.testing.assert_allclose(g['ci'],[6.,6.])

    def test_shuffles(self):
        rng=np.random.default_rng(9)
        x=rng.random(120)<.4
        y=np.arange(12)//4
        w=np.tile([.05,.05]+[.1]*8,12)
        for style in ('risk','rank','day'):
            a=permute(x,w,y,rng,style).reshape(12,10)
            self.assertEqual(a.sum(),x.sum())
            if style=='rank':
                np.testing.assert_array_equal(a.reshape(3,4,10).sum(1),x.reshape(3,4,10).sum(1))
            else:np.testing.assert_array_equal(a.sum(1),x.reshape(12,10).sum(1))
            if style=='risk':
                np.testing.assert_array_equal(a[:,:2].sum(1),x.reshape(12,10)[:,:2].sum(1))

    def test_match(self):
        db,top=trial()
        candle(db,1,10000,10300,9900,10200)
        a=plan(db,top,'regular')
        s=source(a,rise(a))
        v=np.array([True,False,True])
        u=replace(s,auction=np.ones(3,bool))
        arm=replace(s,tag='rsi',queue=[[] for _ in top])
        books=[fast.prepare(db,r,arm,45,0) for r in (u,s)]
        z=combine(*books,v)
        for what,ratio in [('base',.005),('both',capacity(5))]:
            path=fast.play(adjust(z,v,what),0)
            ledger=simulate(db,[replace(s,auction=v),arm],(0,45),participation=ratio)
            np.testing.assert_allclose(path['nav'],ledger.nav,atol=.0001)
        for k in ('early','late'):
            q=adjust(z,v,k)[0][2]
            for i in range(3):
                self.assertAlmostEqual(q[i].liquidity,1.e10*(.005 if v[i]==(k=='early') else capacity(5)),places=4)
