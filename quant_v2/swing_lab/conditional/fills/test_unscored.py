import unittest
import numpy as np
from types import SimpleNamespace
from ..test_orders import candle,stub
from ..ledger import Order,original
from ...data import SEG,RAW
from ...rebuild.book import TESTS
from .missing import evaluate_all,groups,peers,moments,early,clusters,tomorrow
from .unscored import alternatives


class PointInTime(unittest.TestCase):
    def setUp(self):
        d=stub(45,40)
        d.sl=lambda t:slice(t*40,(t+1)*40)
        d.stops=np.full(d.n,.06)
        d.x[:,44]=np.log1p(1.e10)
        self.db=d
        self.top=[list(range(10))]+[[] for _ in range(d.days-1)]

    def test_all_cases(self):
        d=self.db
        candle(d,1,10000,12000,8900,9000,0)
        candle(d,1,9700,9810,8000,8900,1)
        candle(d,2,11000,11900,9900,10100,1)
        candle(d,1,10510,12000,8900,10110,2)
        candle(d,1,10500,12000,8900,10110,3)
        d.tape[d.lut[1,4],SEG]=3
        d.tape[d.lut[1,5],RAW]*=.5
        d.tape[d.lut[4,6],SEG]=0
        candle(d,20,7000,7000,7000,7000,7)
        candle(d,21,8000,9200,7300,8300,7)
        candle(d,10,7000,7000,7000,7000,8)
        candle(d,11,6500,7000,6400,6700,8)
        candle(d,12,8000,8500,7100,8100,8)
        for terms in ('strict','capped'):
            pool=original(d,self.top,classic=TESTS[terms])
            fill,gain,late=evaluate_all(d,0,pool.classic)
            self.assertTrue(late[7])
            self.assertFalse(fill[[2,4,5]].any())
            self.assertTrue(fill[3])
            for i in range(40):
                lot=Order(pool,i,i,1,0.,1).activate(d,1)
                self.assertEqual(lot is not None,fill[i])
                if lot is None:
                    self.assertEqual(gain[i],0.)
                    continue
                for t in range(1,d.days):
                    z=lot.update(t,t==d.days-1)
                    if z:break
                self.assertAlmostEqual(z.pnl,gain[i])

    def test_peers(self):
        d=self.db
        chosen=np.arange(10)
        other=np.arange(10,40)
        d.exchange_data[d.lut[0,3],1]=1
        values=list(peers(d,0,chosen,other))
        self.assertEqual(values[3][0],3)
        self.assertEqual(values[0][0],0)
        for _,p in values:
            self.assertEqual(len(p),30)
            self.assertFalse(np.isin(p,chosen).any())
        np.testing.assert_equal(groups(np.arange(10)),np.repeat(np.arange(5),2))

    def test_history(self):
        d=self.db
        s=original(d,self.top)
        m=SimpleNamespace(points=np.where(np.arange(d.n)>6,-1,0),regime=np.full(d.days,3))
        q=alternatives(s,m)
        self.assertEqual(q['lower'].queue[0],self.top[0])
        self.assertEqual(q['higher'].queue[0][:3],[7,8,9])
        self.assertEqual(q['discard'].queue[0],list(range(7)))
        self.assertEqual(q['noLow'].queue[0],[])
        self.assertEqual(s.queue[0],list(range(10)))

    def test_runs(self):
        t=np.array([1,1,2,22,30,51,73])
        self.assertEqual(clusters(t),{1:1,2:1,22:1,30:1,51:2,73:3})
        u=early(dict(t=t),t>0)
        np.testing.assert_array_equal(t[u],[1,1,51,73])
        z=np.repeat(np.arange(30),10)
        o=dict(t=z,stock=np.tile(np.arange(10),30),net=z+1,market=z,next10=z,peer=z,backoff=z*0,fill=z>=0)
        self.assertEqual(moments(o,z>=0,(0,100),True)['diff'],1.)
        self.assertEqual(tomorrow(self.db,o,z>=0)['cc'],0.)
