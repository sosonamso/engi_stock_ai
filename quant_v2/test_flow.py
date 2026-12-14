"""Offline checks of cash timing, ranks and released capacity."""
import unittest
import numpy as np
from flow_study import Study

class FlowTests(unittest.TestCase):
    def setUp(self):
        d=np.arange('2018-12-01','2026-12-12',dtype='datetime64[D]')
        self.dates=[str(x).replace('-','') for x in d[np.is_busday(d)]]
        n=len(self.dates);m=22
        self.b=np.tile([1,100,100,102,98,100],(n,m,1)).astype(float)
        self.orders=np.full((n,10),-1,dtype=np.int32)
        self.atr=np.full((n,m),.03)
        self.cap=np.ones(n);self.rank=np.zeros((n,m),dtype='int32')
        self.t=self.dates.index('20240110')
        self.orders[self.t]=np.arange(10)

    def study(self):return Study(self.b,self.dates,self.orders,self.atr,self.cap,self.rank)

    def switching(self):
        t=self.t
        self.orders[t+3]=np.arange(10,20)
        self.orders[t+4]=[1,2,3,4,5,6,7,8,9,20]
        self.rank[t+2:t+4,:2]=[190,200]

    def test_replay(self):
        self.b[self.t+1,0,1:5]=[100,120,131,98]
        self.study().replay()

    def test_sell_one_then_buy_on_new_ranks(self):
        self.switching()
        a,_,tr,_=self.study().run('R3-100-2',audit=True)
        swap=tr[tr[:,5]==7][0]
        self.assertEqual((a['rotations'],a['filled'],a['trades']),(1,1,11))
        self.assertEqual((swap[1],swap[4]),(1,self.t+4))
        self.assertEqual(tr[tr[:,0]==self.t+5,1].tolist(),[20])

    def test_rank_and_breadth(self):
        self.switching()
        self.rank[self.t+2]=0
        s=self.study()
        self.assertEqual(s.run('R3-100-2')[0]['rotations'],0)
        self.assertEqual(s.run('R5-100-1')[0]['rotations'],0)
        self.assertEqual(s.run('R3-300-1')[0]['rotations'],0)
        self.cap[self.t+3]=0
        self.assertEqual(s.run('R3-100-1')[0]['rotations'],0)

    def test_no_sale_with_free_capacity_or_pending_stop(self):
        self.switching()
        self.orders[self.t,3]=-1
        self.assertEqual(self.study().run('R3-100-2')[0]['rotations'],0)
        self.orders[self.t,3]=3
        self.b[self.t+3,3,2:5]=[92,101,90]
        self.assertEqual(self.study().run('R3-100-2')[0]['rotations'],0)

    def test_market_turn_after_nomination(self):
        self.switching()
        self.cap[self.t+4]=0
        a=self.study().run('R3-100-1',audit=True)[0]
        self.assertEqual((a['rotations'],a['filled']),(1,0))

    def stage(self,n=2):
        t=self.t
        self.b[t+1:t+5,:n,2:5]=[115,116,98]
        self.orders[t+1]=np.arange(10,20)

    def test_reinvest_released_cash(self):
        self.stage()
        s=self.study()
        self.assertEqual(s.run('E')[0]['trades'],10)
        a,curve,tr,f=s.run('E2-5-3',audit=True)
        self.assertEqual((a['extra'],a['maxnames'],a['trades']),(2,12,12))
        self.assertTrue(np.all(tr[tr[:,11]>0,0]==self.t+2))
        self.assertTrue(np.all(f[:,6]>=0))
        self.assertLessEqual(a['exbuy'],a['partial']+1000)
        self.assertAlmostEqual(a['turnover'],min(a['buy'],a['sell'])/curve.mean()*s.ref.windows['eval'][2])
        self.assertEqual(s.run('E1-5-0')[0]['extra'],1)

    def test_minimum_and_market_gate(self):
        self.stage(1)
        s=self.study()
        self.assertEqual(s.run('G2-5-3')[0]['extra'],0)
        self.assertEqual(s.run('G2-5-0')[0]['extra'],1)
        self.cap[self.t+1]=0
        self.assertEqual(s.run('E2-5-0')[0]['extra'],0)

    def test_restricted_proceeds_and_expiry(self):
        self.stage(2)
        s=self.study()
        a=s.run('G2-10-0',limited=True,audit=True)[0]
        self.assertGreater(a['extra'],0)
        self.assertLessEqual(a['exbuy'],a['partial'])
        # With cash already available, a fresh core buy can use it. Only
        # partial-sale proceeds can underwrite the eleventh name.
        self.orders[self.t,9]=-1
        s=self.study()
        a=s.run('G2-10-0',limited=True,audit=True)[0]
        self.assertLessEqual(a['exbuy'],a['partial'])
        self.assertEqual(s.run('B',limited=True)[0]['ret'],s.run('B')[0]['ret'])

    def test_no_double_ownership(self):
        self.stage(1)
        self.orders[self.t+1]=np.arange(10)
        self.assertEqual(self.study().run('E1-5-0')[0]['extra'],0)

    def test_no_borrow_and_no_gaps_above_cap(self):
        self.stage()
        self.b[self.t+2,10,1:5]=[129,131,132,128]
        a,_,tr,f=self.study().run('F2-10-0',audit=True)
        self.assertNotIn(10,tr[:,1])
        self.assertLessEqual(a['exbuy'],a['partial']+1000)
        self.assertTrue(np.all(f[:,6]>=0))

if __name__=='__main__':unittest.main()
