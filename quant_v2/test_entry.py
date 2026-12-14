"""Synthetic orders. No access to stored market data or secrets."""
import unittest
import numpy as np
from entry_study import Study, BASE, prices, choose, matched

class EntryTests(unittest.TestCase):
    def setUp(self):
        d=np.arange('2018-12-01','2026-12-12',dtype='datetime64[D]')
        self.dates=[str(x).replace('-','') for x in d[np.is_busday(d)]]
        n=len(self.dates)
        self.b=np.tile([1,100,100,102,98,100],(n,11,1)).astype(float)
        self.orders=np.full((n,10),-1,dtype=np.int32)
        self.atr=np.full((n,11),.03)
        self.cap=np.ones(n)
        self.t=self.dates.index('20240110')
        self.orders[self.t,0]=0

    def study(self):
        return Study(self.b,self.dates,self.orders,self.atr,self.cap)

    def test_replay(self):
        self.orders[:]=np.arange(10)
        self.orders[self.t:,2]=10
        self.b[self.t+1,0,0]=3
        self.b[self.t+2,3,3]=116
        self.b[self.t,1,2:5]=[92,101,91]
        self.study().check('full')

    def test_cap_and_gap_down(self):
        b=self.b[self.t+1,0]
        b[1]=102
        s=self.study()
        self.assertEqual(s.run('Og2','eval')[0]['atopen'],1)
        self.assertEqual(s.run('Og1','eval')[0]['failed'],1)
        b[1]=98
        self.assertEqual(self.study().run('L1g0','eval')[0]['atopen'],1)

    def test_breakout(self):
        self.b[self.t-5,0,3]=110
        self.b[self.t+1,0,3]=103
        self.b[self.t+2,0,3]=118
        s=self.study()
        self.assertAlmostEqual(prices('H5g0',s.data)[self.t,0],102.102)
        self.assertEqual(s.run('H1g0','eval')[0]['intraday'],1)
        self.assertEqual(s.run('H20g0','eval')[0]['trades'],0)
        self.b[self.t-2,0,0]=17
        self.assertEqual(self.study().run('H5g0','eval')[0]['trades'],0)

    def test_limit_high_order(self):
        self.b[self.t+1,0,3]=114
        s=self.study()
        a=s.run('L2g1','eval')[0]
        self.assertEqual((a['targets'],a['ambiguous'],a['life']),(0,1,20))
        self.assertEqual(s.run('L2g1','eval',permissive=True)[0]['targets'],1)
        self.assertEqual(s.run('L2g1','eval',through=.002)[0]['failed'],1)
        self.assertEqual(s.run('A05g1','eval')[0]['intraday'],1)
        self.assertEqual(s.run('A10g1','eval')[0]['failed'],1)

    def test_stop_at_next_open(self):
        self.b[self.t+1,0,2:5]=[92,102,82]
        self.b[self.t+2,0,1:5]=[85,101,102,82]
        a=self.study().run('L2g2','eval')[0]
        self.assertEqual((a['early'],a['life']),(1,2))
        self.assertLess(a['avg'],-.13)

    def test_exhausted_slots(self):
        self.orders[self.t-1,:9]=np.arange(1,10)
        self.orders[self.t,1]=10
        self.b[self.t+1,0,4]=99
        s=self.study()
        a=s.run('L2g1','eval')[0]
        self.assertEqual((a['offers'],a['failed'],a['trades']),(10,1,9))
        c=s.run(BASE,'eval')[2]
        self.assertEqual(matched(c,prices('L2g1',s.data))[:3],[1,0,1])

    def test_choice(self):
        a={'x':dict(cagr=.3,dd=-.22),'y':dict(cagr=.1,dd=-.20)}
        self.assertEqual(choose(a,list(a)),('y',1))
        a['y']['dd']=-.25
        self.assertEqual(choose(a,list(a)),('x',0))

if __name__=='__main__':unittest.main()
