"""Synthetic orders. No access to stored market data or secrets."""
import unittest
import numpy as np
from trail_study import Study, BASE, KEYS

class TrailTests(unittest.TestCase):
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

    def net(self,ratio):
        return ratio*(1-.0005)*(1-.00015-.0018)/((1+.0005)*(1+.00015))-1

    def test_high_then_close_following_open_and_integer(self):
        t=self.t+1
        self.b[t,0]=[1,100,107,120,96,3_000_000]
        self.b[t+1,0]=[1,86,108,150,85,86]
        s=self.study()
        a,_,tr=s.run('15p50t10')
        self.assertEqual((a['sales'],a['trails'],a['life'],tr[0,2]),(2,1,2,3))
        self.assertAlmostEqual(a['avg'],self.net((115+2*86)/300))
        self.assertEqual(s.run('15p50t10',close=True)[0]['life'],4)
        s.audit(tr,'15p50t10','eval')

    def test_first_and_second_at_gap(self):
        t=self.t+1
        self.b[t,0,5]=1_600_000
        self.b[t+1,0]=[1,134,118,135,117,134]
        self.b[t+2,0]=[1,112,111,113,110,112]
        a,_,tr=self.study().run('thirdst10')
        self.assertEqual((a['hit'],a['again'],a['partial'],a['trails'],a['sales']),(1,1,1,1,3))
        self.assertEqual(tr[0,2],6)
        self.assertAlmostEqual(a['avg'],self.net((2*1.34+1.12)/3))

    def test_pending_before_more_profit(self):
        t=self.t+1
        self.b[t,0,1:5]=[100,104,120,99]
        self.b[t+1,0,1:5]=[131,130,140,125]
        a=self.study().run('halvest10')[0]
        self.assertEqual((a['trails'],a['again'],a['sales']),(1,0,2))

    def test_no_stop_from_low_and_no_lowering(self):
        t=self.t+1
        self.b[t,0,1:5]=[100,128,130,83]
        self.b[t+1,0,1:5]=[121,116,123,112]
        self.assertEqual(self.study().run('15p50t10')[0]['life'],3)

    def test_pre_trigger_and_winner_extension(self):
        self.assertEqual(self.study().run('30p50t10',days=60)[0]['life'],20)
        self.b[self.t+20:self.t+43,0,1:5]=[119,119,120,118]
        s=self.study()
        a=s.run('15p50t10')[0]
        self.assertEqual((a['sales'],a['life'],a['trails']),(2,20,0))
        self.assertEqual(s.run('15p50t10',days=40)[0]['life'],40)
        self.assertEqual(s.run('30p50t10',days=40)[0]['life'],20)

    def test_no_repurchase_before_fully_sold(self):
        self.orders[self.t+1,0]=0
        self.b[self.t+1,0,1:5]=[100,117,118,99]
        s=self.study()
        self.assertEqual(s.run('15p50t12')[0]['trades'],1)
        self.assertEqual(s.run(BASE)[0]['trades'],2)

    def test_discontinuity_only_haircuts_the_runner(self):
        self.b[self.t+1,0]=[1,100,116,117,98,2_000_000]
        self.b[self.t+2,0,0]=3
        s=self.study()
        a,_,tr=s.run('15p50t8',cut=1.)
        self.assertEqual((a['unknown'],a['partial'],a['sales']),(1,1,2))
        self.assertAlmostEqual(a['avg'],self.net(1.15*.5))

    def test_future_path_does_not_count_exit_day_high(self):
        t=self.t+1
        self.b[t,0,3]=140
        s=self.study()
        path=s.after(s.check('eval'),'eval')['5']
        self.assertEqual((path[1],path[11]),(1,0))
        self.assertAlmostEqual(path[4],102/115-1)
        self.b[t+3,0,0]=8
        path=s.after(s.check('eval'),'eval')['5']
        self.assertEqual((path[1],path[3]),(0,1))

    def test_every_plan_independent(self):
        self.b[self.t+1,0,1:5]=[100,119,122,98]
        self.b[self.t+2,0,1:5]=[121,129,141,118]
        s=self.study()
        for k in KEYS:
            a,_,tr=s.run(k)
            s.audit(tr,k,'eval')
            self.assertAlmostEqual(a['avg']*tr[0,2]*100*1.0005*1.00015/1e8,a['ret'],places=9)

if __name__=='__main__':unittest.main()
