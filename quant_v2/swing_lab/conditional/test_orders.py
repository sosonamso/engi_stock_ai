import unittest
from types import SimpleNamespace
from dataclasses import replace
from datetime import date,timedelta
import numpy as np
from .orders import Bid,execute,snap,ticks
from .outcome import play,SLOW,Exit,STOP,TIME,HIT,BREAK,RECOVER
from .statistics import pair,stats,weights


def stub(n=42,m=1):
    day=date(2024,1,2)
    dates=[(day+timedelta(days=k)).strftime('%Y%m%d') for k in range(n)]
    x=np.zeros((n*m,50))
    x[:,32]=.03
    lut=np.arange(1,n*m+1).reshape(n,m)
    tape=np.tile([1,10000.,10000.,10200.,9900.,10000.,100000.],(n*m+1,1))
    tape[0]=0
    q=np.zeros((n*m+1,2),dtype='i8');q[1:,0]=3000000000
    return SimpleNamespace(n=n*m,days=n,x=x,dates=dates,lut=lut,tape=tape,
                           t=np.repeat(np.arange(n),m),sid=np.tile(np.arange(m),n),
                           tax=np.full(n,.002),exchange_data=q)


def candle(db,t,o,h,l,c,s=0):
    db.tape[db.lut[t,s],1:6]=[o,c,h,l,o]


class OrderTest(unittest.TestCase):
    def setUp(self):
        self.db=stub()
        self.z=np.array([0])
        self.p=np.array([10100.])
    def order(self,**kw):
        return execute(self.db,self.z,Bid(**kw),self.p)
    def test_ladder(self):
        raw=[1999,2000,4995,5000,19990,20000,49950,199900,200000,499500,500000]
        n=snap(raw,1,True,'above')
        np.testing.assert_equal(n,[2000,2005,5000,5010,20000,20050,50000,200000,200500,500000,501000])
        np.testing.assert_equal(ticks([1500,10000,150000,500000],0,False),[5,50,500,1000])
        np.testing.assert_equal(ticks([1500,10000,150000,500000],1,False),[5,50,100,100])
    def test_nominal(self):
        x=self.order()
        self.assertEqual(x.price[0],10110)
        self.assertEqual(x.cap[0],10260)
        self.assertEqual(x.raw[0],10130)
        self.assertTrue(x.late[0])
        self.assertEqual(x.day[0],1)
        self.assertGreaterEqual(x.reserve[0],x.raw[0]*(1.00015))
    def test_cap(self):
        self.p[0]=10500
        self.assertEqual(self.order().cancel[0],'cap')
    def test_no_touch(self):
        candle(self.db,1,10000,10100,9990,10000)
        self.assertEqual(self.order().cancel[0],'expire')
        self.assertEqual(self.order(wait=5).day[0],2)
        candle(self.db,1,10000,10110,9990,10000)
        self.assertEqual(self.order().cancel[0],'touch')
    def test_split(self):
        self.db.tape[2,5]/=2
        self.assertEqual(self.order().cancel[0],'adjust')
    def test_gaps(self):
        candle(self.db,1,10600,12300,10000,10180)
        self.assertEqual(self.order().cancel[0],'gap')
        x=self.order(gap='rest')
        self.assertEqual(x.raw[0],x.cap[0])
        self.assertTrue(x.rested[0])
        self.assertEqual(play(self.db,x).reason[0],TIME)
        x=self.order(gap='market')
        self.assertGreater(x.raw[0],10600.)
    def test_lock(self):
        candle(self.db,1,10200,10200,10200,10200)
        self.assertEqual(self.order().cancel[0],'locked')
    def test_path(self):
        candle(self.db,1,9500,12000,9300,11000)
        x=self.order()
        res=play(self.db,x)
        self.assertTrue(res.unknown[0] and res.tie[0])
        self.assertEqual(res.reason[0],STOP)
        self.assertLess(res.net[0],-.07)
        self.assertEqual(play(self.db,x,replace(SLOW,path='lowFirst')).reason[0],HIT)
    def test_cutoff(self):
        candle(self.db,1,10000,10500,9990,10200)
        x=self.order(kind='plus2')
        self.db.tape[2:,6]=1e11
        self.db.tape[2,2]=10450
        q=self.order(kind='plus2')
        for a in ('price','cap','raw','reserve','day'):np.testing.assert_equal(getattr(x,a),getattr(q,a))
    def test_broken(self):
        x=self.order()
        self.db.tape[4,0]=2.
        r=play(self.db,x)
        self.assertEqual(r.reason[0],BREAK)
        self.assertLess(r.net[0],-.3)
    def test_recovery(self):
        db=self.db
        candle(db,12,10000,10200,9950,10150)
        candle(db,13,10600,10800,10300,10500)
        z=execute(db,[11],Bid('open',slip=0))
        e=Exit(hold=10,gain=10,risk=1,flat=.004,recovery='ma5',tick=False)
        v=play(db,z,e)
        self.assertEqual(v.end[0],13)
        self.assertEqual(v.reason[0],RECOVER)
        self.assertAlmostEqual(v.net[0],.056)
    def test_partial(self):
        x=execute(self.db,[40],Bid('open'))
        self.assertEqual(play(self.db,x).reason[0],0)
    def test_weighted(self):
        n=140
        z=np.column_stack((np.zeros(n),np.ones(n)*.1))
        stats0=pair((0,n-1),np.arange(n),z,np.ones_like(z),z>0,['a','b'],'a')
        self.assertAlmostEqual(stats0['b']['delta'],10.)
        for k in (20,60):
            np.testing.assert_equal(weights(n,k).sum(1),np.full(3000,n))
            np.testing.assert_allclose(stats0['b']['d'+str(k)]['joint'],[10,10],atol=1.e-9)

    def test_planned_risk(self):
        from .geometry import structural
        x=execute(self.db,[8],Bid('plus1'))
        a,c=structural(self.db,x)
        candle(self.db,9,10220,10360,9400,9700)
        y=execute(self.db,[8],Bid('plus1'))
        b,s=structural(self.db,y)
        self.assertGreater(b[0],a[0])
        self.assertEqual(c[0],s[0])
        self.assertLessEqual(s[0]*b[0],.0040000001)
        self.assertTrue(play(self.db,x,Exit(hold=10),a,a*2).net[0]<0)
