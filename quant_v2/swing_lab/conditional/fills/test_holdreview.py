import unittest
from contextlib import redirect_stdout
import io
import numpy as np
from dataclasses import replace
import swing_scores as source
from ...data import SEG
from ..ledger import simulate
from ..test_orders import candle,stub
from .test_execution import trial
from .execution import plan
from .hold_points import historical,calibrate,lookup,Monitor
from .hold_trials import Paths,tables,decide,selected,held_ids,attribute


class Cohort(unittest.TestCase):
    def test_matched(self):
        db=stub(50,9)
        candle(db,1,10000,11500,9900,10200,1)
        candle(db,2,10000,10100,8000,9000,2)
        candle(db,3,9000,9200,8000,8500,2)
        candle(db,1,13000,14000,12500,13900,3)
        candle(db,1,10000,10000,7000,7500,4)
        candle(db,2,11500,11500,10000,10500,4)
        candle(db,20,6600,6600,6600,6600,5)
        db.tape[db.lut[5,6],SEG]=2
        db.tape[db.lut[1,7],SEG]=2
        # Use the same date schedule in this artificial fixture.
        db.tax[:]=source.tax(db.dates[0])
        db.sl=lambda t:slice(9*t,9*(t+1))
        ts=[(db.dates[i],{j:tuple(db.tape[db.lut[i,j]]) for j in range(9)},list(range(9)),
             db.x[db.sl(i)],None) for i in range(21)]
        baseline=source.realized(ts)
        got=historical(db,0)
        np.testing.assert_array_equal(got,baseline)
        self.assertTrue(np.isnan(got[[3,5,6,7]]).all())
        with self.assertRaises(ValueError):historical(db,30)

    def test_annual(self):
        rng=np.random.default_rng(1731)
        rows=[]
        for t in range(270):
            observed=rng.normal(0,.1,250)
            observed[::40]=np.nan
            a,b=['2023%04d'%j for j in (t,t+20)]
            rows.append((a,b,t%6,rng.normal(0,1,250),observed))
        cutoff='20240000'
        rows.append(('20231200',cutoff,3,np.full(500,90.),np.ones(500)))
        with redirect_stdout(io.StringIO()):old=source.build(rows,cutoff)
        new,x=calibrate(rows,cutoff)
        self.assertEqual(old['edges'],new['edges'])
        self.assertEqual(old['stats'],new['stats'])
        self.assertGreater(x['valid'],10)
        self.assertEqual(x['sessions'],270)
        rows[-1][-1][:]=-100
        self.assertEqual(new,calibrate(rows,cutoff)[0])

    def test_score_zero_and_gap(self):
        a,b=lookup({'stats':{'2-4':[0,-6.33]}})
        self.assertTrue(b[2,4])
        self.assertEqual(a[2,4],0)
        self.assertEqual(a[2,3],-1)


class Alert(unittest.TestCase):
    def setUp(self):
        d,top=trial()
        d.year=np.full(d.days,2024)
        d.breadth=np.full((d.days,2),.7)
        d.allowed=np.ones(d.days,bool)
        self.db=d
        self.top=top
        self.mon=Monitor(np.arange(len(d.tape))-1,np.ones(d.n),np.ones(d.n),np.full(d.days,3),np.full(d.n,70),np.zeros(d.n,bool))

    def daily(self,t,v):
        j=t*3
        self.mon.points[j::3]=v
        self.mon.bucket[j::3]+=1

    def compare(self,mode='B',end=23):
        a=plan(self.db,self.top,'regular')
        s=tables(a)[mode]
        paths=Paths(self.db,s,self.mon,0)
        span=(0,end)
        def run(k):return simulate(self.db,[paths.order(k)],span)
        return paths,run('standard'),run('drop')

    def test_alert_on_entry_day(self):
        self.daily(1,60)
        candle(self.db,2,10900,11000,9900,10200)
        for mode in ('B','touch'):
            p,x,y=self.compare(mode)
            e=p.answers['drop',0]
            self.assertEqual(e.diff,-10)
            self.assertEqual(e.cause,'bucket')
            self.assertEqual(e.age,1)
            self.assertTrue(e.loss)
            self.assertEqual(y.trades[0].reason,'review')
            self.assertEqual(y.trades[0].end,2)
            self.assertGreater(y.trades[0].pnl,.06)
            self.assertEqual(x.trades[0].end,20)
            deals=selected(p,p.maturity((0,23),held_ids(self.db,x)),'drop',23)
            self.assertEqual(len(deals),1)
            self.assertAlmostEqual(deals[0][-1].pnl,y.trades[0].pnl)
            r=attribute(p,x,y,'drop')
            self.assertEqual(r['events'],1)
            self.assertAlmostEqual(r['oldDirect'],r['delta'])
            self.assertEqual(r['saved'],18)
            self.assertEqual(r['same'],3)

    def test_lost_upside(self):
        self.daily(1,40)
        candle(self.db,2,9900,11900,9750,10300)
        p,x,y=self.compare()
        self.assertEqual(x.trades[0].reason,'target')
        self.assertLess(y.trades[0].pnl,0)
        self.assertLess(attribute(p,x,y,'drop')['delta'],0)

    def test_target_before_alert(self):
        self.daily(1,35)
        candle(self.db,1,9990,11800,9400,10110)
        p,x,y=self.compare()
        self.assertNotIn(('drop',0),p.answers)
        self.assertEqual(y.trades[0].reason,'target')
        p,x,y=self.compare(mode='touch')
        self.assertEqual(y.trades[0].reason,'review')

    def test_proximity_and_stop(self):
        self.daily(1,60)
        candle(self.db,1,10000,10500,9400,9520)
        p,x,y=self.compare()
        self.assertNotIn(('drop',0),p.answers)
        self.assertIn(('near',0),p.answers)
        self.assertIn(('ignoreNear',0),p.answers)
        candle(self.db,1,10000,10500,9300,9400)
        p,x,y=self.compare()
        self.assertNotIn(('near',0),p.answers)
        self.assertEqual(y.trades[0].reason,'stop')

    def test_censoring(self):
        self.daily(1,9)
        p,x,y=self.compare(end=1)
        np.testing.assert_equal(x.nav,y.nav)
        self.assertEqual(attribute(p,x,y,'drop')['events'],0)
        self.assertFalse(p.maturity((0,19)))
        self.assertEqual(len(p.maturity((0,20))),3)

    def test_market_cause_and_missing(self):
        self.daily(1,-1)
        self.daily(2,40)
        p,_,_=self.compare()
        self.assertNotIn(('drop',0),p.answers)
        self.assertIn(('gap',0),p.answers)
        self.assertIn(('sparse',0),p.answers)
        self.mon.index[self.db.lut[1,0]]=-1
        p,_,_=self.compare()
        self.assertIn(('outside',0),p.answers)
        self.assertNotIn(('sparse',0),p.answers)
        self.mon.index[self.db.lut[1,0]]=3
        self.mon.points[3]=25
        self.mon.bucket[:]=1
        self.mon.regime[1]=2
        p,_,_=self.compare()
        self.assertEqual(p.answers['drop',0].cause,'market')
        self.db.year[0]=2023
        p,_,_=self.compare()
        self.assertEqual(p.answers['drop',0].cause,'annual')

    def test_locked_or_missing_open(self):
        self.daily(1,59)
        candle(self.db,2,7000,7000,7000,7000)
        p,x,y=self.compare()
        self.assertEqual(next(v for v in y.trades if v.ix==0).end,3)
        rec=attribute(p,x,y,'drop')
        self.assertEqual(rec['events'],1)
        self.db.lut[2,0]=0
        p,x,y=self.compare()
        self.assertEqual(next(v for v in y.trades if v.ix==0).reason,'break')
        self.assertEqual(attribute(p,x,y,'drop')['earlier'],0)

    def test_new_seat_available_after_sale(self):
        self.daily(1,50)
        self.top[1]=[3]
        self.top[2]=[6]
        p,x,y=self.compare()
        self.assertEqual({v.ix for v in y.trades},{0,1,2,6})
        self.assertEqual({v.ix for v in x.trades},{0,1,2})
        self.assertEqual(next(v for v in y.trades if v.ix==6).day,3)
        r=attribute(p,x,y,'drop')
        self.assertEqual(r['same'],3)
        self.assertAlmostEqual(r['order']+r['path']+r['recovery'],r['delta'])

    def test_no_lookahead(self):
        self.daily(2,55)
        q=self.compare()[0].answers['drop',0]
        candle(self.db,3,7200,7400,7100,7300)
        self.daily(3,11)
        r=self.compare()[0].answers['drop',0]
        self.assertEqual(q,r)
        self.assertTrue(decide(q)['drop'])
        self.assertFalse(decide(replace(q,diff=-9))['drop'])
