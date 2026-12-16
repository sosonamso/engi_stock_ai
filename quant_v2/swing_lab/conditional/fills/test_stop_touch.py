import io,json,unittest
from unittest.mock import patch
from contextlib import redirect_stdout
from types import SimpleNamespace
import numpy as np
from ..test_orders import stub,candle
from ..ledger import original
from .test_learn_outcomes import test_panel
from .learn_outcomes import sources,individual
from .stop_touch import Replay,templates,MODES,summaries,Hit,split
from . import fitstops as subject


class TouchTest(unittest.TestCase):
    def setUp(self):
        d=self.d=stub(60,7)
        d.stops=np.full(d.n,.06)
        d.x[:,44]=np.log1p(4e9)
        # A low well before a close back above the line. Next open lower.
        candle(d,1,10000,10800,8900,9700,0)
        candle(d,2,8850,10300,8600,9700,0)
        candle(d,3,11200,12200,10200,11800,0)
        # A stop at the close under both policies.
        candle(d,1,10000,10300,8100,8200,1)
        candle(d,2,7900,9700,7810,8800,1)
        # Full target and low on one bar. Opening does not settle it.
        candle(d,1,10000,12500,8100,8900,2)
        # Looser 7 percent stop does not fire.
        candle(d,1,10000,10500,9360,9900,3)
        # An untradeable day delays a sale.
        candle(d,1,10000,10400,8700,10050,4)
        candle(d,2,7000,7000,7000,7000,4)
        candle(d,3,7400,8300,7100,8000,4)
        # No alert on a final-day exit.
        candle(d,20,10000,10700,8100,9900,5)
        # Broken line after a low.
        candle(d,1,10000,11000,8700,9900,6)
        d.tape[d.lut[2,6],0]=2
        self.src=sources(d,np.arange(7))

    def replay(self,e='B'):
        return Replay(self.d,templates(self.src[e],e))

    def test_priority_and_day(self):
        r=self.replay()
        close,event,_=r.get('atrClose',0,26)
        low,alert,_=r.get('atrLow',0,26)
        self.assertEqual((event,close.reason,close.end),(alert,'target',3))
        self.assertEqual((alert.t,low.reason,low.end),(1,'stop',2))
        self.assertLess(low.pnl,-.115)
        self.assertGreater(close.pnl,.14)
        self.assertTrue(r.get('atrClose',2,26)[2])
        self.assertEqual(r.get('atrLow',2,26)[0].reason,'target')
        self.assertIsNone(r.get('fixedLow',3,26)[1])
        self.assertIsNotNone(r.get('atrLow',3,26)[1])
        self.assertIsNone(r.get('atrLow',1,26)[1])
        self.assertEqual(r.get('atrLow',1,26)[0].end,2)

    def test_late_first_low_not_seen(self):
        r=self.replay('touch')
        x,evt,_=r.get('atrLow',0,26)
        self.assertEqual(evt.age,2)
        self.assertEqual(x.end,3)
        self.assertIsNone(r.get('atrLow',3,26)[1])

    def test_lock_break_and_expiry(self):
        r=self.replay()
        self.assertEqual(r.get('atrLow',4,26)[0].end,3)
        self.assertTrue(r.get('atrLow',4,26)[1].back)
        self.assertEqual(r.get('atrLow',6,26)[0].reason,'break')
        self.assertIsNone(r.get('atrLow',5,26)[1])
        self.assertIsNone(r.get('atrLow',0,1)[1])
        for j in range(7):
            self.assertAlmostEqual(r.get('atrClose',j,26)[0].pnl,individual(self.d,self.src['B'],j)[1])

    def test_aggregate_only(self):
        e=[(Hit(i,1,1.,.84,False,-.003),
            SimpleNamespace(end=i+4,reason='target',pnl=.15),
            SimpleNamespace(end=i+1,reason='stop',pnl=-.03),1.e6)for i in range(1,24)]
        q={v['segment']:v for v in summaries(e,(0,80),100)}
        self.assertEqual(q['green'],dict(n=0,segment='green'))
        self.assertAlmostEqual(q['all']['diff'],-18.)
        self.assertAlmostEqual(q['all']['worse'],100.)
        self.assertAlmostEqual(q['all']['total'],-18.*23/100.)
        self.assertEqual(q['all']['freed'],3)
        a=dict(keys={1,2},old=150.,changed=200.,R=30.,collisions=1,hits=e)
        b=dict(keys={1,3},old=150.,changed=300.,R=35.,collisions=0,hits=e)
        p=split(a,b,1000.)
        self.assertEqual(p['both'],1)
        self.assertAlmostEqual(p['direct'],10.)
        self.assertAlmostEqual(p['placement'],5.)
        self.assertAlmostEqual(p['other'],.5)

    def test_end_to_end(self):
        db,top=test_panel(n=176)
        addon=original(db,[[]for _ in top],tag='rsi')
        with redirect_stdout(io.StringIO())as fp,patch.object(subject,'REPS',32):
            for g in ('regular','hard'):
                for e,x in subject.tables(subject.plan(db,top,g)).items():
                    subject.execute(db,e,x,g,addon,{'all':(60,db.days-1),'pre':(60,160)})
        events=[v.split(' ',2)for v in fp.getvalue().splitlines()]
        def rows(t):return [json.loads(v) for _,k,v in events if k==t]
        self.assertEqual(len(rows('rsExitCash')),64)
        self.assertEqual(len(rows('rsExitCI')),144)
        self.assertEqual(len(rows('rsExitJoin')),24)
        self.assertEqual(len(rows('rsExitHit')),192)
        for q in rows('rsExitJoin'):
            if 'direct'in q:self.assertAlmostEqual(sum(q[k]for k in ('direct','placement','other')),q['diff'],places=5)
        for q in rows('rsExitCI'):
            a,b=[next(v for v in rows('rsExitCash') if
                all(v[k]==q[k]for k in ('period','entry','case'))and v['mode']==m)
                for m in (q['mode'],q['control'])]
            field='dd'if q['metric']=='draw'else 'cagr'
            self.assertAlmostEqual(q['diff'],a[field]-b[field],places=5)
