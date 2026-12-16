import io,json,unittest
from contextlib import redirect_stdout
from unittest.mock import patch
import numpy as np
from ..test_orders import stub,candle
from ..ledger import original
from .execution import plan
from .hold_trials import tables
from .stop_touch import templates,Replay
from .reserve import MODES,Control,dissect
from .test_learn_outcomes import test_panel
from . import refill as subject


class RefillTest(unittest.TestCase):
    def setUp(self):
        d=self.db=stub(50,12)
        d.x[:,44]=np.log1p(4e9)
        d.stops=np.full(d.n,.06)
        d.allowed=np.ones(d.days,bool)
        for k in range(10):
            candle(d,1,10000,10900,9250,9700,k)
            candle(d,2,9900,10350,9700,9950,k)
            candle(d,5,11300,12200,10850,11800,k)
        self.top=[list(range(t*12,t*12+10))for t in range(d.days)]

    def run_books(self,n=32):
        arms=templates(tables(plan(self.db,self.top,'regular'))['B'],'B')
        self.arms=arms
        self.states={k:Control(self.db,arms,'atrClose','atrLow',k)for k in MODES}
        return {k:v.run((0,n),0,[])for k,v in self.states.items()}

    def test_reservation(self):
        b=self.run_books()
        for mode,r in b.items():
            expected=5 if mode=='close'else 2
            first=[q for q in r.trades if q.day==1]
            self.assertEqual(len(first),10)
            self.assertEqual({q.end for q in first},{expected})
            other=min(q.day for q in r.trades if q.day>1)
            self.assertEqual(other,dict(close=6,low=3,shadow=6,one=4,pause=4,same=6)[mode])
            self.assertAlmostEqual(r.exposure[3],b['low'].exposure[3] if mode=='low' else
                b['close'].exposure[3] if mode=='close' else 0.)
            self.assertAlmostEqual(r.nav[-1]-r.nav[0],sum(q.proceeds-q.cost for q in r.trades),places=5)
        for k in ['pause','same','one','shadow']:self.assertAlmostEqual(b[k].nav[3],b[k].nav[4])
        self.assertEqual(b['one'].held,10)
        self.assertEqual(b['shadow'].held,30)
        self.assertGreater(b['shadow'].idle,b['one'].idle)
        self.assertTrue(np.allclose(b['one'].nav,b['pause'].nav))

    def test_reserve_is_not_a_holding(self):
        x=self.run_books(3)
        for k in ('shadow','one','pause','same'):
            self.assertAlmostEqual(x[k].exposure[3],0.)
            self.assertAlmostEqual(x[k].nav[-1],x[k].nav[-2])
        self.assertEqual(x['shadow'].held,10)
        self.assertAlmostEqual(x['shadow'].nav[-1],sum(q.proceeds for q in x['shadow'].trades)
            +1.e8-sum(q.cost for q in x['shadow'].trades),places=5)

    def test_different_stock_and_replay(self):
        self.top[2][0]=2*12+10
        b=self.run_books()
        self.assertEqual([q.ix for q in b['same'].trades if q.day==3],[2*12+10])
        for k in ('one','pause','shadow'):self.assertFalse(any(q.day==3 for q in b[k].trades))
        rows={v['part']:v for v in dissect(self.db,Replay(self.db,self.arms),
              b['close'],b['low'],'atrClose','atrLow')}
        self.assertEqual(rows['next']['n'],1)
        self.assertEqual(rows['again']['n'],9)
        self.assertEqual(rows['all']['earlier'],10)
        self.assertAlmostEqual(rows['all']['total'],(b['low'].nav[-1]-b['close'].nav[-1])/1.e6)

    def test_no_use_of_future_bar(self):
        a=self.run_books()
        for k in range(10):candle(self.db,5,7500,8400,7400,7800,k)
        b=self.run_books()
        for k in MODES:
            np.testing.assert_allclose(a[k].nav[:6],b[k].nav[:6])
            key=lambda z:sorted((u.ix,u.qty)for u in z.trades if u.day<=4)
            self.assertEqual(key(a[k]),key(b[k]))

    def test_pipeline(self):
        db,top=test_panel(n=198)
        extra=original(db,[[]for _ in top],tag='rsi')
        p={'all':(60,db.days-1),'hist':(60,187)}
        with redirect_stdout(io.StringIO())as fp,patch.object(subject,'REPS',24):
            for tag in ('regular','hard'):
                for e,src in tables(plan(db,top,tag)).items():
                    subject.test(db,src,e,extra,p,tag=='hard')
        def rows(k):return [json.loads(l.split(' ',2)[-1])for l in fp.getvalue().splitlines()
                            if l.startswith('LABROW rsRefill'+k+' ')]
        self.assertEqual(len(rows('Cash')),4*7*6)
        self.assertEqual(len(rows('Move')),4*7*7)
        self.assertEqual(len(rows('CI')),4*4*9*2)
        for z in rows('CI'):
            k='cagr'if z['metric']=='cagr'else 'dd'
            m={x['mode']:x[k]for x in rows('Cash')if
               all(x[p]==z[p]for p in ('case','entry','distance','period'))}
            self.assertAlmostEqual(z['diff'],m[z['mode']]-m[z['control']],places=5)
