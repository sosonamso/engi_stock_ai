from datetime import date,timedelta
from contextlib import redirect_stdout
from unittest.mock import patch
import unittest,io,json
import numpy as np
from ...data import HOLD,Panel
from ..test_orders import stub,candle
from ..ledger import original
from . import learn_compare as comp
from .learn_fits import (features,learned,accumulate,coefficients,cutoff,select)
from .learn_outcomes import individual,sources,outcomes,clipped,archive


def test_panel(n=146,m=106):
    d=stub(n,m)
    # An artificial 2014/15 training history, then a forecast year.
    d.dates=[(date(2014,12,2)+timedelta(days=k)).strftime('%Y%m%d') if k<30 else
             (date(2015,12,2)+timedelta(days=k-30)).strftime('%Y%m%d') for k in range(n)]
    d.year=np.array([int(t[:4]) for t in d.dates])
    d.ptr=np.arange(n+1)*m
    g=np.random.default_rng(92)
    d.z=g.uniform(-1.,1.,d.x.shape).astype('f4')
    d.breadth=g.uniform(0,1,(n,2))
    d.allowed=d.breadth[:,0]>=.5
    d.utility=g.uniform(-.105,.15,d.n)
    d.stops=np.full(d.n,.08)
    d.x[:,32]=g.uniform(.02,.07,d.n)
    d.x[:,44]=np.log1p(4e9)
    d.base=np.full(d.n,np.nan)
    d.sl=lambda t:slice(t*m,(t+1)*m)
    d.design=lambda t:Panel.design(d,t)
    for t in range(d.days):
        for j in range(0,m,6):
            night=g.choice([9400,9910,10100,11200])
            end=g.choice([8800,9800,10120,11200])
            candle(d,t,night,max(night,end)+200,min(night,end)-200,end,j)
    h=accumulate(d,{'B':d.utility},np.zeros(d.days))
    b,_=cutoff(h['B'],2016)
    w=coefficients(np.arange(250),b)
    d.coefficients={(2016,'B'):w}
    top=[[]for _ in range(n)]
    for t in np.flatnonzero(d.allowed&(d.year==2016)):
        top[t]=select(d,t,w[:,None])[0]
    return d,top


class Labels(unittest.TestCase):
    def setUp(self):
        d=self.d=stub(48,6)
        d.stops=np.full(d.n,.07)
        d.x[:,44]=np.log1p(5e9)

    def check_ledger(self):
        box=sources(self.d,np.arange(6))
        out={}
        for k,v in box.items():
            y=outcomes(self.d,v,k=='touch')
            s=[individual(self.d,v,i)for i in range(6)]
            np.testing.assert_array_equal(y.fill,[a for a,b in s])
            np.testing.assert_allclose(y.net,[b for a,b in s],atol=1e-9,equal_nan=True)
            out[k]=y
        return out

    def test_different_targets(self):
        candle(self.d,1,10000,12000,9900,10000)
        candle(self.d,1,11000,11350,9920,10010,1)
        candle(self.d,1,10000,10100,9000,9100,2)
        candle(self.d,2,8800,9000,8120,8800,2)
        candle(self.d,1,10260,10500,10100,10300,3)
        candle(self.d,1,10000,10000,9700,9820,4)
        self.d.tape[self.d.lut[3,5],0]=2
        out=self.check_ledger()
        self.assertGreater(out['B'].net[0],.14)
        self.assertLess(out['touch'].net[0],0)
        self.assertEqual(out['B'].net[1],0.)
        self.assertEqual(out['touch'].net[1],0.)
        self.assertLess(out['touch'].net[2],-.12)
        self.assertFalse(out['touch'].fill[3])
        self.assertTrue(out['B'].fill[3])
        self.assertFalse(out['touch'].fill[4])
        self.assertTrue(out['B'].broken[5])

    def test_censored_stays_unknown(self):
        candle(self.d,20,6100,6100,6100,6100,2)
        a=self.check_ledger()
        self.assertTrue(np.isnan(a['B'].net[2]))
        candle(self.d,21,11400,12000,9000,11200,2)
        b=self.check_ledger()
        for k,x in a.items():
            np.testing.assert_allclose(b[k].net,x.net,equal_nan=True)
        with self.assertRaises(ValueError):
            outcomes(self.d,sources(self.d,np.array([6*29]))['B'],False)

    def test_scaling(self):
        np.testing.assert_allclose(clipped(np.array([-.41,-.03,0.,.04,.4,np.nan])),
                             [-.105,-.045,0.,.04,.15,np.nan],equal_nan=True)

    def test_feature_families(self):
        f=features()
        self.assertEqual(len(f['B']),250)
        self.assertEqual(len(f['linear']),50)
        self.assertEqual(len(f['slopes']),150)
        self.assertEqual(len(f['prices']),150)
        for j,k in enumerate(('returns','relative','trend','risk','volume')):
            self.assertEqual(len(f[k]),200)
            self.assertFalse(((f[k]%50)//10==j).any())

    def test_no_late_labels(self):
        d,top=test_panel()
        a=d.utility.copy()
        a[d.year[np.minimum(d.t+HOLD,d.days-1)]==2016]=.15
        n=accumulate(d,{'B':d.utility,'changed':a},np.zeros(d.days))
        for tag in ('','Gate','Seat'):
            v,p=cutoff(n['B'+tag],2016)
            w,q=cutoff(n['changed'+tag],2016)
            self.assertEqual(p,q)
            np.testing.assert_allclose(v[0],w[0])
            np.testing.assert_allclose(v[1],w[1])
            self.assertLess(d.year[p['end']],2016)

    def test_fit_through_summary(self):
        d,top=test_panel()
        with redirect_stdout(io.StringIO()) as fp,patch.object(comp,'REPS',32):
            box=archive(d,top,batch=1980)
            ranks=learned(d,top,box)
            masked=learned(d,top)
            self.assertEqual(ranks['B'],masked['B'])
            self.assertEqual(ranks['B'],top)
            self.assertEqual(len(ranks),11)
            self.assertEqual(len(masked),10)
            p=(60,d.days-1)
            arm=original(d,[[]for _ in top],tag='rsi')
            groups={}
            offers={}
            for k in ('B','openNet'):
                sources=comp.tables(comp.plan(d,ranks[k],'regular'))
                offers[k]={}
                for q,s in sources.items():
                    offers[k][q]=comp.review(d,top,s,q,d.days-1,box)
                    b=comp.cash(d,s,arm,q,'all',p,'normal',k)
                    groups.setdefault((q,'normal','all'),{})[k]=b
            comp.contrast(groups,list(offers))
            comp.offers(offers,{'all':p})
        events=[s.split(' ',2) for s in fp.getvalue().splitlines()]
        def records(t):return [json.loads(v) for _,k,v in events if k==t]
        self.assertEqual(len(records('rsObjectiveMean')),2)
        self.assertEqual(len(records('rsObjectiveCI')),4)
        self.assertEqual(len(records('rsObjectiveFit')),21)
        for r in records('rsObjectiveOffer'):
            if r['mode']=='B':
                self.assertAlmostEqual(r['overlap'],100)
                self.assertAlmostEqual(r['first'],100)
        for q in records('rsObjectiveMean'):
            u,v=[r['equal']for r in records('rsObjectiveOffer')if r['entry']==q['entry']]
            self.assertAlmostEqual(q['diff'],v-u,places=5)
