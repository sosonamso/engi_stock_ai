import io
import json
import unittest
from contextlib import redirect_stdout
import numpy as np

from ..test_orders import stub
from .nu_error import Family,adjusted,datesum
from .nulimit import vote,choices,ticket_summary,all_tickets,ledger,ENTRIES
from .execution import plan
from .hold_trials import tables


class TestAdjusted(unittest.TestCase):
    def test_aligned(self):
        g=np.random.default_rng(23).normal(0,.002,(171,4))
        a,b=Family(g,{},('B','U','N','NU'),years=.7),Family(g,{},('B','U','N','NU'),years=.7)
        q=list(adjusted([a],30,400))
        z=list(adjusted([a,b],30,400))
        self.assertEqual(len(z),6)
        self.assertEqual(z[0]['pairs'],6)
        for t,v in zip(q,z[3:]):
            self.assertEqual(t['cut'],v['cut'])
            self.assertEqual(t['simultaneous'],v['simultaneous'])
        self.assertAlmostEqual(q[-1]['diff'],100*(np.exp(g[:,3].sum()/.7)-np.exp(g[:,0].sum()/.7)))
    def test_unequal_calendar(self):
        g=np.ones((130,2))
        g[:,0]*=.5
        g[::2]=0
        a=Family(g,{},('B','NU'),dates=g[:,1])
        info=next(adjusted([a],20,100))
        self.assertAlmostEqual(info['diff'],.5)
        self.assertAlmostEqual(info['sd'],0.)
        z=Family(g[1:],{},('B','NU'),dates=g[1:,1])
        with self.assertRaises(ValueError):list(adjusted([a,z]))
        a.dates=np.ones(len(g))
        a.dates[1]=0
        with self.assertRaises(ValueError):a.check()
        with self.assertRaises(ValueError):list(adjusted([z],140))
    def test_noreallocation(self):
        v=datesum(np.arange(22)-11,np.arange(22)%11)
        self.assertAlmostEqual(v['total'],-11)
        self.assertAlmostEqual(v['without1'][0],-20)
        self.assertAlmostEqual(v['without1'][1],0)
        self.assertEqual(v['units'],11)
        with self.assertRaises(ValueError):datesum(np.arange(9),np.arange(9))
    def test_annual_clock(self):
        years=np.repeat(np.arange(2016,2022),10)
        v={'B':np.ones(60),'NU':np.ones(60)}
        v['NU'][30:40]=10.
        v['NU'][40:]=.01
        self.assertEqual(choices(years,v),{2019:('B',29),2020:('NU',39),2021:('B',49)})
        v['NU'][40:]=20.
        self.assertEqual(choices(years,v)[2020],('NU',39))
        self.assertEqual(choices(years,v)[2021],('NU',49))
        with self.assertRaises(ValueError):choices(years,v,first=2016)
    def test_vote(self):
        a=list(range(10))
        b=a[::-1]
        self.assertEqual(vote([a,b],np.arange(10)),b)
        self.assertEqual(vote([a,b],np.ones(10)),a)
        self.assertEqual(vote([a,a,b],np.arange(10)),a)
        with self.assertRaises(ValueError):vote([a[:-1]],np.ones(10))
    def test_mature_tickets(self):
        db=stub(75,12)
        db.year=np.array([2024]*35+[2025]*40)
        db.x[:,44]=np.log1p(3.e9)
        db.stops=np.full(db.n,.06)
        db.dates=[f"2024{t//28+1:02}{t%28+1:02}" for t in range(db.days)]
        seq={k:[list(range(i*12+j,i*12+j+10))for i in range(db.days)]for j,k in enumerate(['B','NU'])}
        bank={k:all_tickets(db,q)for k,q in seq.items()}
        t,ix,v=bank['B']
        self.assertEqual(len(t),55)
        v['B'][0][1,2]=np.nan
        with redirect_stdout(io.StringIO())as out:
            terms=ticket_summary(db,bank,'hist',(0,74))
        self.assertEqual(terms[0].dates.sum(),54)
        self.assertEqual(terms[1].dates.sum(),55)
        items=[json.loads(r.split(' ',2)[2])for r in out.getvalue().splitlines() if 'FamilyOffer 'in r]
        self.assertEqual(items[0]['missed'],1)
        self.assertAlmostEqual(items[0]['zero']-items[0]['lost'],100./550,places=6)
        q={k:tables(plan(db,x,'regular'))for k,x in seq.items()}
        with redirect_stdout(io.StringIO()):
            for e in ENTRIES:
                a,r=ledger(db,{k:y[e]for k,y in q.items()},list(q),(0,74),dict(entry=e,minute=5,size=10))
                self.assertEqual(len(r),2)
                self.assertTrue(all(x.checks['maxSlots']<=10 for x in r.values()))
                self.assertAlmostEqual(next(adjusted([a],20,100))['diff'],0.)
